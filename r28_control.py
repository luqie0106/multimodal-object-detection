"""Serial R28 trial/formal controller with finite, persisted OOM recovery and job cleanup."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
from time import monotonic

from r11_deim import ROOT, write_json
from r4b_collect_candidates import digest
from r28_recovery import oom_action


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('trial', 'managed'))
    parser.add_argument('--config', type=Path)  # Existing launcher interface; actual choice is persisted below.
    parser.add_argument('--name', required=True)
    parser.add_argument('--resume', action='store_true')
    a = parser.parse_args()
    os.chdir(ROOT)
    root = ROOT / 'runs/ops/r28-jobs' / a.name
    from r28_managed_worker import CONTRACT_FILES
    from r28_deimv2 import SOURCES
    b2 = ROOT / 'mmd_r28_deimv2_x.json'
    b1 = ROOT / 'mmd_r28_deimv2_x_b1.json'
    identity = {n: digest(ROOT / n) for n in (*SOURCES, *CONTRACT_FILES, 'run_mmd_r28_windows.ps1',
        'r5a_windows_process.ps1', b1.name, b2.name, 'r28_score.py', 'r15_score.py')}
    state_dir = root / 'managed-state'
    state_dir.mkdir(exist_ok=True)
    frozen = state_dir / 'identity.json'
    if frozen.exists() and read(frozen) != identity:
        raise ValueError('Managed recovery code or recipe changed; explicit repair migration required')
    write_json(frozen, identity)
    for name in identity:
        dst = state_dir / 'source' / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists(): shutil.copy2(ROOT / name, dst)
        if digest(dst) != identity[name]: raise ValueError('Managed source snapshot changed')
    admission = read(root / 'admission.json')
    if not admission.get('passed') or admission.get('epochs') != 2:
        raise ValueError('Successful original b1 Smoke required')
    for name in SOURCES:
        if admission['identity']['sources'][name] != identity[name]:
            raise ValueError('Original admitted model/runtime source changed: ' + name)
    for cfg in (b1, b2):
        if read(cfg)['imgsz'] != 1024: raise ValueError('Only1024 is authorized')
    state_path = state_dir / 'state.json'
    state = read(state_path) if state_path.exists() else {
        'batch': 1, 'b2_ooms': 0, 'b1_ooms': 0, 'stalled_recoveries': 0,
        'permanently_b1': False, 'events': [], 'selection': None, 'processed_failures': []}
    write_json(state_path, state)
    phase = root / a.phase
    phase.mkdir(exist_ok=True)
    stop = root / 'stop.requested'
    if a.resume: stop.unlink(missing_ok=True)
    if stop.exists(): raise SystemExit(75)

    def used():
        folders = [root / 'smoke', root / 'trial'] if a.phase == 'trial' else [root / 'managed']
        seconds = 0.0
        for folder in folders:
            for start in folder.glob('*/*/started.json'):
                if not read(start)['gpu_workload']: continue
                result = start.with_name('result.json')
                if not result.exists():
                    raise ValueError('Interrupted/unaccounted workload must be reconciled: ' + str(start))
                seconds += read(result)['seconds']
        return seconds

    budget = read(b2)['smoke_budget_seconds' if a.phase == 'trial' else 'formal_budget_seconds']
    def stage(label, mode, batch, gpu=True, expected=0, output=None, epoch=None):
        folder = phase / label
        marker = folder / 'completed.json'
        if marker.exists():
            saved = read(marker)
            if saved['identity'] != identity: raise ValueError('Stage identity differs')
            return saved
        if stop.exists(): raise SystemExit(75)
        remaining = budget - used()
        if gpu and remaining <= 0: raise SystemExit(75)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        log = folder / stamp
        log.mkdir(parents=True)
        if output is None: output = log / 'output'
        elif mode == 'collect' and output.exists():
            output.rename(output.with_name(output.name + '-failed-' + stamp))
        cfg = b2 if batch == 2 else b1
        argv = ['r28_managed_worker.py', mode, '--config', str(cfg), '--name', a.name,
                '--output', str(output), '--diagnostics', str(log), '--stop-file', str(stop)]
        if epoch is not None: argv += ['--interrupt-after-epoch', str(epoch)]
        if label.startswith('best-'): argv += ['--weights', 'best']
        if mode == 'score': argv = ['r28_score.py', '--candidate-dir', str(output), '--output', str(phase / (label + '-output'))]
        request = log / 'request.json'
        write_json(request, {'argv': argv, 'log': str(log)})
        write_json(log / 'started.json', {'utc': datetime.now(timezone.utc).isoformat(), 'gpu_workload': gpu})
        timer = threading.Timer(remaining, lambda: stop.write_text('budget reached', encoding='ascii')) if gpu else None
        env = dict(os.environ)
        if not gpu: env['CUDA_VISIBLE_DEVICES'] = '-1'
        start = monotonic()
        if timer: timer.start()
        try:
            with (log / 'launcher.stdout.log').open('wb') as out, (log / 'launcher.stderr.log').open('wb') as err:
                code = subprocess.call(['C:/Program Files/PowerShell/7/pwsh.exe', '-NoProfile', '-File',
                    str(ROOT / 'r28_stage.ps1'), '-Request', str(request)], stdout=out, stderr=err, env=env)
        finally:
            if timer: timer.cancel()
        row = {'identity': identity, 'seconds': monotonic()-start, 'gpu_workload': gpu, 'exit_code': code,
               'batch': batch, 'mode': mode, 'log': str(log), 'output': str(output)}
        cleanup = read(log / 'process.json') if (log / 'process.json').exists() else {}
        row['cleanup_ok'] = cleanup.get('CleanupOk') is True and cleanup.get('ActiveProcessesAfterCleanup') == 0
        failure = log / 'failure.json'
        if failure.exists(): row['failure'] = read(failure)
        write_json(log / 'result.json', row)
        if not row['cleanup_ok']: raise RuntimeError('Private CUDA process/worker cleanup failed')
        if code == expected:
            if epoch is not None and read(ROOT / 'runs/rgbdt' / a.name / 'inspection.json')['completed_epochs'] != epoch:
                raise RuntimeError('Trial interrupted before required epoch')
            write_json(marker, row)
        return row

    if a.phase == 'trial':
        if (phase / 'complete.json').exists():
            if read(phase / 'complete.json')['identity'] != identity:
                raise ValueError('Trial selection identity changed')
            return
        # One bounded b2 pressure matrix, then one genuine resumed full epoch3; no export/parity rerun.
        row = stage('b2-pressure', 'trial', 2)
        if row['exit_code'] != 0:
            if row.get('failure', {}).get('kind') != 'cuda_oom': raise SystemExit(row['exit_code'])
            state.update(batch=1, permanently_b1=True, b2_ooms=state['b2_ooms']+1,
                         selection='b2 trial CUDA OOM; retain admitted b1')
        else:
            record = read(Path(row['output']) / 'memory-probe.json')
            old = read(root / 'smoke/memory-output/memory-probe.json')
            speedup = sum(p['seconds'] for p in old['phases']) / sum(p['seconds'] for p in record['phases'])
            state['trial_speedup'] = speedup
            if speedup >= 1.10:
                row = stage('b2-epoch3', 'fit', 2, expected=75, epoch=3)
                if row['exit_code'] == 75:
                    inspection = read(ROOT / 'runs/rgbdt' / a.name / 'inspection.json')
                    previous = [json.loads(s)['epoch_seconds'] for s in (ROOT / 'runs/rgbdt' / a.name / 'epochs.jsonl').read_text().splitlines()
                                if json.loads(s)['epoch'] <= 2]
                    ratio = sum(previous)/len(previous)/inspection['epoch_seconds']
                    state.update(batch=2 if ratio >= 1.10 else 1, full_epoch_speedup=ratio,
                                 selection='b2 selected' if ratio >= 1.10 else 'b2 full epoch advantage below10%; retain b1')
                elif row.get('failure', {}).get('kind') == 'cuda_oom':
                    state.update(batch=1, permanently_b1=True, b2_ooms=state['b2_ooms']+1,
                                 selection='b2 resumed epoch CUDA OOM; retain b1')
                else: raise SystemExit(row['exit_code'])
            else:
                state.update(batch=1, selection='b2 pressure throughput advantage below10%; retain b1')
        state['events'].append({'event': 'trial_selection', 'batch': state['batch'], 'selection': state['selection']})
        epochs = [json.loads(s) for s in (ROOT / 'runs/rgbdt' / a.name / 'epochs.jsonl').read_text().splitlines()]
        selected = [e['epoch_seconds'] for e in epochs if (e['epoch'] == 3 if state['batch'] == 2 else e['epoch'] <= 2)]
        state['estimated_remaining_seconds'] = sum(selected)/len(selected) * (100 - epochs[-1]['epoch']) * 1.25 + 1800
        write_json(state_path, state)
        write_json(phase / 'complete.json', {'identity': identity, 'state': state, 'gpu_seconds_including_smoke': used()})
        return

    if not (root / 'trial/complete.json').exists() or not state['selection']:
        raise ValueError('Bounded b2 selection must finish before managed formal launch')
    if not (phase / 'train').exists() and state['estimated_remaining_seconds'] > budget:
        write_json(phase / 'budget-pause.json', {'reason': 'Projected remaining training/export exceeds36h',
            'estimated_seconds': state['estimated_remaining_seconds'], 'budget_seconds': budget})
        raise SystemExit(75)

    def account_oom(row):
        nonlocal state
        if row['log'] in state['processed_failures']:
            return
        if not row['cleanup_ok'] or row.get('failure', {}).get('kind') != 'cuda_oom':
            raise RuntimeError('Only cleaned-up, typed CUDA OOM is retryable')
        last = ROOT / 'runs/rgbdt' / a.name / 'last.pth'
        if not last.exists(): raise RuntimeError('OOM recovery requires a durable last.pth')
        import torch
        ck = torch.load(last, map_location='cpu', weights_only=False)
        completed = ck['last_epoch'] + 1
        checkpoint_steps = max(float(v['step']) for v in ck['optimizer']['state'].values())
        del ck
        state, action = oom_action(state, row['failure'], completed)
        state['processed_failures'].append(row['log'])
        state['events'].append({'event': 'cuda_oom', 'failure': row['failure'], 'checkpoint_epoch': completed,
            'checkpoint_steps': checkpoint_steps, 'action': action, 'log': row['log'], 'checkpoint_sha256': digest(last)})
        write_json(state_path, state)
        if action == 'stop': raise RuntimeError('Persistent b1 CUDA OOM; automatic retry limit reached')

    # Replay any durable OOM result not yet reflected in state after controller interruption.
    for result in sorted((phase / 'train').glob('*/result.json')):
        row = read(result)
        if row.get('failure', {}).get('kind') == 'cuda_oom': account_oom(row)
    if state.get('b1_ooms', 0) >= 2:
        raise RuntimeError('Persistent b1 OOM stop remains in force across restarts')
    while not (phase / 'train/completed.json').exists():
        row = stage('train', 'fit', state['batch'])
        if row['exit_code'] == 0: break
        if row['exit_code'] == 75: raise SystemExit(75)
        if row.get('failure', {}).get('kind') != 'cuda_oom': raise SystemExit(row['exit_code'])
        account_oom(row)
    for tag in ('final', 'best'):
        out = phase / tag
        for mode, gpu in (('collect', True), ('native_score', False), ('score', False)):
            row = stage(tag + '-' + mode, mode, state['batch'], gpu=gpu, output=out)
            if row['exit_code']: raise SystemExit(row['exit_code'])
    write_json(phase / 'complete.json', {'identity': identity, 'gpu_seconds': used(), 'exit_code': 0})


if __name__ == '__main__':
    main()
