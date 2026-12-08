"""R28 resumable, serial stage runner; each workload has separate direct logs."""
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'smoke', 'formal'))
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--resume', action='store_true')
    a = parser.parse_args()
    os.chdir(ROOT)
    p = json.loads(a.config.read_bytes())
    from r28_deimv2 import SOURCES
    sources = (*SOURCES, 'r28_pipeline.py', 'r28_score.py', 'run_mmd_r28_windows.ps1', 'r5a_windows_process.ps1')
    ident = {'config_sha256': digest(a.config), 'sources': {n: digest(ROOT / n) for n in sources}}
    root = ROOT / 'runs/ops/r28-jobs' / a.name
    phase = root / a.phase
    phase.mkdir(parents=True, exist_ok=True)
    frozen = root / 'identity.json'
    if frozen.exists() and json.loads(frozen.read_bytes()) != ident:
        old = json.loads(frozen.read_bytes())
        changed = {n for n in set(old['sources']) | set(ident['sources'])
                   if old['sources'].get(n) != ident['sources'].get(n)}
        original_plan = json.loads((ROOT / 'mmd_r28_deimv2_x.json').read_bytes())
        memory_path = root / 'smoke/memory-output/memory-probe.json'
        batch_fallback = (old['config_sha256'] == digest(ROOT / 'mmd_r28_deimv2_x.json') and
            p == {**original_plan, 'batch_size': 1, 'accumulate': 16} and
            changed <= {'r28_pipeline.py'} and memory_path.exists() and
            json.loads(memory_path.read_bytes()).get('error', {}).get('message') ==
                'Probe memory reserve below512MiB; no model/resolution fallback' and
            not (ROOT / 'runs/rgbdt' / a.name).exists())
        # User-authorized R29-B CPU coexistence fix before the first CUDA stage.
        # Model/data/recipe identity and successful CPU admission remain untouched.
        if not batch_fallback and (old['config_sha256'] != ident['config_sha256'] or
                not changed <= {'run_mmd_r28_windows.ps1', 'r28_pipeline.py'} or
                any(list((root / part).glob('*/*/started.json')) for part in ('smoke', 'formal'))):
            raise ValueError('R28 run identity changed outside authorized pre-CUDA launcher repair')
        archive = root / ('source-before-b1' if batch_fallback else 'source-before-cuda-launch')
        if archive.exists():
            raise ValueError('Pre-CUDA source migration already recorded')
        shutil.copytree(root / 'source', archive)
        write_json(root / ('identity-before-b1.json' if batch_fallback else 'identity-before-cuda-launch.json'), old)
        for name in changed:
            if digest(archive / name) != old['sources'][name]:
                raise ValueError('Archived source does not match CPU preparation identity')
            shutil.copy2(ROOT / name, root / 'source' / name)
        write_json(root / ('batch-fallback.json' if batch_fallback else 'launcher-revision.json'), {
            'reason': 'Authorized1024/b1a16 after real memory reserve failure' if batch_fallback else 'User authorized exact R29-B CPU coexistence',
            'changed': sorted(changed), 'old': old, 'new': ident, 'cpu_preflight_repeated': False})
    write_json(frozen, ident)
    snapshot = root / 'source'
    snapshot.mkdir(exist_ok=True)
    for name in sources:
        target = snapshot / name
        if not target.exists():
            shutil.copy2(ROOT / name, target)
        if digest(target) != ident['sources'][name]:
            raise ValueError('Snapshot source differs: ' + name)
    target = snapshot / a.config.name
    if not target.exists():
        shutil.copy2(a.config, target)
    if digest(target) != ident['config_sha256']:
        raise ValueError('Snapshot configuration differs')
    stop = root / 'stop.requested'
    if a.resume:
        stop.unlink(missing_ok=True)
    elif stop.exists():
        raise SystemExit(75)
    common = ['--config', str(a.config), '--name', a.name]

    def stage(name, argv, expected=0, gpu=False, output=None):
        folder = phase / name
        marker = folder / 'completed.json'
        if marker.exists():
            old = json.loads(marker.read_bytes())
            if old['identity'] != ident:
                raise ValueError('Completed stage identity changed')
            for path, sha in old['artifacts'].items():
                if digest(ROOT / path) != sha:
                    raise ValueError('Completed artifact changed: ' + path)
            return
        if gpu and stop.exists():
            raise SystemExit(75)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        log = folder / stamp
        log.mkdir(parents=True)
        # Failed exports keep their evidence and get a fresh output directory on retry.
        if output and output.exists():
            output.rename(output.with_name(output.name + '-failed-' + stamp))
        env = dict(os.environ)
        if not gpu:
            env['CUDA_VISIBLE_DEVICES'] = '-1'
        started = monotonic()
        write_json(log / 'started.json', {'utc': datetime.now(timezone.utc).isoformat(), 'gpu_workload': gpu})
        with (log / 'stdout.log').open('wb') as stdout, (log / 'stderr.log').open('wb') as stderr:
            proc = subprocess.Popen([sys.executable, '-u', *argv], stdout=stdout, stderr=stderr, env=env)
            code = proc.wait()
        seconds = monotonic() - started
        (log / 'exit_code.txt').write_text(str(code), encoding='ascii')
        artifacts = {}
        if output and code == expected:
            artifacts = {str(f.relative_to(ROOT)): digest(f) for f in output.rglob('*') if f.is_file()}
        row = {'identity': ident, 'argv': argv, 'exit_code': code, 'expected_exit_code': expected,
               'seconds': seconds, 'gpu_workload': gpu, 'artifacts': artifacts}
        write_json(log / 'result.json', row)
        if code != expected:
            raise SystemExit(code or 82)
        if expected == 75:
            inspection = json.loads((ROOT / 'runs/rgbdt' / a.name / 'inspection.json').read_bytes())
            if inspection['completed_epochs'] != int(name.removeprefix('epoch')):
                raise ValueError('Smoke stopped before its required complete epoch')
        write_json(marker, row)

    if a.phase == 'prepare':
        stage('assets', ['r28_assets.py', '--config', str(a.config)])
        stage('cpu', ['r28_deimv2.py', 'prepare', *common])
        return
    preflight = ROOT / 'runs/ops/r28-preparation' / a.name / 'preflight.json'
    checked = json.loads(preflight.read_bytes())
    inherited_cpu = False
    if (root / 'batch-fallback.json').exists():
        revision = json.loads((root / 'batch-fallback.json').read_bytes())
        inherited_cpu = (revision['new'] == ident and
                         checked['identity']['recipe_sha256'] == revision['old']['config_sha256'])
    if not checked['passed'] or (checked['identity']['recipe_sha256'] != ident['config_sha256'] and not inherited_cpu):
        raise ValueError('Missing matching CPU preflight')
    for name, sha in checked['identity']['source_sha256'].items():
        if digest(ROOT / name) != sha:
            raise ValueError('CPU preflight source changed: ' + name)
    budget = p['smoke_budget_seconds'] if a.phase == 'smoke' else p['formal_budget_seconds']
    consumed = 0.0
    for f in phase.glob('*/*/started.json'):
        start_record = json.loads(f.read_bytes())
        if not start_record['gpu_workload']:
            continue
        result = f.with_name('result.json')
        if result.exists():
            consumed += json.loads(result.read_bytes())['seconds']
        else:
            # A lost runner has unknown usage; fail closed instead of refunding its budget.
            raise ValueError('Unaccounted interrupted GPU stage; reconcile usage before resume: ' + str(f))
    remaining = budget - consumed
    if remaining <= 0:
        raise SystemExit(75)
    # Cooperative budget: a train step/epoch is never killed mid-checkpoint.
    timer = threading.Timer(remaining, lambda: stop.write_text('budget reached', encoding='ascii'))
    timer.daemon = True
    timer.start()
    try:
        if a.phase == 'smoke':
            out = phase / 'memory-output'
            stage('memory', ['r28_deimv2.py', 'memory_probe', *common, '--stop-file', str(stop), '--output', str(out)], gpu=True, output=out)
            if not json.loads((out / 'memory-probe.json').read_bytes())['admitted']:
                raise ValueError('Memory/augmentation admission failed')
            train = ROOT / 'runs/rgbdt' / a.name
            if train.exists() and not (train / 'last.pth').exists():
                train.rename(train.with_name(train.name + '-failed-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')))
            for epoch in (1, 2):
                argv = ['r28_deimv2.py', 'fit', *common, '--stop-file', str(stop), '--interrupt-after-epoch', str(epoch)]
                if (train / 'last.pth').exists():
                    argv += ['--resume']
                stage(f'epoch{epoch}', argv, expected=75, gpu=True)
            out = phase / 'preview'
            stage('export', ['r28_deimv2.py', 'collect', *common, '--stop-file', str(stop), '--preview', '--output', str(out)], gpu=True, output=out)
            stage('native', ['r28_deimv2.py', 'native_score', *common, '--output', str(out)])
            stage('score', ['r28_score.py', '--candidate-dir', str(out), '--output', str(phase / 'score-output'), '--preview'])
            write_json(root / 'admission.json', {'identity': ident, 'passed': True, 'epochs': 2})
        else:
            admission = json.loads((root / 'admission.json').read_bytes())
            if admission != {'identity': ident, 'passed': True, 'epochs': 2}:
                raise ValueError('Formal training requires matching successful smoke')
            stage('train', ['r28_deimv2.py', 'fit', *common, '--resume', '--stop-file', str(stop)], gpu=True)
            for weights in ('final', 'best'):
                out = phase / weights
                stage(weights + '-export', ['r28_deimv2.py', 'collect', *common, '--stop-file', str(stop), '--weights', weights, '--output', str(out)], gpu=True, output=out)
                stage(weights + '-native', ['r28_deimv2.py', 'native_score', *common, '--output', str(out)])
                stage(weights + '-score', ['r28_score.py', '--candidate-dir', str(out), '--output', str(phase / (weights + '-score-output'))])
        write_json(phase / 'complete.json', {'identity': ident, 'exit_code': 0})
    finally:
        timer.cancel()


if __name__ == '__main__':
    main()
