"""Receive pinned R39 artifacts directly from AutoDL on Windows, with SFTP resume."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'runs/incoming/r43-c4'
HOST = 'root@region-41.seetacloud.com'
KEY = Path.home() / '.ssh/autodl_route2'
CANDIDATE = '875e5e7a9f569e150c9606fedb6a87e922781157d28b7b8150b2d7eb4d183e08'
CHECKPOINT = 'ce9127da2f044c1d6c0602391f1267d1abe604c5b0be99f141c9cb838175d12c'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.tmp')
    part.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    part.replace(path)


def inventory():
    selections = []
    for name in ('candidates.json.gz', 'report.json', 'index.json', 'native-score.json', 'annotations.json'):
        selections.append((f'/root/autodl-tmp/r39-exports/c4-final100-H600/{name}', f'endpoint/{name}'))
    for name in ('complete.json', 'effective_config.yml', 'epochs.jsonl', 'provenance.json', 'epoch_lifecycle_source.py', 'epoch100.pth'):
        selections.append((f'/root/autodl-tmp/r39-runs/c4-rgb1024/{name}', f'train/{name}'))
    for name in ('train-final.1', 'inspect-final', 'export-final', 'native-final', 'unified-final'):
        for suffix in ('stdout.log', 'stderr.log', 'exit_code.txt'):
            selections.append((f'/root/autodl-tmp/r39-ops/logs/{name}.{suffix}', f'server-logs/{name}.{suffix}'))
    for name in ('chain.status.log', 'final_exit_code.txt', 'frozen_source.txt', 'job.env', 'chainB.sh'):
        selections.append((f'/root/autodl-tmp/r39-ops/{name}', f'server-ops/{name}'))
    for name in ('r39_c4.py', 'r39_runtime.py', 'r39_assets.py', 'mmd_r39_c4.json', 'r11_deim_runtime.py'):
        selections.append((f'/root/autodl-tmp/mmd-r39-c4/{name}', f'source/{name}'))
    code = '''import hashlib,json,pathlib
rows=[]
for src,dst in SELECTIONS:
 p=pathlib.Path(src); before=p.stat(); h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
 after=p.stat()
 assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
 rows.append(dict(remote=src,local=dst,bytes=after.st_size,mtime_ns=after.st_mtime_ns,sha256=h.hexdigest()))
print(json.dumps(rows))
'''.replace('SELECTIONS', repr(selections))
    payload = base64.b64encode(code.encode()).decode()
    remote = f"/root/miniconda3/bin/python -c 'import base64;exec(base64.b64decode(\"{payload}\"))'"
    p = subprocess.run(['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20',
                        '-o', 'ServerAliveInterval=15', '-i', str(KEY), '-p', '23509', HOST, remote],
                       capture_output=True, text=True, encoding='utf-8', timeout=180)
    if p.returncode:
        raise RuntimeError(f'Remote inventory exit={p.returncode}: {p.stderr}')
    rows = json.loads(p.stdout)
    byname = {r['local']: r for r in rows}
    assert byname['endpoint/candidates.json.gz']['sha256'] == CANDIDATE
    assert byname['train/epoch100.pth']['sha256'] == CHECKPOINT
    write(BASE / 'inventory.json', dict(host=HOST, route='Windows -> AutoDL direct SSH/SFTP',
                                      created_unix=time.time(), files=rows))
    print(f'Inventory verified: {len(rows)} selected files', flush=True)


def receive(mode):
    records = json.loads((BASE / 'inventory.json').read_text())['files']
    records = [r for r in records if (r['local'] == 'train/epoch100.pth') == (mode == 'checkpoint')]
    received = []
    for rec in records:
        dst = BASE / rec['local']
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            if dst.stat().st_size != rec['bytes'] or sha(dst) != rec['sha256']:
                raise ValueError(f'Existing complete file differs: {dst}')
            received.append(dict(**rec, reused=True))
            continue
        part = dst.with_name(dst.name + '.part')
        offset = part.stat().st_size if part.exists() else 0
        if offset > rec['bytes']:
            raise ValueError(f'Oversize partial file: {part}')
        batch = BASE / f'{mode}-sftp.txt'
        batch.write_text(f'get -a "{rec["remote"]}" "{part.as_posix()}"\n', encoding='utf-8')
        for attempt in range(1, 4):
            print(f'Receive {rec["local"]}: offset={part.stat().st_size if part.exists() else 0} attempt={attempt}', flush=True)
            p = subprocess.run(['sftp', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20',
                                '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=4',
                                '-i', str(KEY), '-P', '23509', '-b', str(batch), HOST])
            if p.returncode == 0:
                break
        if p.returncode:
            raise RuntimeError(f'SFTP failed; partial file retained for resume: {part}')
        actual = sha(part)
        if part.stat().st_size != rec['bytes'] or actual != rec['sha256']:
            raise ValueError(f'Full SHA/size mismatch; partial retained: {part} SHA={actual}')
        part.replace(dst)
        received.append(dict(**rec, reused=False, resume_offset=offset))
        write(BASE / f'{mode}-progress.json', dict(received=received, updated_unix=time.time()))
    write(BASE / f'{mode}-receipt.json', dict(files=received, exit_code=0, complete_unix=time.time(),
          route='Windows direct from AutoDL; no Mac artifact transit'))
    print(f'{mode} receive verified: {len(received)} files', flush=True)


def admit():
    sys.path.insert(0, str(ROOT))
    import r38_r39_evaluate as E
    import r15_score as P
    spec = P.read(ROOT / 'mmd_r38_r39_v16.json')
    stems = [p.stem for p in E.validation_images(E.checked(ROOT, spec['manifest']), Path('.'))]
    report, bank, validation = E.export(BASE / 'endpoint', stems)
    complete = P.read(BASE / 'train/complete.json')
    provenance = P.read(BASE / 'train/provenance.json')
    epochs = [json.loads(line) for line in (BASE / 'train/epochs.jsonl').read_text().splitlines() if line.strip()]
    assert [r['epoch'] for r in epochs] == list(range(1, 101))
    assert report['candidate_sha256'] == CANDIDATE and report['checkpoint_sha256'] == CHECKPOINT
    assert complete['checkpoint_sha256'] == CHECKPOINT and complete['checkpoint_epoch'] == 100
    assert report['identity'] == provenance['identity']
    assert complete['telemetry'] == {k: v for k, v in epochs[-1].items() if k != 'epoch'}
    for name, digest in report['identity']['source_sha256'].items():
        path = BASE / 'source' / name
        if path.exists():
            assert sha(path) == digest, name
    exits = {name: int((BASE / f'server-logs/{name}.exit_code.txt').read_text()) for name in
             ('train-final.1', 'inspect-final', 'export-final', 'native-final', 'unified-final')}
    assert all(exits[n] == 0 for n in exits if n != 'unified-final')
    assert exits['unified-final'] == 1
    assert "No module named 'threadpoolctl'" in (BASE / 'server-logs/unified-final.stderr.log').read_text()
    E.check_assets(ROOT, spec)
    write(BASE / 'admission.json', dict(validation=validation, images=len(bank),
          rows=sum(map(len, bank.values())), checkpoint_sha256=CHECKPOINT, candidate_sha256=CANDIDATE,
          loaded_ema_sha256=report['loaded_ema_sha256'], epochs=100, complete=complete,
          server_exit_codes=exits, checkpoint_local_required=False, exit_code=0))
    print('Candidate admission passed; unified scoring can start without checkpoint', flush=True)


def checkpoint_audit():
    import torch
    path = BASE / 'train/epoch100.pth'
    assert sha(path) == CHECKPOINT
    state = torch.load(path, map_location='cpu', weights_only=False)
    report = json.loads((BASE / 'endpoint/report.json').read_text())
    complete = json.loads((BASE / 'train/complete.json').read_text())
    assert state['last_epoch'] == 99 and state['identity'] == report['identity']
    assert state['telemetry'] == complete['telemetry']
    assert state['ema']['updates'] == complete['ema_updates']
    assert state['lr_scheduler']['last_iter'] == 69999
    steps = max(float(v['step']) for v in state['optimizer']['state'].values())
    assert steps == state['ema']['updates']
    ema = state['ema']['module']
    h = hashlib.sha256()
    nonfinite_buffers = {}
    for key, tensor in ema.items():
        if tensor.is_floating_point():
            assert tensor.dtype == torch.float32, key
            if not torch.isfinite(tensor).all():
                # Native D-FINE logits mask invalid fixed anchors with +inf.
                assert key == 'decoder.anchors', key
                valid = ema['decoder.valid_mask'].expand_as(tensor)
                assert torch.isfinite(tensor[valid]).all()
                assert torch.isposinf(tensor[~valid]).all()
                nonfinite_buffers[key] = dict(positive_inf=int((~valid).sum()),
                    contract='invalid native anchors only, exactly complement of decoder.valid_mask')
        h.update(key.encode())
        h.update(tensor.contiguous().numpy().tobytes())
    assert h.hexdigest() == report['loaded_ema_sha256']
    assert set(ema) == set(state['model'])
    assert all(ema[k].shape == state['model'][k].shape for k in ema)
    write(BASE / 'checkpoint-audit.json', dict(checkpoint_sha256=CHECKPOINT, bytes=path.stat().st_size,
          last_epoch=99, completed_epochs=100, ema_updates=state['ema']['updates'], optimizer_steps=steps,
          ema_tensor_count=len(ema), loaded_ema_sha256=h.hexdigest(), identity_matches_export=True,
          state_key='ema.module', fp32=True, cuda_initialized=torch.cuda.is_initialized(),
          native_nonfinite_buffers=nonfinite_buffers,
          loading_contract='strict model.load_state_dict(checkpoint[ema][module]); no model forward',
          scope='CPU state/tensor/identity verification; original exporter strict-load fingerprint reproduced', exit_code=0))
    print('Checkpoint SHA and original exporter EMA fingerprint verified on Windows CPU', flush=True)


if __name__ == '__main__':
    if os.name != 'nt':
        raise RuntimeError('Run receiver on Windows')
    os.chdir(ROOT)
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['inventory', 'small', 'checkpoint', 'admit', 'checkpoint-audit'])
    mode = ap.parse_args().mode
    if mode == 'inventory': inventory()
    elif mode == 'admit': admit()
    elif mode == 'checkpoint-audit': checkpoint_audit()
    else: receive(mode)
