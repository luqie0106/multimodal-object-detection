"""Concise read-only status for the bounded handoff; run on tx."""
import json
import subprocess
from pathlib import Path

ROOT = Path('/home/luqie/projects/mmd')


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


for phase in ['p0', 'p1', 'p2']:
    base = ROOT / f'runs/research/align_next_{phase}_20261208'
    doc = read(base / 'status.json')
    if not doc:
        print(f'{phase.upper()}: not started / no receipt')
        continue
    fields = [f"{phase.upper()}: {doc.get('status', 'unknown')}", f"stage={doc.get('stage', '?')}"]
    for key in ['exit_code', 'reason', 'gpu_wall_seconds', 'gpu_seconds', 'gpu_seconds_used', 'optimizer_steps', 'total_steps']:
        if doc.get(key) is not None:
            fields.append(f'{key}={doc[key]}')
    print(' '.join(fields))
v2 = read(ROOT / 'runs/ops/rpsb-v2-20261208/status.json')
print(f"V2: {v2.get('status', '?')} exit={v2.get('exit_code', '?')}")
try:
    result = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader'],
                            text=True, capture_output=True, timeout=10, check=True)
    print('GPU: ' + result.stdout.strip())
except (OSError, subprocess.SubprocessError):
    print('GPU: unavailable')
