#!/bin/zsh
# Pull only small R18 evidence, never datasets/wheels/checkpoints or active R15 files.
set -euo pipefail
cd "${0:A:h}"
mkdir -p runs/ops/r18-preparation
scp 'tianxuan:C:/Users/96451/projects/mmd/runs/ops/r18-preparation/evidence.zip' runs/ops/r18-preparation/windows-evidence.zip
python3 - <<'PY'
from pathlib import Path
import zipfile
root=Path('runs/ops/r18-preparation/windows-evidence')
root.mkdir(exist_ok=True)
with zipfile.ZipFile('runs/ops/r18-preparation/windows-evidence.zip') as z:
    for info in z.infolist():
        dest=(root/info.filename).resolve()
        if not dest.is_relative_to(root.resolve()):raise ValueError('Unsafe evidence ZIP')
    z.extractall(root)
PY
