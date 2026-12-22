#!/bin/bash
set -eu
R=$HOME/projects/mmd; P=$HOME/miniconda3/envs/fusion/bin/python; D=$HOME/.local/share/mmd-q-ssd-20261221/dot-edges-native-1222
cd "$R"; test "$(findmnt --noheadings -T "$D" -o SOURCE|cut -d'[' -f1)" = /dev/nvme0n1p3
pyrepo=$(mktemp -d /tmp/mmd-edgebox-wheel.XXXXXXXX); export EDGE_ROOT="$D" EDGE_COMPAT="$pyrepo" CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$P" -B - <<'PY'
import hashlib,json,os,zipfile
from pathlib import Path
p=Path(os.environ['EDGE_ROOT']);v=Path(os.environ['EDGE_COMPAT']);m=json.loads((p/'donor.json').read_bytes());w=p/m['wheel'];assert hashlib.sha256(w.read_bytes()).hexdigest()==m['wheel_sha256']
with zipfile.ZipFile(w) as z:
 assert all(not a.startswith('/') and '..' not in Path(a).parts for a in z.namelist());z.extractall(v)
PY
PYTHONPATH="$pyrepo" "$P" -Bu "$D/blind.py"
"$P" -Bu "$D/audit.py"
