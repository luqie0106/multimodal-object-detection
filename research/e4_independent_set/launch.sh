#!/bin/bash
set -euo pipefail
umask 077
cd "$HOME/projects/mmd"
D="$PWD/runs/research/e4-independent-set-20261219a-r1"
P="$PWD/runs/ops/r45-production-20261207/prodenv/bin/python"
Q="$PWD/runs/ops/training-queue/state.json"
tag="${1:?frozen ready SHA}"
core="${2:?exact physical-core or explicitly verified exclusive sibling selected by sole operator}"
[[ "$tag" =~ ^[0-9a-f]{64}$ ]] && [[ "$core" =~ ^(5|6|13)$ ]]
test ! -e "$D/result"
systemctl --user is-active --quiet mmd-cpu-sidecar-guard-20261217a.service
/usr/bin/python3 -B - "$Q" "$D" "$tag" <<'PY'
from pathlib import Path
import hashlib,json,sys
p,d,t=sys.argv[1:];q=json.loads(Path(p).read_bytes());d=Path(d)
assert hashlib.sha256((d/'ready.json').read_bytes()).hexdigest()==t
a=json.loads((d/'independent-review.json').read_bytes())
assert a['outcome']=='INDEPENDENT_PASS_E4_BODY_AND_SEAL' and a['ready_sha256']==t
assert not q.get('release_fence') and not any(r['status']=='running' and r['spec'].get('gpu') for r in q['tasks'])
PY
N=mmd-e4-independent-set-20261219a-r1.service
/usr/bin/python3 -Bu "$PWD/runs/ops/cpu-sidecar-guard-20261217a/control.py" reserve "$N" 4 "$core" 4096 0
systemd-run --user --wait --pipe --service-type=exec --working-directory="$PWD" --unit="${N%.service}" \
  -p "CPUAffinity=$core" -p "AllowedCPUs=$core" -p CPUQuota=100% -p LimitCPU=1080 -p RuntimeMaxSec=1440 \
  -p MemoryAccounting=yes -p MemoryHigh=3584M -p MemoryMax=4096M -p MemorySwapMax=0 \
  -p Nice=19 -p IOSchedulingClass=idle -p IOWeight=15 -p KillMode=control-group -p TimeoutStopSec=3s -p UMask=0077 \
  --setenv=CUDA_VISIBLE_DEVICES= --setenv=OMP_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 \
  --setenv=NUMBA_NUM_THREADS=1 --setenv=PYTHONDONTWRITEBYTECODE=1 \
  "$P" -Bu "$D/source/run_e4.py" run "$tag" --core "$core"
