#!/bin/bash
set -euo pipefail
umask 077
cd "$HOME/projects/mmd"
LAB="$PWD/runs/ops/fifo-isolation-live-proof-20261219a"
GUARD="$PWD/runs/ops/cpu-sidecar-guard-20261217a"
UNIT=mmd-native-fifo-acceptance-20261219a.service
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
unset MMD_GPU_LOCK_FD MMD_QUEUE_RUN_TOKEN
[[ ! -e "$LAB/start.txt" && ! -e "$LAB/scratch" && ! -e "$LAB/proof" ]]
systemctl --user is-active --quiet mmd-cpu-sidecar-guard-20261217a.service
/usr/bin/python3 -Bu - <<'PY'
import datetime as dt,fcntl,json,subprocess
from pathlib import Path
q=json.loads(Path('runs/ops/training-queue/state.json').read_text())
assert (q.get('paused') and q.get('pause_policy')==dict(manual=True,system=None)
    and not q.get('release_fence') and not any(r['status']=='running' for r in q['tasks']))
t=[r for r in q['tasks'] if r['spec']['id']=='ecdet-x-context-paired-20261219a-r1']
assert len(t)==1 and t[0]['status'] in ('done','failed') and t[0]['release_proof']['safe']
assert dt.datetime.now(dt.timezone.utc)<dt.datetime(2026,12,19,6,55,tzinfo=dt.timezone.utc)
with open('runs/ops/mmd-next-stage-20261209.gpu.lock','r+b') as f:
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    c=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=5)
    assert not c.strip()
    fcntl.flock(f,fcntl.LOCK_UN)
PY
(
  flock -n 3
  /usr/bin/python3 -Bu "$GUARD/control.py" reserve "$UNIT" 1 7 1024 0 > "$LAB/reserve.json"
  systemd-run --user --unit="${UNIT%.service}" --working-directory="$PWD" \
    -pType=exec -pNice=19 -pIOSchedulingClass=idle -pUMask=0077 -pMemoryAccounting=yes -pCPUAccounting=yes \
    -pMemoryMax=1G -pMemorySwapMax=0 -pAllowedCPUs=7 -pCPUAffinity=7 -pCPUQuota=100% -pOOMPolicy=kill \
    -pRuntimeMaxSec=120s -pTimeoutStopSec=3s -pKillMode=control-group -pRestart=no -pTasksMax=24 \
    -pLimitFSIZE=1048576 -pLimitCPU=30 -p"StandardOutput=append:$LAB/lab.stdout.log" \
    -p"StandardError=append:$LAB/lab.stderr.log" \
    --setenv=CUDA_VISIBLE_DEVICES= --setenv=PYTHONDONTWRITEBYTECODE=1 --setenv=OMP_NUM_THREADS=1 \
    --setenv=MKL_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 /usr/bin/python3 -Bu "$LAB/harness-v4.py" \
    > "$LAB/start.txt"
) 3<>"$GUARD/replay-heavy.lock"
