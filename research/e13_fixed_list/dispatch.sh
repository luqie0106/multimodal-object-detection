#!/usr/bin/env bash
# Exact preregistration after sole operator confirms a new native-safe CPU window.
set -euo pipefail
umask 077
root="$HOME/projects/mmd"
b="$root/runs/research/e13-fixed-list-20261219a"
g="$root/runs/ops/cpu-sidecar-guard-20261217a"
u=mmd-e13-fixed-list-20261219a.service
cd "$root"
(cd "$b/source" && sha256sum --strict --quiet -c WORKLOAD_SHA256SUMS)
test ! -e "$b/result" && test ! -e "$b/reservation.json"
systemctl --user is-active --quiet mmd-cpu-sidecar-guard-20261217a.service
/usr/bin/python3 - "$b" "$g" "$u" <<'PY'
from pathlib import Path
import fcntl,json,sys,time
b,g,u=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
ps=json.loads((b/'permit.json').read_text())
w=json.loads((b/'sole-window.json').read_text())
now=time.time()
assert (ps['unit']==u and ps['approval']=='Sentinel_97e7ac7038fc81919e1b813712b63a56'
    and ps['limits']==dict(cpu_s=600,wall_s=840,ram=4<<30,disk=192<<20,swap=0,gpu=0))
assert w['scope']==ps['scope'] and w['unit']==u and w['approved_existing_priority_clearance'] is True
assert w['not_before_epoch_s']<=now<=w['latest_start_epoch_s'] and w['hard_clear_epoch_s']-now>=862
z=json.loads(Path('runs/ops/training-queue/state.json').read_text())
assert z['paused'] and not z.get('release_fence') and not any(t['status']=='running' for t in z['tasks'])
with (g/'replay-heavy.lock').open('r+b') as f:
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
PY
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
test -z "$apps" || test "$apps" = 'No running processes found'
proof=$(/usr/bin/python3 "$g/control.py" reserve "$u" 4 6 4096 0)
( set -o noclobber; printf '%s\n' "$proof" > "$b/reservation.json" )
systemd-run --user --unit="${u%.service}" --working-directory="$root" \
  -pType=exec -pNice=19 -pIOSchedulingClass=idle -pUMask=0077 -pKillMode=control-group \
  -pMemoryAccounting=yes -pMemoryHigh=3G -pMemoryMax=4G -pMemorySwapMax=0 \
  -pCPUAccounting=yes -pCPUQuota=100% -pAllowedCPUs=6 -pCPUAffinity=6 \
  -pRuntimeMaxSec=840 -pLimitCPU=600 -pLimitFSIZE=192937984 -pTimeoutStopSec=5 -pOOMPolicy=kill -pRestart=no \
  -p"StandardOutput=append:$b/run.log" -p"StandardError=append:$b/run.log" \
  --setenv=CUDA_VISIBLE_DEVICES= --setenv=OMP_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 \
  --setenv=OPENBLAS_NUM_THREADS=1 --setenv=NUMEXPR_NUM_THREADS=1 --setenv=NUMBA_NUM_THREADS=1 \
  --setenv=PYTHONDONTWRITEBYTECODE=1 --setenv=PYTHONNOUSERSITE=1 \
  /usr/bin/taskset -c 6 "$root/runs/ops/r45-production-20261207/prodenv/bin/python" -Bu \
  "$b/source/run_e13.py" --permit "$b/permit.json" --out "$b/result"
