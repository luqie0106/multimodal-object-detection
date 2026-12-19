#!/usr/bin/env bash
# Run once, only after the sole operator confirms the original priority and a full safe window.
set -euo pipefail
umask 077
export TZ=Asia/Shanghai
root="$HOME/projects/mmd"
fixed="$root/runs/research/ecdet-x-context-wbf-bypass-20261219a"
guard="$root/runs/ops/cpu-sidecar-guard-20261217a"
python="$root/runs/ops/r45-production-20261207/prodenv/bin/python"
unit=mmd-ecdet-context-wbf-bypass-20261219a.service
cd "$root"
test -s "$fixed/permit.json"
(cd "$fixed/source" && sha256sum --quiet --strict -c WORKLOAD_SHA256SUMS)
test ! -e "$fixed/result"
test ! -e "$fixed/reservation.json"
test ! -e "$fixed/dispatch.started"
systemctl --user is-active --quiet mmd-cpu-sidecar-guard-20261217a.service
! systemctl --user is-active --quiet "$unit"
cd "$root"
# Identity + lock check is read-only and does not acquire the native GPU lock.
# Exact confirmed deadline for the first protected window; no automatic later start.
# At 14:22:45, a full 32 minutes plus StopSec=5 and transport fits by 14:55.
test "$(date +%F)" = 2026-12-19
[[ "$(date +%T)" < '14:22:45' ]]
/usr/bin/python3 - "$fixed" "$guard" "$unit" <<'PY'
import fcntl,json,sys
from pathlib import Path
root=Path.cwd()
base,guard,unit=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
p=json.loads((base/'permit.json').read_text())
assert (p['approval']=='Sentinel_a57dda01f64c819195b2fe94022cc23c'
        and p['out']==str(base/'result') and p['unit']==unit and p['limits']==dict(
        cpu_core_s=1440,wall_s=1920,mem_bytes=4<<30,disk_bytes=128<<20,gpu=0,swap=0))
state=json.loads((root/'runs/ops/training-queue/state.json').read_text())
assert not state.get('release_fence') and not any(x['status']=='running' for x in state['tasks'])
with (guard/'replay-heavy.lock').open('r+b') as q:
    fcntl.flock(q,fcntl.LOCK_EX|fcntl.LOCK_NB)
PY
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
test -z "$apps" || test "$apps" = 'No running processes found'
# Use sole existing reserve once, at the admitted turn. No queue or service edits.
guard_proof=$(/usr/bin/python3 "$guard/control.py" reserve "$unit" 4 6 4096 0)
( set -o noclobber; printf '%s\n' "$guard_proof" > "$fixed/reservation.json" )
[[ "$(date +%T)" < '14:22:45' ]]
# Persist across SSH disconnects, no restart. Logs are separate from sealed predictions.
systemd-run --user --unit="${unit%.service}" --working-directory="$root" \
  -pType=exec -pNice=19 -pIOSchedulingClass=idle -pUMask=0077 -pKillMode=control-group \
  -pMemoryAccounting=yes -pMemoryHigh=3G -pMemoryMax=4G -pMemorySwapMax=0 \
  -pCPUAccounting=yes -pCPUQuota=100% -pAllowedCPUs=6 -pCPUAffinity=6 \
  -pRuntimeMaxSec=1920 -pLimitCPU=1440 -pLimitFSIZE=125829120 -pTimeoutStopSec=5 -pOOMPolicy=kill -pRestart=no \
  -p"StandardOutput=append:$fixed/score.log" -p"StandardError=append:$fixed/score.log" \
  --setenv=CUDA_VISIBLE_DEVICES= --setenv=OMP_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 \
  --setenv=OPENBLAS_NUM_THREADS=1 --setenv=NUMEXPR_NUM_THREADS=1 --setenv=NUMBA_NUM_THREADS=1 \
  --setenv=PYTHONDONTWRITEBYTECODE=1 --setenv=PYTHONNOUSERSITE=1 \
  /usr/bin/taskset -c 6 "$python" -Bu "$fixed/source/experiment.py" --permit "$fixed/permit.json" --out "$fixed/result"
( set -o noclobber; date -Is > "$fixed/dispatch.started" )
