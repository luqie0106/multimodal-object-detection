#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$HOME/projects/mmd"
d="$PWD/runs/ops/training-queue/day-approved-follow-20261219a"
q="$PWD/runs/ops/training-queue/state.json"
unit=mmd-afternoon-native-follow-20261219a.service
[[ $(date +%s) -lt 1797663600 ]]
[[ $(sha256sum "$q" | cut -f1 -d' ') == 7d4e52cdd49e56791ace0c0e202757ce7091f8fc0b947a1612648cf9bb121009 ]]
[[ $(sha256sum "$d/follow.py" | cut -f1 -d' ') == d25f8b5ff3988e5a77b6c0aa11175e9dc5fca994641b7c80b00de75319a044ac ]]
[[ $(sha256sum "$d/cold-dry.json" | cut -f1 -d' ') == 5d644bc781dd83856d9a09dc6de653d1d6afee9d9355c5fdfe25b3a057ccaef2 ]]
[[ ! -e "$d/observer-armed.json" && ! -e "$d/operator-stop" ]]
[[ $(systemctl --user show "$unit" -pLoadState --value) == not-found ]]
[[ $(systemctl --user show mmd-h2x-e10-15h-gate-20261219a.timer -pSubState --value) == waiting ]]
[[ $(loginctl show-user "$(id -u)" -pLinger --value) == yes ]]
# Verify exact owner/accounted, CPU-only unit starts before H2 foreground baseline.
# Takes no project scores, model, queue run token, or GPU lease.
ttl=$((1797688920-$(date +%s)))
[[ $ttl -ge 25200 && $ttl -le 30000 ]]
/usr/bin/env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -Bu "$d/follow.py" validate
systemd-run --user --unit="${unit%.service}" --working-directory="$PWD"   -pType=exec -pRestart=no -pKillMode=control-group -pTimeoutStopSec=3s -pNice=19 -pIOSchedulingClass=idle -pUMask=0077   -pMemoryAccounting=yes -pMemoryHigh=48M -pMemoryMax=96M -pMemorySwapMax=0   -pCPUAccounting=yes -pAllowedCPUs=7 -pCPUAffinity=7 -pCPUQuota=5% -pLimitCPU=60 -pTasksMax=12 -p"RuntimeMaxSec=$ttl"   --setenv=CUDA_VISIBLE_DEVICES= --setenv=FOLLOW_CPU_ONLY=1 --setenv=PYTHONDONTWRITEBYTECODE=1   --setenv=MMD_QUEUE_RUN_TOKEN= --setenv=OMP_NUM_THREADS=1   /usr/bin/python3 -Bu "$d/follow.py" watch
for j in {1..5}; do
  if [[ -s "$d/observer-armed.json" ]]; then break; fi
  sleep .3
done
test -s "$d/observer-armed.json"
systemctl --user show "$unit" -pActiveState -pSubState -pMainPID -pInvocationID -pTransient   -pRuntimeMaxUSec -pAllowedCPUs -pMemoryMax -pMemorySwapMax -pCPUQuotaPerSecUSec -pRestart
cat "$d/observer-armed.json"
sha256sum "$q" "$d/observer-armed.json"
