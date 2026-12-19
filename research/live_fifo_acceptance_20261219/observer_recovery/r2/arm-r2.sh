#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$HOME/projects/mmd"
d="$PWD/runs/ops/training-queue/day-approved-follow-20261219a-driver-quota-r2"
q="$PWD/runs/ops/training-queue/state.json"
review="${1:?require reviewed exact SHA}"
[[ $review =~ ^[0-9a-f]{64}$ ]]
[[ $(sha256sum "$d/independent-review.json" | cut -d' ' -f1) == "$review" ]]
[[ $(sha256sum "$q" | cut -d' ' -f1) == 6230359b7ca957a71a7bc3f444db133df96a3f7ae99c5262a5aa2097d6766aa9 ]]
[[ $(sha256sum "$d/follow.py" | cut -d' ' -f1) == f7afbdc14516ab4328a0c10ea38b44f3957bf926d89ebbf66f9f83ce1f78fd28 ]]
[[ $(sha256sum "$d/cold-receipt.json" | cut -d' ' -f1) == ca7b918ca821847154ccd9e5d443edad6ed464db74d163c8a5459c44fbf7cc1c ]]
[[ $(sha256sum "$d/release-pins.json" | cut -d' ' -f1) == 5cef90833c8fa70d2fab013a1b1384e7c327195c63eb654f514583994d3fc88d ]]
[[ $(sha256sum "$d/cutoff-fixture.json" | cut -d' ' -f1) == 5702247f3a5fb9f3efedd856e18f1303894550036b392064a0eb112424200599 ]]
[[ $(systemctl --user show mmd-afternoon-native-follow-driver-timeout-r1-20261219a.service -pMainPID --value) == 0 ]]
[[ ! -e "$d/observer-armed.json" && ! -e "$d/operator-stop" ]]
unit=mmd-afternoon-native-follow-driver-quota-r2-20261219a
[[ $(systemctl --user show "$unit.service" -pLoadState --value) == not-found ]]
ttl=$((1797688920-$(date +%s)))
[[ $ttl -gt 720 && $ttl -le 25200 ]]
systemd-run --user --unit="$unit" --working-directory="$PWD" \
  -pType=exec -pRestart=no -pKillMode=control-group -pTimeoutStopSec=3s -pNice=19 -pIOSchedulingClass=idle -pUMask=0077 \
  -pMemoryAccounting=yes -pMemoryHigh=48M -pMemoryMax=96M -pMemorySwapMax=0 \
  -pCPUAccounting=yes -pAllowedCPUs=7 -pCPUAffinity=7 -pCPUQuota=50% -pLimitCPU=60 -pTasksMax=12 -p"RuntimeMaxSec=$ttl" \
  --setenv=CUDA_VISIBLE_DEVICES= --setenv=FOLLOW_CPU_ONLY=1 --setenv=PYTHONDONTWRITEBYTECODE=1 \
  --setenv=MMD_QUEUE_RUN_TOKEN= --setenv=OMP_NUM_THREADS=1 /usr/bin/python3 -Bu "$d/follow.py" watch "$review"
for j in {1..8}; do
 if [[ -s "$d/observer-armed.json" ]]; then break; fi
 sleep .4
done
test -s "$d/observer-armed.json"
systemctl --user show "$unit.service" -pActiveState -pMainPID -pInvocationID -pAllowedCPUs -pCPUQuotaPerSecUSec -pMemoryMax -pMemorySwapMax -pRestart
cat "$d/observer-armed.json"
