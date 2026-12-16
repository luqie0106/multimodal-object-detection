#!/bin/bash
# Sole interface: existing TX serial_queue worker. Do not call from SSH.
set -euo pipefail
umask 077
cd "$HOME/projects/mmd"
d="$PWD/runs/research/rf2-hx-r3-20261216a-idrepair"
unit=mmd-rf2-hx-r3-20261216a-idrepair
test -s "$d/approved_runtime.json"
if mkdir "$d/claimed" 2>/dev/null; then
    (cd "$d"; sha256sum -c frozen.sha256)
    set +e
    systemd-run --user --wait --unit="$unit" --service-type=exec \
      --property="WorkingDirectory=$PWD" --property=Restart=no \
      --property=RuntimeMaxSec=872s --property=TimeoutStopSec=2s \
      --property=AllowedCPUs=6 --property=CPUAffinity=6 --property=CPUQuota=100% \
      --property=MemoryMax=3221225472 --property=MemorySwapMax=0 --property=MemoryAccounting=yes \
      --property=Nice=19 --property=IOSchedulingClass=idle --property=LimitCPU=702 --property=UMask=0077 \
      --property="StandardOutput=append:$d/run.log" --property="StandardError=append:$d/run.log" \
      --property="ExecStopPost=/bin/bash $d/receipt.sh" \
      --setenv=CUDA_VISIBLE_DEVICES= --setenv=PYTHONDONTWRITEBYTECODE=1 \
      --setenv=OMP_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 \
      --setenv=BLIS_NUM_THREADS=1 --setenv=NUMBA_NUM_THREADS=1 --setenv=NUMEXPR_NUM_THREADS=1 \
      --setenv="FROZEN_SHA=$(cat "$d/source")" /bin/bash "$d/service.sh"
    rc=$?
    set -e
    printf '%s\n' "$rc" >"$d/systemd-run.exit"
fi
# If the queue worker ever recovered, reattach rather than run twice.
while [[ "$(systemctl --user show "$unit.service" -p ActiveState --value)" =~ ^(active|activating|deactivating|reloading)$ ]]; do sleep 2; done
if [[ -e "$d/service.receipt" ]]; then
    cat "$d/service.receipt"
    if [[ -s "$d/result.json" ]] && grep -qx 'exit_status=0' "$d/service.receipt"; then
        echo "Independent R3 development completed; no auto-promotion."
    else
        echo "R3 INCOMPLETE: see child service receipt; no retry, no downstream A."
    fi
elif [[ "$(systemctl --user show "$unit.service" -p LoadState --value)" == not-found ]]; then
    echo "R3 INCOMPLETE: service could not start or receipt absent; no retry." | tee "$d/unstarted.txt"
else
    echo "Unresolved service; do not dispatch concurrently." >&2
    exit 77
fi
# A's scientific outcome / engineering STOP is not a failed dependency of any
# unrelated queued experiment. Child status and detailed budget are independent.
