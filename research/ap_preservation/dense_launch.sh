#!/bin/bash
# Only existing FIFO may invoke; at most one durable unit, no automatic retry.
set -euo pipefail
umask 077
cd "$HOME/projects/mmd"
d="$PWD/runs/research/ecdet-dense-a700-20261216a-idleorder"
unit=mmd-ecdet-dense-a700-20261216a-idleorder
if mkdir "$d/claimed" 2>/dev/null; then
  (cd "$d"; sha256sum -c frozen.sha256)
  set +e
  systemd-run --user --wait --unit="$unit" --service-type=exec \
     --property="WorkingDirectory=$PWD" --property=Restart=no \
     --property=RuntimeMaxSec=12210s --property=TimeoutStopSec=5s --property=KillMode=control-group \
     --property=CPUQuota=400% --property=MemoryMax=10737418240 --property=MemorySwapMax=0 \
     --property=MemoryAccounting=yes --property=Nice=10 --property=UMask=0077 \
     --property="StandardOutput=append:$d/run.log" --property="StandardError=append:$d/run.log" \
     --property="ExecStopPost=/bin/bash $d/dense_receipt.sh" \
     --setenv="PYTHONPATH=$PWD" --setenv=PYTHONDONTWRITEBYTECODE=1 \
     --setenv="DENSE_SOURCE=$(cat "$d/source")" \
     --setenv=CUDA_VISIBLE_DEVICES=0 --setenv=OMP_NUM_THREADS=2 \
     --setenv=MKL_NUM_THREADS=2 --setenv=OPENBLAS_NUM_THREADS=2 \
     /bin/bash "$d/dense_service.sh"
  rc=$?
  set -e
  printf '%s\n' "$rc" >"$d/systemd-run.exit"
fi
while [[ "$(systemctl --user show "$unit.service" -p ActiveState --value)" =~ ^(active|activating|deactivating|reloading)$ ]]; do sleep 2; done
if [[ -s "$d/service.receipt" ]]; then
  cat "$d/service.receipt"
  if grep -qx 'exit_status=0' "$d/service.receipt" && test -s "$d/result.json"; then
    echo 'Independent B700 comparison complete. No auto-promotion.'
  else
    echo 'STOP or engineering-incomplete; see the terminated child receipt. No retry.'
  fi
elif [[ "$(systemctl --user show "$unit.service" -p LoadState --value)" == not-found ]]; then
  echo 'Child unstarted or receipt missing, no retry.' >"$d/unstarted.txt"
else
  exit 77
fi
