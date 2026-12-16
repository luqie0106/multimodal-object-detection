#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../../.."
repo="$PWD"
job="$repo/runs/production/e-side-realhs-20261216a"
unit=mmd-e-side-realhs-20261216a-resume
src="$job/resume-src"
[[ "$repo" == "$HOME/projects/mmd" && -s "$src/resume-release.json" && ! -e "$job/resume.dispatch.invoked" && ! -e "$job/resume.started" && -s "$job/failure.json" && ! -e "$job/complete.json" ]]
( cd "$src"; sha256sum -c --quiet SHA256SUMS )
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; then
  printf '%s\n' 'BLOCKED_GPU_ALREADY_IN_USE' >&2
  exit 1
fi
flock -n "$repo/runs/ops/mmd-next-stage-20261209.gpu.lock" /usr/bin/true
systemctl --user is-active --quiet mmd-training-queue.service
( set -o noclobber; date -u +%FT%TZ > "$job/resume.dispatch.invoked" )
set +e
systemd-run --user --wait --unit="$unit" --working-directory="$repo" \
    --property=Type=exec --property=RuntimeMaxSec=1488 \
    --property=MemoryMax=8G --property=MemorySwapMax=0 --property=CPUQuota=200% \
    --property=Nice=19 --property=IOSchedulingClass=idle --property=TasksMax=48 \
    --property=KillMode=control-group --property=TimeoutStopSec=4 --property=Restart=no --property=UMask=0077 \
    "--property=StandardOutput=append:$job/service.resume.log" "--property=StandardError=append:$job/service.resume.log" \
    --setenv=PYTHONDONTWRITEBYTECODE=1 --setenv=CUDA_VISIBLE_DEVICES= \
    /usr/bin/python3 -Bu "$src/resume.py"
code=$?
set -e
printf '%s\n' "$code" > "$job/service.resume.exit_code"
systemctl --user show "$unit" -p ActiveState -p Result -p ExecMainStatus -p InvocationID > "$job/service.resume.state" || true
if (( code )); then
    if ! systemctl --user is-active --quiet "$unit"; then
        echo "Terminal engineering stop; no retry"; exit 0
    fi
    echo "Unexpected live child; FIFO fails closed" >&2; exit "$code"
fi
test -s "$job/complete.json" && test -s "$job/delivery/results.zip"

