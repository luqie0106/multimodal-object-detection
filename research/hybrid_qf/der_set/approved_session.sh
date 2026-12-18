#!/bin/bash
# Sealed runner prepared for independent user approval; it never enqueues itself.
set -euo pipefail
test $# = 2
root="$(realpath "$1")"
out="$(realpath "$2")"
S="$(cd "$(dirname "$0")"; pwd)"
cd "$root"
test "$root" = "$HOME/projects/mmd"
export PYTHONPATH="$root:$S" CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py="$root/.r45-envs/ltdetr/bin/python"
source="$S"
(
 cd "$source"
 sha256sum --check --strict SHA256SUMS
)
"$py" - "$out" <<'PY'
from pathlib import Path
import sys
from run_head import approved
p=Path(sys.argv[1])
approved(p,False)
assert {x.name for x in p.iterdir()}=={'owner-approved.json'}
PY
# Read-only CPU qualification before taking the producer lock. Does not touch GPU.
"$py" "$S/bind_inputs.py" full "$out"
test "$(du -sb "$out" | cut -f1)" -lt 1073741824
"$py" "$S/score_oof.py" "$out" verify-ref
(
    flock -n 9
    export MMD_GPU_LOCK_FD=9 CUDA_VISIBLE_DEVICES=0
    read -r begin _ </proc/uptime
    trap 'read -r end _ </proc/uptime; awk -v x="$begin" -v y="$end" '"'"'BEGIN {printf "%.2f\n", y-x}'"'"' >"$out/gpu-lock-seconds.txt"' EXIT
    export DER_DEADLINE="$(/usr/bin/python3 -c 'import time;print(time.monotonic()+1077)')"
    timeout -s TERM -k 2s 1074 "$py" "$S/run_head.py" train "$out"
) 9<>"$root/runs/ops/mmd-next-stage-20261209.gpu.lock"
export CUDA_VISIBLE_DEVICES=
"$py" "$S/score_oof.py" "$out"
test "$(du -sb "$out" | cut -f1)" -lt 1073741824
