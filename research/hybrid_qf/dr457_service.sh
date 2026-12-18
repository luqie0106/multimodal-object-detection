#!/usr/bin/env bash
# Only the separately authorized user service may invoke this finite worker.
set -euo pipefail
J="$(realpath "$1")"
cd "$HOME/projects/mmd"
[[ -s "$J/owner-approved.json" && -s "$J/prep.json" && -s "$J/dr457.py" ]]
[[ "$(/usr/bin/python3 -c 'import os;print(os.environ.get("CUDA_VISIBLE_DEVICES"))')" == 0 ]]
export MMD_GPU_LOCK_FD=9
exec 9<>runs/ops/mmd-next-stage-20261209.gpu.lock
flock -n 9
read -r MMD_DR457_GPU_SINCE MMD_DR457_GPU_DEADLINE < <(
  /usr/bin/python3 -c 'import time; t=time.monotonic();print(t,t+359)')
export MMD_DR457_GPU_SINCE MMD_DR457_GPU_DEADLINE
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD"
PY="$PWD/.r45-envs/ltdetr/bin/python"
# The shared timeout includes both model loads, input pins, probes, validation and disk writes.
timeout -k 1s 358s bash -e -c '
 "$1" -Bu "$2/dr457.py" export D "$2"
 "$1" -Bu "$2/dr457.py" export R "$2"
' dr457 "$PY" "$J"

