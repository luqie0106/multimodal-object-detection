#!/usr/bin/env bash
set -euo pipefail
root=/home/luqie/projects/mmd
stage=${1:?independent persistent R46 stage required}
case "$stage" in "$root"/runs/ops/r46/*) ;; *) exit 2;; esac
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 NUMBA_NUM_THREADS=2
export TMPDIR="$stage" TORCH_HOME="$stage/torch-cache" XDG_CACHE_HOME="$stage/cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
set +e
taskset -c 6,7 nice -n 19 ionice -c 3 "$root/.r45-envs/ltdetr/bin/python" -B "$stage/diagnose.py" --root "$root" --output "$stage/results" --images "${2:-2}" --start-index "${3:-0}" >"$stage/stdout.log" 2>"$stage/stderr.log"
code=$?
printf '%s\n' "$code" >"$stage/exit_code.txt"
exit "$code"
