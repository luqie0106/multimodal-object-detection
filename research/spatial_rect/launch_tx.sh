#!/usr/bin/env bash
set -uo pipefail

TASK_ROOT=/home/luqie/projects/mmd
RUN_DIR=/home/luqie/projects/mmd/runs/ops/spatial-rect-c4-fixed16-20261207/attempt-05
PYTHON=/home/luqie/projects/mmd/.r45-envs/ltdetr/bin/python

if [[ -e "$RUN_DIR" ]]; then
  printf 'output_exists=%s\n' "$RUN_DIR" >&2
  exit 73
fi
mkdir -p "$RUN_DIR"
cd "$TASK_ROOT" || exit 72

set +e
taskset -c 6 nice -n 19 ionice -c 3 -n 7 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1 "$PYTHON" -B research/spatial_rect/cpu_admission.py --root "$TASK_ROOT" --output "$RUN_DIR/results" > "$RUN_DIR/stdout.log" 2> "$RUN_DIR/stderr.log"
status=$?
printf '%s\n' "$status" > "$RUN_DIR/exit_code.txt"
printf 'status=%s\nstdout=%s\nstderr=%s\nexit_code=%s\n' "$status" "$RUN_DIR/stdout.log" "$RUN_DIR/stderr.log" "$RUN_DIR/exit_code.txt"
exit "$status"
