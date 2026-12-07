#!/usr/bin/env bash
set -uo pipefail
ATTEMPT=${1:?fresh attempt directory required}
ROOT=/home/luqie/projects/mmd
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
mkdir -p "$ATTEMPT/logs"
cd "$ROOT" || exit 1
nice -n 19 ionice -c 3 "$ROOT/.r45-envs/ltdetr/bin/python" -B -u "$ATTEMPT/src/run.py" \
  --root "$ROOT" --plan "$ATTEMPT/src/plan.json" --output "$ATTEMPT/results" --stage all --workers 4 \
  >"$ATTEMPT/logs/stdout.log" 2>"$ATTEMPT/logs/stderr.log"
RC=$?
printf '%s\n' "$RC" > "$ATTEMPT/exit_code.txt"
exit "$RC"
