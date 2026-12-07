#!/usr/bin/env bash
set -uo pipefail
ATTEMPT=${1:?attempt required}
ROOT=/home/luqie/projects/mmd
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
nice -n 19 ionice -c 3 "$ROOT/.r45-envs/ltdetr/bin/python" -B -u "$ATTEMPT/src/eligible.py" \
  --root "$ROOT" --results "$ATTEMPT/results" --prepare-only \
  >"$ATTEMPT/logs/eligible-prep.stdout.log" 2>"$ATTEMPT/logs/eligible-prep.stderr.log"
RC=$?
printf '%s\n' "$RC" > "$ATTEMPT/eligible-prep.exit_code.txt"
exit "$RC"
