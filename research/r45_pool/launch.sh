#!/usr/bin/env bash
# Run on tx only; a fresh attempt directory and unit are required.
set -euo pipefail
ROOT=/home/luqie/projects/mmd
ATTEMPT=${1:?absolute fresh attempt path required}
mkdir -p "$ATTEMPT/logs"
test ! -e "$ATTEMPT/exit_code.txt"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
cd "$ROOT"
set +e
nice -n 19 ionice -c 3 "$ROOT/.r45-envs/ltdetr/bin/python" -B -u \
  "$ATTEMPT/src/run.py" --root "$ROOT" --output "$ATTEMPT/results" \
  >"$ATTEMPT/logs/stdout.log" 2>"$ATTEMPT/logs/stderr.log"
RC=$?
printf '%s\n' "$RC" > "$ATTEMPT/exit_code.txt"
exit "$RC"
