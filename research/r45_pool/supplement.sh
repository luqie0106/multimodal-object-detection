#!/usr/bin/env bash
set -euo pipefail
ATTEMPT=${1:?attempt required}
ROOT=/home/luqie/projects/mmd
test "$(cat "$ATTEMPT/exit_code.txt")" = 0
test ! -e "$ATTEMPT/supplement.exit_code.txt"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
trap 'rc=$?; printf "%s\n" "$rc" > "$ATTEMPT/supplement.exit_code.txt"' EXIT
cd "$ROOT"
PYTHON="$ROOT/.r45-envs/ltdetr/bin/python"
nice -n 19 ionice -c 3 "$PYTHON" -B -u "$ATTEMPT/src/eligible.py" \
  --root "$ROOT" --results "$ATTEMPT/results" \
  >"$ATTEMPT/logs/eligible.stdout.log" 2>"$ATTEMPT/logs/eligible.stderr.log"
nice -n 19 ionice -c 3 "$PYTHON" -B -u "$ATTEMPT/src/summarize.py" \
  "$ATTEMPT/results" --output "$ATTEMPT/REPORT.md" \
  >"$ATTEMPT/logs/summary.stdout.log" 2>"$ATTEMPT/logs/summary.stderr.log"
