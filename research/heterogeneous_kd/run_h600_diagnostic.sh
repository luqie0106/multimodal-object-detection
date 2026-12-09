#!/usr/bin/env bash
# One bounded CPU-only H600 geometry diagnostic on TX. No training or inference.
set -u
ROOT=/home/luqie/projects/mmd
RUN="$ROOT/runs/research/heterogeneous-kd-20261209/attempt-01"
PY="$ROOT/runs/ops/r45-production-20261207/prodenv/bin/python"
INPUTS="$RUN/source/inputs.json"
SCRIPT="$RUN/source/diagnose_h600.py"
OUT="$RUN/report.json"
if [[ -e "$OUT" || ! -s "$INPUTS" || ! -s "$SCRIPT" ]]; then
  printf 'refusing to overwrite or missing input\n' >&2
  exit 73
fi
env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    "$PY" -B "$SCRIPT" --inputs "$INPUTS" --out "$OUT" \
    > "$RUN/stdout.log" 2> "$RUN/stderr.log"
rc=$?
printf '%s\n' "$rc" > "$RUN/exit_code.txt"
printf '{"exit_code":%s,"report":"%s"}\n' "$rc" "$OUT"
exit "$rc"
