#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/home/luqie/projects/mmd/runs/research/ecdet_x_migration_20261209
SCRIPT_DIR="$ROOT/agent-scripts-02"
PYTHON=/home/luqie/projects/mmd/.r45-envs/ltdetr/bin/python

JOB_ID=${1:?pass a fresh recovery attempt id}
OUTPUT_ID=${2:?pass a fresh admission output id}
if [[ ! "$JOB_ID" =~ ^[a-zA-Z0-9._-]+$ || ! "$OUTPUT_ID" =~ ^[a-zA-Z0-9._-]+$ ]]; then
  printf 'Invalid recovery id.\n' >&2
  exit 2
fi
JOB_DIR="$ROOT/gpu-replay-$JOB_ID"
OUTPUT_DIR="$ROOT/gpu-admission-$OUTPUT_ID"
if [[ -e "$JOB_DIR" || -e "$OUTPUT_DIR" ]]; then
  printf 'Refusing to overwrite recovery output.\n' >&2
  exit 2
fi
mkdir -m 700 "$JOB_DIR"
exec >"$JOB_DIR/stdout.log" 2>"$JOB_DIR/stderr.log"
finish() {
  code=$?
  trap - EXIT
  printf '%s\n' "$code" >"$JOB_DIR/exit_code.tmp"
  mv "$JOB_DIR/exit_code.tmp" "$JOB_DIR/exit_code.txt"
  exit "$code"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1

"$PYTHON" -B "$SCRIPT_DIR/replay_pair_admission.py" \
  --output-dir "$OUTPUT_DIR" \
  --attempt-id "$JOB_ID"
