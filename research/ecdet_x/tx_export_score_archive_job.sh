#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/home/luqie/projects/mmd/runs/research/ecdet_x_migration_20261209
SCRIPT_DIR="$ROOT/agent-scripts-02"
PYTHON=/home/luqie/projects/mmd/.r45-envs/ltdetr/bin/python
CPU_RECEIPT="$ROOT/tx-cpu-load-04/cpu-load/receipt.json"
SOURCE_ROOT="$ROOT/source-guarded-03/ecdetseg"
CONFIG="$ROOT/config-overlay-03/ecdet/ecdet_x_tx_1024_mmd_formal.yml"

RUN_ID=${1:?pass a fresh export attempt id}
TRAIN_RUN_ID=${2:?pass the completed GPU admission run id}
if [[ ! "$RUN_ID" =~ ^[a-zA-Z0-9._-]+$ || ! "$TRAIN_RUN_ID" =~ ^[a-zA-Z0-9._-]+$ ]]; then
  printf 'Invalid run id.\n' >&2
  exit 2
fi
TRAIN_DIR="$ROOT/gpu-admission-$TRAIN_RUN_ID"
TRAIN_RECEIPT="$TRAIN_DIR/admission_receipt.json"
CHECKPOINT="$TRAIN_DIR/admission_last.pth"
OUT="$ROOT/export-$RUN_ID"
if [[ -e "$OUT" ]]; then
  printf 'Refusing to overwrite export attempt: %s\n' "$OUT" >&2
  exit 2
fi
if [[ ! -f "$TRAIN_RECEIPT" || ! -f "$CHECKPOINT" || ! -f "$CPU_RECEIPT" ]]; then
  printf 'Passed training receipt, admission checkpoint or CPU receipt is missing.\n' >&2
  exit 3
fi

mkdir -m 700 "$OUT"
exec >"$OUT/stdout.log" 2>"$OUT/stderr.log"
finish() {
  code=$?
  trap - EXIT
  printf '%s\n' "$code" >"$OUT/exit_code.tmp"
  mv "$OUT/exit_code.tmp" "$OUT/exit_code.txt"
  exit "$code"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

"$PYTHON" -B "$SCRIPT_DIR/export_score_archive.py" \
  --source-root "$SOURCE_ROOT" \
  --config "$CONFIG" \
  --checkpoint "$CHECKPOINT" \
  --training-receipt "$TRAIN_RECEIPT" \
  --cpu-load-receipt "$CPU_RECEIPT" \
  --output-dir "$OUT" \
  --subset-images 8
