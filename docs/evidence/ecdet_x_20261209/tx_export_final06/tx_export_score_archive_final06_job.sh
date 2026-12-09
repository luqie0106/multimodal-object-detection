#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/home/luqie/projects/mmd/runs/research/ecdet_x_migration_20261209
SCRIPT_DIR="$ROOT/root-final04-source"
PYTHON=/home/luqie/projects/mmd/.r45-envs/ltdetr/bin/python
CPU_RECEIPT="$ROOT/tx-cpu-load-04/cpu-load/receipt.json"
CONFIG="$ROOT/config-overlay-03/ecdet/ecdet_x_tx_1024_mmd_formal.yml"

RUN_ID=${1:?pass a fresh export attempt id}
TRAIN_RUN_ID=${2:?pass the completed GPU admission run id}
SOURCE_STAGE=${3:-source-guarded-03}
if [[ ! "$RUN_ID" =~ ^[a-zA-Z0-9._-]+$ || ! "$TRAIN_RUN_ID" =~ ^[a-zA-Z0-9._-]+$ ]]; then
  printf 'Invalid run id.\n' >&2
  exit 2
fi
if [[ ! "$SOURCE_STAGE" =~ ^source-guarded-[0-9]{2}$ ]]; then
  printf 'Invalid source stage: %s\n' "$SOURCE_STAGE" >&2
  exit 2
fi
SOURCE_ROOT="$ROOT/$SOURCE_STAGE/ecdetseg"
SOURCE_PATCH_RECEIPT="$ROOT/$SOURCE_STAGE/prepare_source_receipt.json"
TRAIN_DIR="$ROOT/gpu-admission-$TRAIN_RUN_ID"
TRAIN_RECEIPT="$TRAIN_DIR/admission_receipt.json"
CHECKPOINT="$TRAIN_DIR/admission_last.pth"
OUT="$ROOT/export-$RUN_ID"
JOB_DIR="$ROOT/export-job-$RUN_ID"
if [[ -e "$OUT" || -e "$JOB_DIR" ]]; then
  printf 'Refusing to overwrite export attempt: %s\n' "$OUT" >&2
  exit 2
fi
if [[ ! -f "$TRAIN_RECEIPT" || ! -f "$CHECKPOINT" || ! -f "$CPU_RECEIPT" \
      || ! -f "$SOURCE_PATCH_RECEIPT" ]]; then
  printf 'Passed training receipt, admission checkpoint, CPU receipt or source patch receipt is missing.\n' >&2
  exit 3
fi

mkdir -m 700 "$JOB_DIR"
exec >"$JOB_DIR/stdout.log" 2>"$JOB_DIR/stderr.log"
finish() {
  code=$?
  trap - EXIT
  printf '%s\n' "$code" >"$JOB_DIR/exit_code.tmp"
  mv "$JOB_DIR/exit_code.tmp" "$JOB_DIR/exit_code.txt"
  if [[ -d "$OUT" ]]; then cp "$JOB_DIR/exit_code.txt" "$OUT/exit_code.txt"; fi
  exit "$code"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

"$PYTHON" -B "$SCRIPT_DIR/export_score_archive_fixed06.py" \
  --source-root "$SOURCE_ROOT" \
  --source-patch-receipt "$SOURCE_PATCH_RECEIPT" \
  --config "$CONFIG" \
  --checkpoint "$CHECKPOINT" \
  --training-receipt "$TRAIN_RECEIPT" \
  --cpu-load-receipt "$CPU_RECEIPT" \
  --output-dir "$OUT" \
  --subset-images 8
