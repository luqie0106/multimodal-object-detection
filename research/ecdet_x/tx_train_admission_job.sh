#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/home/luqie/projects/mmd/runs/research/ecdet_x_migration_20261209
SCRIPT_DIR="$ROOT/agent-scripts-02"
PYTHON=/home/luqie/projects/mmd/.r45-envs/ltdetr/bin/python
CPU_RECEIPT="$ROOT/tx-cpu-load-04/cpu-load/receipt.json"
CONFIG="$ROOT/config-overlay-03/ecdet/ecdet_x_tx_1024_mmd_formal.yml"
WEIGHTS="$ROOT/ecdet_x_o3652coco.pth"

RUN_ID=${1:?pass a fresh run id such as fp16-01 or bf16-01}
AMP_DTYPE=${2:-float16}
SOURCE_STAGE=${3:-source-guarded-03}
if [[ ! "$RUN_ID" =~ ^[a-zA-Z0-9._-]+$ ]]; then
  printf 'Invalid run id: %s\n' "$RUN_ID" >&2
  exit 2
fi
if [[ ! "$SOURCE_STAGE" =~ ^source-guarded-[0-9]{2}$ ]]; then
  printf 'Invalid source stage: %s\n' "$SOURCE_STAGE" >&2
  exit 2
fi
if [[ "$AMP_DTYPE" != float16 && "$AMP_DTYPE" != bfloat16 ]]; then
  printf 'AMP dtype must be float16 or bfloat16.\n' >&2
  exit 2
fi
SOURCE_ROOT="$ROOT/$SOURCE_STAGE/ecdetseg"
SOURCE_PATCH_RECEIPT="$ROOT/$SOURCE_STAGE/prepare_source_receipt.json"
OUT="$ROOT/gpu-admission-$RUN_ID"
if [[ -e "$OUT" ]]; then
  printf 'Refusing to overwrite GPU admission attempt: %s\n' "$OUT" >&2
  exit 2
fi
if [[ ! -f "$CPU_RECEIPT" || ! -f "$WEIGHTS" ]]; then
  printf 'CPU strict-load receipt or canonical checkpoint is missing.\n' >&2
  exit 3
fi
"$PYTHON" -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["status"] == "passed" and d["cuda_initialized"] is False' "$CPU_RECEIPT"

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
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1

"$PYTHON" -B "$SCRIPT_DIR/train_admission.py" \
  --source-root "$SOURCE_ROOT" \
  --source-patch-receipt "$SOURCE_PATCH_RECEIPT" \
  --config "$CONFIG" \
  --pretrained-checkpoint "$WEIGHTS" \
  --output-dir "$OUT" \
  --max-fresh-batches 12 \
  --amp-dtype "$AMP_DTYPE" \
  --budget-attempt-seconds 240 \
  --budget-attempt-batches 12
