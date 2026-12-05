#!/usr/bin/env bash
# Run from the copied repository root in an existing compatible Linux env.
# This script installs nothing. Deploy with linux_service.py for detached execution.
set -euo pipefail
RUN_DIR=${1:?Usage: run_linux.sh RUN_DIR DATASET_ROOT [large|base|small] [resume|fresh]}
DATASET_ROOT=${2:?Dataset directory containing visible/ and labels/}
MODEL_SIZE=${3:-large}
RUN_MODE=${4:-resume}
PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$PROJECT_ROOT"
TRAIN_PYTHON=${R45_TRAIN_PYTHON:-$PROJECT_ROOT/.r45-envs/ltdetr/bin/python}
SCORE_PYTHON=${R45_SCORE_PYTHON:-$PROJECT_ROOT/.r45-envs/ltdetr/bin/python}
export PYTHONPATH="$PROJECT_ROOT"
export LIGHTLY_TRAIN_MODEL_CACHE_DIR="$PROJECT_ROOT/weights/pretrained/ltdetr"
export LIGHTLY_TRAIN_CACHE_DIR="$PROJECT_ROOT/cache/r45"
export LIGHTLY_TRAIN_EVENTS_DISABLED=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
STAGE="linux-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$RUN_DIR/logs"
run_stage() {
  local label=$1
  shift
  printf '%s\n' "$label" >"$RUN_DIR/logs/current_stage.txt"
  set +e
  "$@" >"$RUN_DIR/logs/$STAGE-$label.stdout.log" 2>"$RUN_DIR/logs/$STAGE-$label.stderr.log"
  local code=$?
  set -e
  printf '%s\n' "$code" >"$RUN_DIR/logs/$STAGE-$label.exit_code.txt"
  printf '%s\n' "$code" >"$RUN_DIR/logs/last_stage.exit_code.txt"
  if [[ $code != 0 ]]; then
    printf '%s\n' "$code" >"$RUN_DIR/logs/$STAGE.exit_code.txt"
    exit "$code"
  fi
}
resume_args=()
if [[ $RUN_MODE == resume ]]; then resume_args=(--resume); elif [[ $RUN_MODE != fresh ]]; then exit 64; fi
run_stage scoring-check "$SCORE_PYTHON" -B research/r45/evaluate.py --check --output "$RUN_DIR/$STAGE-scoring-check" --asset-root "$PROJECT_ROOT"
if [[ $RUN_MODE == resume ]]; then
  run_stage admission-guard "$TRAIN_PYTHON" -B research/r45/linux_admission.py guard --out "${R45_LINUX_ADMISSION:-$PROJECT_ROOT/runs/ops/r45-linux-migration/admission-01}" --scoring "$RUN_DIR/$STAGE-scoring-check"
fi
run_stage train "$TRAIN_PYTHON" -B research/r45/linux_runtime.py train --size "$MODEL_SIZE" --out "$RUN_DIR/formal" --dataset-root "$DATASET_ROOT" "${resume_args[@]}"
run_stage export-final "$TRAIN_PYTHON" -B research/r45/runtime.py export --out "$RUN_DIR/endpoint-final" --dataset-root "$DATASET_ROOT" --checkpoint "$RUN_DIR/formal/native/exported_models/exported_last.pt"
run_stage score-final "$SCORE_PYTHON" -B research/r45/evaluate.py --candidates "$RUN_DIR/endpoint-final/candidates.json.gz" --output "$RUN_DIR/evaluation-final" --asset-root "$PROJECT_ROOT"
if [[ -f "$RUN_DIR/formal/native/exported_models/exported_best.pt" ]]; then
  run_stage export-best "$TRAIN_PYTHON" -B research/r45/runtime.py export --out "$RUN_DIR/endpoint-best" --dataset-root "$DATASET_ROOT" --checkpoint "$RUN_DIR/formal/native/exported_models/exported_best.pt"
  run_stage score-best "$SCORE_PYTHON" -B research/r45/evaluate.py --candidates "$RUN_DIR/endpoint-best/candidates.json.gz" --output "$RUN_DIR/evaluation-best" --asset-root "$PROJECT_ROOT"
fi
printf '0\n' >"$RUN_DIR/logs/$STAGE.exit_code.txt"
printf 'completed\n' >"$RUN_DIR/logs/current_stage.txt"
