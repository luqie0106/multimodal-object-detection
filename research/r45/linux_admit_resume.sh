#!/usr/bin/env bash
# Gate a new Linux run tree through storage, isolated two-step resume and checks.
set -euo pipefail
STORAGE=${1:?Usage: linux_admit_resume.sh STORAGE RUN_DIR SCORING_REPORT_DIR}
RUN_DIR=${2:?Run directory must be new}
SCORING=${3:?Verified scoring report directory}
PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$PROJECT_ROOT"
PYTHON="$PROJECT_ROOT/.r45-envs/ltdetr/bin/python"
export PYTHONPATH="$PROJECT_ROOT"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export LIGHTLY_TRAIN_MODEL_CACHE_DIR="$PROJECT_ROOT/weights/pretrained/ltdetr"
export LIGHTLY_TRAIN_EVENTS_DISABLED=1 NO_ALBUMENTATIONS_UPDATE=1
LOG_DIR="$PROJECT_ROOT/runs/ops/r45-linux-migration/logs"
mkdir -p "$LOG_DIR"
STAMP="admit-$(date -u +%Y%m%dT%H%M%SZ)-$$"
stage() {
    local name=$1
    local expected=$2
    shift 2
    set +e
    "$@" >"$LOG_DIR/$STAMP-$name.stdout.log" 2>"$LOG_DIR/$STAMP-$name.stderr.log"
    local code=$?
    set -e
    printf '%s\n' "$code" >"$LOG_DIR/$STAMP-$name.exit_code.txt"
    if [[ $code != "$expected" ]]; then
        if [[ $code == 0 ]]; then code=1; fi
        printf '%s\n' "$code" >"$LOG_DIR/$STAMP.exit_code.txt"
        exit "$code"
    fi
}
stage prepare 0 "$PYTHON" -B research/r45/linux_admission.py prepare --out "$RUN_DIR" --storage "$STORAGE" --scoring "$SCORING"
stage train-two-steps 75 "$PYTHON" -B research/r45/linux_admission.py train --out "$RUN_DIR"
stage verify 0 "$PYTHON" -B research/r45/linux_admission.py verify --out "$RUN_DIR"
printf '0\n' >"$LOG_DIR/$STAMP.exit_code.txt"
printf 'admission_passed run=%s logs=%s/%s-*\n' "$RUN_DIR" "$LOG_DIR" "$STAMP"
