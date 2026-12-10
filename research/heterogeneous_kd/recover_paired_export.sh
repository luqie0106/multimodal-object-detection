#!/usr/bin/env bash
# Resume the frozen pair from ordinary Final EMA. Never retrain ordinary.
# Each export runs in a fresh process: the unused evaluator shim is installed once.
set -uo pipefail
ROOT=/home/luqie/projects/mmd
B=$ROOT/runs/ops/heterogeneous-kd-20261210
CODE=$B/deploy-formal-ca0979d
ORIGINAL=$B/paired-3ep-ca0979d-20261210a
OUT=$B/paired-export-recovery-ca0979d-20261210a
PY=$ROOT/.r45-envs/ltdetr/bin/python
CACHE=$B/full-cache-c4e3791
mkdir "$OUT" || exit 2
cd "$CODE" || exit 2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
finish() { rc=$?; printf '%s\n' "$rc" > "$OUT/exit_code.txt"; date -u +%FT%TZ > "$OUT/end.txt"; exit "$rc"; }
trap finish EXIT
date -u +%FT%TZ > "$OUT/start.txt"
sha256sum -c SHA256SUMS > "$OUT/source_verification.log" 2>&1 || exit 3
cp SOURCE_COMMIT "$OUT/TRAINING_SOURCE_COMMIT"
cp "$0" "$OUT/launcher.sh"
sha256sum "$0" > "$OUT/launcher.sha256"
cp "$B/recovery-checkpoint-ca0979d.json" "$OUT/checkpoint_receipt.json" || exit $?
# New export/control view; historical complete.json, failed export and logs stay untouched.
mkdir "$OUT/ordinary" || exit $?
ln -s "$ORIGINAL/ordinary/final-ema.pth" "$OUT/ordinary/final-ema.pth" || exit $?
cp "$ORIGINAL/ordinary/complete.json" "$OUT/ordinary/complete.json" || exit $?
stage() {
  name=$1; shift
  printf '%s\n' "$name" > "$OUT/stage.txt"
  date -u +%FT%TZ > "$OUT/$name.start.txt"
  "$@" > "$OUT/$name.stdout.log" 2> "$OUT/$name.stderr.log"
  rc=$?; printf '%s\n' "$rc" > "$OUT/$name.exit_code.txt"
  date -u +%FT%TZ > "$OUT/$name.end.txt"
  return "$rc"
}
stage ordinary-export-score /usr/bin/timeout --signal=TERM --kill-after=15 600 "$PY" -B -m research.heterogeneous_kd.post_export --root "$ROOT" --run "$OUT/ordinary" --out "$OUT/ordinary/h600-export-score" --device cuda || exit $?
CANDIDATE=$OUT/ordinary/h600-export-score/real/candidates.json.gz
CANDIDATE_SHA=$(sha256sum "$CANDIDATE" | cut -d' ' -f1) || exit 3
stage ordinary-pools env CUDA_VISIBLE_DEVICES= /usr/bin/timeout --signal=TERM --kill-after=15 900 "$PY" -B -m research.heterogeneous_kd.fixed_pool --root "$ROOT" --candidate "$CANDIDATE" --candidate-sha "$CANDIDATE_SHA" --out "$OUT/ordinary-pools" || exit $?
# The original trainer and all numerical/config identities are unchanged.
# KD's own completed checkpoint is exported by a fresh process as well.
stage kd-train /usr/bin/timeout --signal=TERM --kill-after=15 3900 "$PY" -B -m research.heterogeneous_kd.train --root "$ROOT" --mode train --arm kd --device cuda --epochs 3 --seed 20261209 --max-wall-seconds 3600 --max-gpu-seconds 3000 --run "$OUT/kd" --cache "$CACHE/C4" --cache "$CACHE/ECDet" --coverage-receipt "$B/p0-cpu-e01dfd6/coverage.json" --control-run "$OUT/ordinary" --control-pool-receipt "$OUT/ordinary-pools/complete.json" --skip-export || exit $?
stage kd-export-score /usr/bin/timeout --signal=TERM --kill-after=15 600 "$PY" -B -m research.heterogeneous_kd.post_export --root "$ROOT" --run "$OUT/kd" --out "$OUT/kd/h600-export-score" --device cuda || exit $?
CANDIDATE=$OUT/kd/h600-export-score/real/candidates.json.gz
CANDIDATE_SHA=$(sha256sum "$CANDIDATE" | cut -d' ' -f1) || exit 3
stage kd-pools env CUDA_VISIBLE_DEVICES= /usr/bin/timeout --signal=TERM --kill-after=15 900 "$PY" -B -m research.heterogeneous_kd.fixed_pool --root "$ROOT" --candidate "$CANDIDATE" --candidate-sha "$CANDIDATE_SHA" --out "$OUT/kd-pools" || exit $?
printf '{"status":"complete","exit_code":0,"ordinary_retrained":false,"ordinary_epochs_reused":3,"kd_epochs":3,"ordinary_and_kd_full_h600_and_both_fixed_pools":true}\n' > "$OUT/complete.json"
printf 'complete\n' > "$OUT/stage.txt"
