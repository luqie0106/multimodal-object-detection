#!/usr/bin/env bash
set -uo pipefail
ROOT=/home/luqie/projects/mmd
CODE=${1:?}; OUT=${2:?}
PY=$ROOT/.r45-envs/ltdetr/bin/python
CACHE=$ROOT/runs/ops/heterogeneous-kd-20261210/full-cache-c4e3791
mkdir "$OUT" || exit 2
cd "$CODE" || exit 2
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
finish() { rc=$?; printf '%s\n' "$rc" > "$OUT/exit_code.txt"; exit "$rc"; }
trap finish EXIT
stage() { name=$1; shift; printf '%s\n' "$name" > "$OUT/stage.txt"; "$@" > "$OUT/$name.stdout.log" 2> "$OUT/$name.stderr.log"; rc=$?; printf '%s\n' "$rc" > "$OUT/$name.exit_code.txt"; return "$rc"; }
sha256sum -c SHA256SUMS > "$OUT/source_verification.log" 2>&1 || exit 3
if [[ -n "${PREVIOUS_P0_CPU:-}" ]]; then
  [[ "$(cat "$PREVIOUS_P0_CPU/regression.exit_code.txt")" == 0 && "$(cat "$PREVIOUS_P0_CPU/score-existing.exit_code.txt")" == 0 ]] || exit 4
  printf 'Reused unchanged regression/score sources and successful receipts: %s\n' "$PREVIOUS_P0_CPU" > "$OUT/reused.txt"
else
stage regression "$PY" -B -m unittest research.heterogeneous_kd.test_cache research.heterogeneous_kd.test_p0 || exit $?
stage score-existing /usr/bin/timeout 150 "$PY" -B -c 'import json,sys; from pathlib import Path; from research.heterogeneous_kd.post_export import score_candidate_file, sha; root=Path(sys.argv[1]); old=json.loads((root/"runs/ops/rpsb-final60-pool-20261208/attempt-06/results/manifest.json").read_text()); asset=old["inputs"]["RGB"]; candidate=Path(asset["path"]); assert sha(candidate)==asset["sha256"]; print(json.dumps(score_candidate_file(root,candidate)))' "$ROOT" || exit $?
fi
PINNED_COCO="$ROOT/runs/ops/heterogeneous-kd-20261210/native-final/data_setup/source/DEIMv2-f005f50ce565e63f6c298feccb51901a98c3d035/engine/data/dataset/coco_dataset.py"
stage native-gt "$PY" -B -m research.heterogeneous_kd.test_native_gt --root "$ROOT" --native-source "$PINNED_COCO" --annotations "$ROOT/runs/data/mmd-r11-coco/train.json" --out "$OUT/native_gt.json" || exit $?
stage coverage /usr/bin/timeout 180 "$PY" -B -m research.heterogeneous_kd.audit_cache --root "$ROOT" --caches "$CACHE/C4" "$CACHE/ECDet" --out "$OUT/coverage.json" || exit $?
printf 'complete\n' > "$OUT/stage.txt"
