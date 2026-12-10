#!/usr/bin/env bash
# CPU-only continuation. Run as a systemd user service from a sealed source package.
set -uo pipefail
ROOT=/home/luqie/projects/mmd
BASE="$ROOT/runs/ops/heterogeneous-kd-20261210"
CODE=$(cd "$(dirname "$0")/../.." && pwd)
PY="$ROOT/.r45-envs/ltdetr/bin/python"
OUT=${1:?unique CPU output directory}
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$CODE" || exit 2
finish() { rc=$?; printf '%s\n' "$rc" > "$OUT/exit_code.txt"; exit "$rc"; }
trap finish EXIT
stage() {
  name=$1; shift
  if [[ " ${SKIP_STAGES:-} " == *" $name "* ]]; then
    printf 'SKIPPED by SKIP_STAGES (previously passed, unaffected by later changes)\n' > "$OUT/$name.SKIPPED.txt"
    return 0
  fi
  printf '%s\n' "$name" > "$OUT/stage.txt"
  "$@" > "$OUT/$name.stdout.log" 2> "$OUT/$name.stderr.log"
  rc=$?; printf '%s\n' "$rc" > "$OUT/$name.exit_code.txt"
  return "$rc"
}
sha256sum -c SHA256SUMS > "$OUT/source_verification.log" 2>&1 || exit 3
stage response-boundary "$PY" -B -m research.heterogeneous_kd.test_response_boundary || exit $?
if [[ -f research/heterogeneous_kd/test_cache.py ]]; then
  stage cache-contract "$PY" -B -m research.heterogeneous_kd.test_cache || exit $?
else
  printf 'NOT RUN: cache contract test not present\n' > "$OUT/cache-contract.NOT_RUN.txt"
fi
stage ema-bn "$PY" -B -m research.heterogeneous_kd.test_ema_bn || exit $?
if [[ " ${SKIP_STAGES:-} " == *" native-fresh "* ]]; then
  printf 'SKIPPED native-fresh/native-resume (passed in an earlier output dir; source unaffected)\n' > "$OUT/native.SKIPPED.txt"
else
  stage native-fresh "$PY" -B -m research.heterogeneous_kd.train --root "$ROOT" --run "$OUT/native" --mode admission --arm ordinary --device cpu --epochs 2 --max-batches-per-epoch 1 --stop-after-epoch 1 --max-wall-seconds 180 --skip-export
  rc=$?
  if [[ "$rc" != 75 ]]; then [[ "$rc" != 0 ]] && exit "$rc"; exit 4; fi
  stage native-resume "$PY" -B -m research.heterogeneous_kd.train --root "$ROOT" --run "$OUT/native" --mode admission --arm ordinary --device cpu --epochs 2 --max-batches-per-epoch 1 --max-wall-seconds 180 --skip-export --resume || exit $?
fi
# Generator probes remain CPU, one image each; incomplete caches cannot train.
for teacher in C4 ECDet; do
 stage "generator-$teacher" /usr/bin/timeout 150 "$PY" -B -m research.heterogeneous_kd.build_cache --root "$ROOT" --teacher "$teacher" --device cpu --max-images 1 --shard-size 1 --max-wall-seconds 120 --out "$OUT/generator-$teacher" || exit $?
done
printf 'CPU checks completed; GPU cache and KD training NOT STARTED\n' > "$OUT/complete.txt"
printf 'complete\n' > "$OUT/stage.txt"
