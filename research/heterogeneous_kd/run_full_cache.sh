#!/usr/bin/env bash
# Serial full Train1400 teacher cache chain: C4 (GPU) -> ECDet (GPU) -> CPU coverage audit.
# Run as a systemd user service from a sealed source package. Never starts KD training.
# build_cache.py holds the shared GPU lock itself for the lifetime of each GPU workload.
set -uo pipefail
ROOT=/home/luqie/projects/mmd
CODE=$(cd "$(dirname "$0")/../.." && pwd)
PY="$ROOT/.r45-envs/ltdetr/bin/python"
OUT=${1:?unique output directory}
mkdir -p "$OUT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$CODE" || exit 2
finish() { rc=$?; printf '%s\n' "$rc" > "$OUT/exit_code.txt"; exit "$rc"; }
trap finish EXIT
stage() {
  name=$1; shift
  printf '%s\n' "$name" > "$OUT/stage.txt"
  date -u +%FT%TZ > "$OUT/$name.start.txt"
  "$@" > "$OUT/$name.stdout.log" 2> "$OUT/$name.stderr.log"
  rc=$?; printf '%s\n' "$rc" > "$OUT/$name.exit_code.txt"; date -u +%FT%TZ > "$OUT/$name.end.txt"
  return "$rc"
}
sha256sum -c SHA256SUMS > "$OUT/source_verification.log" 2>&1 || exit 3
cp SOURCE_COMMIT "$OUT/SOURCE_COMMIT"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv > "$OUT/gpu_before.csv"
for teacher in C4 ECDet; do
  stage "cache-$teacher" "$PY" -B -m research.heterogeneous_kd.build_cache --root "$ROOT" --teacher "$teacher" \
    --device cuda --shard-size 16 --max-wall-seconds 600 --out "$OUT/$teacher" || exit $?
done
stage audit env CUDA_VISIBLE_DEVICES= "$PY" -B -m research.heterogeneous_kd.audit_cache --root "$ROOT" \
  --caches "$OUT/C4" "$OUT/ECDet" --out "$OUT/coverage_audit.json"
rc=$?
if [[ "$rc" == 4 ]]; then
  printf 'caches complete; coverage gate FAILED (exit 4); KD training NOT STARTED\n' > "$OUT/complete.txt"
  exit 4
fi
[[ "$rc" == 0 ]] || exit "$rc"
printf 'caches complete and coverage audit passed; KD training NOT STARTED\n' > "$OUT/complete.txt"
printf 'complete\n' > "$OUT/stage.txt"
