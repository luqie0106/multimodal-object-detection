#!/bin/bash
set -eu
umask 077
D="$(realpath "$(dirname "$0")")"
cd "$D"
exec >>"$D/run.log" 2>&1
date -Is
sha256sum -c source
cd ../../..
S=runs/research/mature-replay-20261217a/rank-hx
(cd "$S" && sha256sum -c source)
for p in P2E2 P13E2; do
  for v in HX W-only; do
    grep -F "  ./rank-hx/$p-$v.npz" "$D/previous.sha256" | (cd "$S/.." && sha256sum -c -)
  done
done
# Reuse verified core with only target core number changed.
sed 's/os.sched_getaffinity(0)=={6}/os.sched_getaffinity(0)=={4}/' "$S/core.py" > "$D/core.py"
cp "$S/hx250.py" "$D/hx250.py"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_CACHE_DIR="$D/jit" PYTHONDONTWRITEBYTECODE=1
exec "$PWD/runs/ops/r45-production-20261207/prodenv/bin/python" -IBu "$D/hierarchy.py"
