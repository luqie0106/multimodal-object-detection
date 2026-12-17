#!/bin/bash
set -eu
DIR="$(realpath "$(dirname "$0")")"
cd "$DIR"; sha256sum -c source; cd ../../../..
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_CACHE_DIR="$DIR/jit" PYTHONDONTWRITEBYTECODE=1
exec "$PWD/runs/ops/r45-production-20261207/prodenv/bin/python" -IBu "$DIR/stage.py" > "$DIR/run.log" 2>&1
