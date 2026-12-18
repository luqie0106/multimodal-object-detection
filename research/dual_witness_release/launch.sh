#!/bin/bash
set -euo pipefail
d="$(realpath "$(dirname "$0")")"; cd "$d"
(set -C; : > started)
sha256sum -c source
cd /home/luqie/projects/mmd
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
# The established native prodenv, no installs and no GPU access.
export NUMBA_CACHE_DIR="$d/jit"
exec taskset -c 6 "$PWD/runs/ops/r45-production-20261207/prodenv/bin/python" -IBu "$d/formal.py"
