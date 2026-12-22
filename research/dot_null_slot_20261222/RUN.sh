#!/bin/bash
set -eu
cd /home/luqie/projects/mmd
u="$HOME/.local/share/mmd-q-ssd-20261221/dot-null-slot-20261222"
mkdir -p "$u/private" "$u/numba"
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMBA_CACHE_DIR="$u/numba"
exec nice -n 19 ionice -c 3 taskset -c 6 "$HOME/miniconda3/envs/fusion/bin/python" -u "$u/replay.py"
