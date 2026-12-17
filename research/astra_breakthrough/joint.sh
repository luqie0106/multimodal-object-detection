#!/bin/sh
set -eu
cd ~/projects/mmd
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec nice -n 19 ionice -c3 taskset -c 12 timeout 180 runs/ops/r45-production-20261207/prodenv/bin/python -IB -
