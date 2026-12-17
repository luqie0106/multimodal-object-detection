#!/bin/sh
set -eu
cd ~/projects/mmd
exec systemd-run --user --wait --pipe --collect --working-directory="$PWD" -p Nice=19 -p CPUAffinity=12 -p IOSchedulingClass=idle -p MemoryMax=3000M -p MemorySwapMax=0 -p RuntimeMaxSec=540 env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 runs/ops/r45-production-20261207/prodenv/bin/python -IBu -
