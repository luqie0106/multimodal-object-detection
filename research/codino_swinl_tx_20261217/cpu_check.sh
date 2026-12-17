#!/usr/bin/env bash
set -euo pipefail
cd ~/projects/mmd/runs/research/astra-codino-prep-20261217a/v1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY=~/projects/mmd/.r45-envs/ltdetr/bin/python
F="wall=%e user=%U sys=%S peak_rss_kib=%M exit=%x"
/usr/bin/time -f "$F" -o graph-cpu.time "$PY" -Bu fit.py cpu >graph-cpu.log 2>&1
