#!/usr/bin/env bash
set -euo pipefail
umask 077
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
cd /home/luqie/projects/mmd
export PYTHONPATH="$PWD"
d="$PWD/runs/research/wbf-stage2-p0-20261218a"
lock="$PWD/runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock"
exec /usr/bin/flock -n "$lock" /usr/bin/taskset -c 6 \
  "$PWD/runs/ops/r45-production-20261207/prodenv/bin/python" -Bu "$d/p0.py"
