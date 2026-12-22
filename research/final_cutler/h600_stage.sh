#!/bin/bash
set -euo pipefail
cd "$HOME/projects/mmd"
D="$HOME/.local/share/mmd-q-ssd-20261221/dot-cutler-final-1222"
P="$HOME/miniconda3/envs/fusion/bin/python"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
# Wait for this exact R5 unit's immutable receipt; a parked CPU-only watcher consumes no CPU/GPU.
 "$P" -Bu "$D/h600_wait.py"
test -s "$D/h600/gpu-complete.json"
"$P" -Bu "$D/h600_decode.py"
"$P" -Bu "$D/h600_pool.py"
