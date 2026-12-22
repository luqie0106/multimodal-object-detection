#!/bin/bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$HOME/projects/mmd";D="$HOME/.local/share/mmd-q-ssd-20261221/dot-paco-final-1222";PY="$HOME/miniconda3/envs/fusion/bin/python"
test -s "$D/A-4-seal.json"
"$PY" -u "$D/native.py" A 96
"$PY" -u "$D/native.py" B 96
"$PY" -u "$D/assemble.py"
"$PY" -u "$D/score.py"
