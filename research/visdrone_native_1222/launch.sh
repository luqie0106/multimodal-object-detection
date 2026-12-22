#!/bin/sh
set -eu
D="$HOME/.local/share/mmd-q-ssd-20261221/dot-visdrone-native-1222"
PY="$HOME/miniconda3/envs/fusion/bin/python"
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$HOME/projects/mmd"
# validation only; no system installation and no CPU reservation
taskset -c "${CPU_ID:-5}" nice -n 19 ionice -c3 "$PY" -Bu "$D/native.py" --first
taskset -c "${CPU_ID:-5}" nice -n 19 ionice -c3 "$PY" -Bu "$D/independent.py" --first > "$D/independent-first.json"
taskset -c "${CPU_ID:-5}" nice -n 19 ionice -c3 "$PY" -Bu "$D/native.py"
taskset -c "${CPU_ID:-5}" nice -n 19 ionice -c3 "$PY" -Bu "$D/score.py"
taskset -c "${CPU_ID:-5}" nice -n 19 ionice -c3 "$PY" -Bu "$D/independent.py" > "$D/independent-result.json"
