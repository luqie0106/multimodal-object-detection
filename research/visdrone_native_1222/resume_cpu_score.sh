#!/bin/bash
set -euo pipefail
cd "$HOME/projects/mmd"
d="$HOME/.local/share/mmd-q-ssd-20261221/dot-visdrone-native-1222"
p="$HOME/miniconda3/envs/fusion/bin/python"
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec 9>"$d/official/task.lock";flock -n 9 || exit 24
test -s "$d/official/h600-complete.json"
taskset -c 6 nice -n19 ionice -c3 "$p" -Bu "$d/h600_score.py"
taskset -c 5 nice -n19 ionice -c3 "$p" -Bu "$d/h600_verify.py" >"$d/official/scores-readback.json"
