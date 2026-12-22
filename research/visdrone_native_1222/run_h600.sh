#!/bin/bash
set -euo pipefail
d=$HOME/.local/share/mmd-q-ssd-20261221/dot-visdrone-native-1222
cd "$HOME/projects/mmd"
p=$HOME/miniconda3/envs/fusion/bin/python
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$d/official"
exec 9>"$d/official/task.lock"; flock -n 9 || exit 24
taskset -c 5 nice -n19 ionice -c3 "$p" -Bu "$d/h600_native.py" 0 300 > "$d/official/part-a.log" 2>&1 & a=$!
taskset -c 11 nice -n19 ionice -c3 "$p" -Bu "$d/h600_native.py" 300 600 > "$d/official/part-b.log" 2>&1 & b=$!
wait "$a"; wait "$b"
taskset -c 5 nice -n19 ionice -c3 "$p" -Bu "$d/h600_native.py" verify
taskset -c 5 nice -n19 ionice -c3 "$p" -Bu "$d/h600_score.py"
taskset -c 5 nice -n19 ionice -c3 "$p" -Bu "$d/h600_verify.py" > "$d/official/scores-readback.json"
