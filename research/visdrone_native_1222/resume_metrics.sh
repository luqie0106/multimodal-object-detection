#!/bin/bash
set -eu
d=$HOME/.local/share/mmd-q-ssd-20261221/dot-visdrone-native-1222
cd "$HOME/projects/mmd"; p=$HOME/miniconda3/envs/fusion/bin/python
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec 9>"$d/official/task.lock";flock -n 9 || exit 24
for step in h600_metrics_only h600_verify h600_absolute; do
 log="$d/$step-pass4.log"; [[ "$step" == h600_verify ]] && log="$d/official/scores-readback.json"; [[ "$step" == h600_absolute ]] && log="$d/official/h600-absolute.json"
 taskset -c 5 nice -n19 ionice -c3 "$p" -Bu "$d/$step.py" >"$log"
done
