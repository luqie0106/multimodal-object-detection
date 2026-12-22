#!/bin/bash
set -euo pipefail
d="$HOME/.local/share/mmd-q-ssd-20261221/dot-bfj-native-1222"
cd "$HOME/projects/mmd"
p="$HOME/miniconda3/envs/fusion/bin/python"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec 9>"$d/individual.lock";flock -n 9 || exit 75
trap 'r=$?; printf "%s rc=%s\n" "$(date -Is)" "$r" >>"$d/run-status.log"' EXIT
for a in P T; do
 (cd "$d/donor";sha256sum -c "$a.sha256")
 test -e "$d/before-$a.json" || "$p" "$d/src/blind.py" "$a"
 test -e "$d/readback-$a.json" || "$p" "$d/src/blind.py" "$a" verify
done
test -e "$d/audit.json" || "$p" "$d/src/score.py"
