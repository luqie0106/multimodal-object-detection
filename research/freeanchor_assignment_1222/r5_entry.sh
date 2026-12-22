#!/bin/bash
set -euo pipefail
D="$HOME/.local/share/mmd-q-ssd-20261221/truncation-1222/freeanchor"; J="$D/formal-e3"; P="$HOME/miniconda3/envs/fusion/bin/python"; cd "$HOME/projects/mmd"
findmnt -T "$D" -n -o SOURCE | grep -q /dev/nvme0n1p3
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
if [[ "$1" = train ]]; then
 if [[ -s "$J/train/train-complete.json" ]];then test -s "$J/train/step-2100.json";exit 0;fi
 op=()
 for n in 2100 1750 1400 1050 0700 0350 0032; do if [[ -s "$J/train/step-$n.json" ]];then op=(--load "$J/train/step-$n.pt");break;fi;done
 exec "$P" -Bu "$D/code/train.py" train --device cuda --out "$J/train" "${op[@]}"
elif [[ "$1" = export ]]; then
 test -s "$J/train/train-complete.json"; test -s "$J/train/step-2100.json"
 if [[ -s "$J/out/export-complete.json" ]];then exit 0;fi
 exec "$P" -Bu "$D/code/train.py" export --device cuda --load "$J/train/step-2100.pt" --out "$J/out"
else exit 64; fi
