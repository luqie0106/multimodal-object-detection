#!/bin/bash
set -eu
umask 077
cd /home/luqie/projects/mmd
d="$PWD/runs/production/historical-sam-agree-20261213"
trap 'rc=$?; printf "%s\n" "$rc" > "$d/exit"; date -Is > "$d/ended"' EXIT
date -Is > "$d/started"
exec >"$d/stdout.log" 2>"$d/stderr.log"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
py=.sam-envs/g1-411f0f1/venv/bin/python
CUDA_VISIBLE_DEVICES="" timeout -k 10 240 "$py" -B "$d/source/produce.py" preflight
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
CUDA_VISIBLE_DEVICES=0 timeout -k 15 1800 "$py" -B "$d/source/produce.py" extract
CUDA_VISIBLE_DEVICES="" timeout -k 10 300 "$py" -B "$d/source/produce.py" emit
