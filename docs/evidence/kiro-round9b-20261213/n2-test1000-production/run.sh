#!/bin/bash
set -euo pipefail
umask 077
cd /home/luqie/projects/mmd
d="$PWD/runs/production/n2-test1000-20261213"
trap 'printf "%s\n" "$?" > "$d/exit"; date -Is > "$d/ended"' EXIT
date -Is >"$d/started"
exec >"$d/stdout.log" 2>"$d/stderr.log"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
gpu=.sam-envs/g1-411f0f1/venv/bin/python
cpu=runs/ops/r45-production-20261207/prodenv/bin/python
CUDA_VISIBLE_DEVICES="" "$cpu" -B "$d/source/production.py" preflight
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
date -Is > "$d/gpu-started"
/usr/bin/time -f '%e' -o "$d/gpu-wall-seconds" env CUDA_VISIBLE_DEVICES=0 timeout --kill-after=5s 5390s "$gpu" -B "$d/source/production.py" extract
date -Is > "$d/gpu-ended"
CUDA_VISIBLE_DEVICES="" "$cpu" -B "$d/source/production.py" emit
