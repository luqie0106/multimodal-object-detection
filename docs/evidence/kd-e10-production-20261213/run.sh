#!/bin/bash
set -euo pipefail
umask 077
cd /home/luqie/projects/mmd
d="$PWD/runs/production/kd-e10-production-20261213"
trap 'rc=$?; echo "$rc" > "$d/exit"; date -Is > "$d/ended"' EXIT
exec >"$d/stdout.log" 2>"$d/stderr.log"
date -Is >"$d/started"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
stage(){ name=$1; shift; echo "$name" >"$d/stage"; /usr/bin/time -v -o "$d/$name.time" "$@"; }
cpu="$PWD/runs/ops/r45-production-20261207/prodenv/bin/python"
sam="$PWD/.sam-envs/g1-411f0f1/venv/bin/python"
stage detector bash "$d/source/export.sh" kd
stage fusion env CUDA_VISIBLE_DEVICES="" "$cpu" -uB "$d/source/produce.py"
stage sam_preflight env CUDA_VISIBLE_DEVICES="" "$sam" -uB "$d/source/sam_agree.py" preflight
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
stage sam_extract env CUDA_VISIBLE_DEVICES=0 timeout --kill-after=10 900 "$sam" -uB "$d/source/sam_agree.py" extract
stage emit env CUDA_VISIBLE_DEVICES="" "$sam" -uB "$d/source/sam_agree.py" emit
echo complete >"$d/stage"
