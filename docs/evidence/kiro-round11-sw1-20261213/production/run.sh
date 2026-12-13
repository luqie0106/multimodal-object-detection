#!/usr/bin/env bash
set -eu
umask 077
p=$(cd "$(dirname "$0")" && pwd)
cd ~/projects/mmd
k=$PWD/runs/research/kiro-round11-sw1-20261213a
(cd "$k"; sha256sum -c "$p/source.sha256")
g1=$PWD/runs/research/sam-geometry-20261212/src/research/sam_geometry_20261212
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$k/research/kiro/witness:$g1:$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 OMP_THREAD_LIMIT=1
date -Is > "$p/start"
trap 'echo $? > "$p/exit"; date -Is > "$p/end"' EXIT
/usr/bin/time -v -o "$p/resources.txt" ionice -c 3 nice -n 19 "$PWD/runs/ops/r45-production-20261207/prodenv/bin/python" -B "$p/produce.py" > "$p/status.txt" 2> "$p/err.txt"
