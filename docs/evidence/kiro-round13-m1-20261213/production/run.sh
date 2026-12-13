#!/bin/bash
set -eu
umask 077
p=$(cd "$(dirname "$0")" && pwd)
cd "$p";sha256sum -c src.sha256
cd ~/projects/mmd
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
test ! -e "$p/delivery"
date -Is > "$p/start"
trap 'echo $? > "$p/exit"; date -Is > "$p/end"' EXIT
/usr/bin/time -v -o "$p/resources.txt" ionice -c 3 nice -n 19 runs/ops/r45-production-20261207/prodenv/bin/python -uB "$p/dual.py" >"$p/run.log" 2>"$p/run.err"
