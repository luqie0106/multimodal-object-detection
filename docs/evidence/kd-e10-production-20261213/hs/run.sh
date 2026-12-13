#!/usr/bin/env bash
set -euo pipefail
cd ~/projects/mmd
umask 077
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
b=$(cd "$(dirname "$0")" && pwd)
test ! -e "$b/exit" && test ! -e "$b/delivery" || exit 73
date -Is > "$b/start"
trap 'echo $? > "$b/exit"; date -Is > "$b/end"' EXIT
exec >"$b/out.log" 2>"$b/err.log"
/usr/bin/time -v -o "$b/production.time" ionice -c 3 nice -n 19 runs/ops/r45-production-20261207/prodenv/bin/python -uB "$b/production.py"
