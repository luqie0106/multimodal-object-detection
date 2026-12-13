#!/bin/bash
# Run from tx project root with this source directory in a new, unique attempt directory.
set -eu
umask 077
src=$(cd "$(dirname "$0")" && pwd)
out=$(dirname "$src")
[ ! -e "$out/started" ] || exit 73
trap 'rc=$?; echo "$rc" > "$out/exit_code"; date -Is > "$out/ended"' EXIT
date -Is > "$out/started"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMBA_NUM_THREADS=1 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
runs/ops/r45-production-20261207/prodenv/bin/python -uB "$src/produce.py" > "$out/stdout.log" 2> "$out/stderr.log"
