#!/usr/bin/env bash
set -euo pipefail
cd ~/projects/mmd
umask 077
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
b=$(cd "$(dirname "$0")" && pwd)
date -Is > "$b/start"
trap 'echo $? > "$b/exit"; date -Is > "$b/end"' EXIT
exec >"$b/out.log" 2>"$b/err.log"
if ! test -s "$b/member.json"; then
  /usr/bin/time -v -o "$b/member.time" ionice -c 3 nice -n 19 runs/ops/r45-production-20261207/prodenv/bin/python -uB "$b/member.py"
fi
/usr/bin/time -v -o "$b/production.time" ionice -c 3 nice -n 19 runs/ops/r45-production-20261207/prodenv/bin/python -uB "$b/production.py"
