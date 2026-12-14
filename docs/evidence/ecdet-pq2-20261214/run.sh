#!/bin/bash
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
cd /home/luqie/projects/mmd
case "${1:-}" in
  capture)
    export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD"
    exec 9>>runs/ops/mmd-next-stage-20261209.gpu.lock
    flock -n 9
    py="$PWD/.r45-envs/ltdetr/bin/python"
    ;;
  fit)
    source runs/research/kiro-round14-s3-20261213a/env.sh
    export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$p/research/kiro/sam_next:$PYTHONPATH"
    py="$CPU_PY"
    ;;
  *) exit 2 ;;
esac
/usr/bin/time -v -o "$here/$1.time" "$py" -Bu "$here/$1.py" >"$here/$1.log" 2>"$here/$1.err"
