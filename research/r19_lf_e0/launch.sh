#!/bin/bash
# One authorized F_A A/B export, then CPU LF-E0 only. No retry, training, or production.
set -euo pipefail
cd /home/luqie/projects/mmd
umask 077
d=$(dirname "$(realpath "$0")")
unit=mmd-r19-lf-e0-20261215a
case "${1:-}" in
  owner-approved)
    test ! -e "$d/started"
    (cd "$d"; sha256sum -c source.sha256)
    exec systemd-run --user --unit="$unit" --remain-after-exit -p Nice=10 -p KillMode=control-group \
      -p MemoryHigh=5G -p MemoryMax=6G -p MemorySwapMax=0 -p RuntimeMaxSec=2110 \
      /bin/bash "$d/launch.sh" pipeline
    ;;
  pipeline)
    test ! -e "$d/started"
    date -Is > "$d/started"
    trap 'code=$?; echo "$code" > "$d/pipeline.exit"; date -Is > "$d/ended"' EXIT
    export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
    /usr/bin/time -v -o "$d/export.time" timeout -s KILL 300s .r45-envs/ltdetr/bin/python -Bu "$d/export_ab.py" approved-fa-ab-export >"$d/export.log" 2>&1
    date -Is > "$d/cpu.started"
    export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    /usr/bin/time -v -o "$d/cpu.time" timeout -s KILL 1800s ionice -c3 nice -n 9 runs/ops/r45-production-20261207/prodenv/bin/python -Bu "$d/lf_e0.py" approved-lf-e0 >"$d/cpu.log" 2>&1
    ;;
  *) echo 'No authorization; nothing started.' >&2; exit 2 ;;
esac
