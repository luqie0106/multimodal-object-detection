#!/bin/bash
set -euo pipefail
umask 077
cd "$HOME/projects/mmd"
work=runs/research/complement-1280-b2-h600-20261218a
out="$work/result"
g=runs/ops/cpu-sidecar-guard-20261217a
unit=mmd-complement-1280-b2-h600-20261218a.service
export CUDA_VISIBLE_DEVICES= NVIDIA_VISIBLE_DEVICES=none PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec 8>"$g/replay-heavy.lock"
flock -n 8 || { echo REPLAY_LOCK_UNAVAILABLE_NO_SCORE; exit 75; }
/usr/bin/python3 -Bu "$g/control.py" reserve "$unit" 7 6 4608 0 || { echo GUARD_UNAVAILABLE_NO_SCORE; exit 75; }
sha256sum -c "$work/source.sha256"
[ "$(cat /sys/devices/system/cpu/cpu6/topology/thread_siblings_list)" = 6,14 ]
mkdir -m700 "$out"
ulimit -t 1010
/usr/bin/time -v -o "$work/time.txt" "$PWD/runs/ops/r45-production-20261207/prodenv/bin/python" -Bu "$work/replay.py" "$out"
