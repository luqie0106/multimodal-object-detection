#!/bin/bash
set -euo pipefail
umask 077
d="$(realpath "$(dirname "$0")")"
cd "$d"; sha256sum -c source
cd "$HOME/projects/mmd"
g=runs/ops/cpu-sidecar-guard-20261217a
u=mmd-joint-family-h600-20261218a.service
export JOINT_RUN="$d" CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=none
export PYTHONDONTWRITEBYTECODE=1 NUMBA_CACHE_DIR="$d/jit"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
test "$(cat /sys/devices/system/cpu/cpu6/topology/thread_siblings_list)" = 6,14
# Owner-approved existing global heavy-replay interlock. No reservation/poll while
# another CPU job holds it; inherited by the actual worker.
exec 8>"$g/replay-heavy.lock"
flock -n 8 || { echo 'REPLAY_LOCK_UNAVAILABLE_NO_SCORE'; exit 75; }
/usr/bin/python3 -Bu "$g/control.py" reserve "$u" 6 6 4096 0 || { echo 'GUARD_UNAVAILABLE_NO_SCORE'; exit 75; }
(set -C; : > "$d/started")
exec taskset -c 6 "$PWD/runs/ops/r45-production-20261207/prodenv/bin/python" -IBu "$d/research/joint_family/formal.py"
