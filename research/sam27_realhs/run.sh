#!/bin/bash
set -eu -o pipefail
umask 077
cd "$HOME/projects/mmd"
work="$PWD/runs/production/sam27-realhs-20261218a"
g="$PWD/runs/ops/cpu-sidecar-guard-20261217a"
unit=mmd-sam27-realhs-20261218a.service
export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= NVIDIA_VISIBLE_DEVICES=none
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec 8>"$g/replay-heavy.lock"
flock -n 8 || { echo GUARD_HEAVY_LOCK_OCCUPIED; exit 75; }
/usr/bin/python3 -Bu "$g/control.py" reserve "$unit" 7 7 2048 0 || { echo GUARD_RESOURCE_UNAVAILABLE; exit 75; }
sha256sum -c "$work/source.sha256"
[ "$(cat /sys/devices/system/cpu/cpu7/topology/thread_siblings_list)" = 7,15 ]
ulimit -t 105
geom="$PWD/.sam-envs/g1-411f0f1/venv/bin/python"
bck="$PWD/runs/ops/r45-production-20261207/prodenv/bin/python"
for stage in REF_EMIT REF_HS TREAT_EMIT TREAT_HS; do
 case "$stage" in *EMIT) py="$geom";; *) py="$bck";; esac
 /usr/bin/time -v -o "$work/$stage.time" "$py" -Bu "$work/replay.py" "$work" "$stage"
done
