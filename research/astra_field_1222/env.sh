#!/bin/bash
set -euo pipefail
umask 077
cd "$HOME/projects/mmd"
D="$(dirname "$(dirname "$(realpath "$0")")")"
test "$(findmnt -T "$D" -no SOURCE)" = '/dev/nvme0n1p3[/MMD-Astra-Q-20261221]'
test "$(df -B1 --output=avail "$D" | tail -1)" -gt 10737418240
export TMPDIR="$D/tmp" NUMBA_CACHE_DIR="$D/tmp" XDG_CACHE_HOME="$D/tmp" TORCH_HOME="$D/tmp" CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$D/../codex-new-boxes-1222/src:$PWD"
echo "$(date -Iseconds) $*"
exec "$HOME/miniconda3/envs/fusion/bin/python" -Bu "$D/src/$1.py" "${@:2}"
