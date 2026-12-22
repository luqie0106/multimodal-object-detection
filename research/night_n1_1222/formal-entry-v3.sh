#!/bin/bash
set -euo pipefail
D="$HOME/.local/share/mmd-q-ssd-20261221/cli-night-1222/n1-freeanchor"
P="$HOME/miniconda3/envs/fusion/bin/python"
E="$D/code/formal-recovery-v3.py"
cd "$HOME/projects/mmd"
findmnt -T "$D" -no SOURCE | grep -Fq '/dev/nvme0n1p3'
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$D/tmp" XDG_CACHE_HOME="$D/tmp" CUDA_CACHE_PATH="$D/tmp/cuda"
read -r dig _ < <(sha256sum "$E")
test "$dig" = '19c8693c57a76b5c1bc0364465e13658d52d5943bf130cc25e467c08ce60446d'
test -n "${MMD_QUEUE_RUN_TOKEN:?}" && test -n "${INVOCATION_ID:?}" && test -n "${MMD_GPU_LOCK_FD:?}"
arm="$1"; phase="$2"
[[ "$arm" == [TCHS] ]]
case "$phase" in fit|fit-resume|export|export-resume) ;; *) exit 64;; esac
test -s "$D/smoke/$arm/admission.json"
test -s "$D/smoke-terminal-r2.json"
exec "$P" -Bu "$E" "$phase" --arm "$arm" --mode formal
