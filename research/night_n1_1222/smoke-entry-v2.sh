#!/bin/bash
set -euo pipefail
D="$HOME/.local/share/mmd-q-ssd-20261221/cli-night-1222/n1-freeanchor"
P="$HOME/miniconda3/envs/fusion/bin/python"
E="$D/code/engine-cuda-v2.py"
cd "$HOME/projects/mmd"
findmnt -T "$D" -no SOURCE | grep -Fq '/dev/nvme0n1p3'
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$D/tmp" XDG_CACHE_HOME="$D/tmp" CUDA_CACHE_PATH="$D/tmp/cuda"
read -r dig _ < <(sha256sum "$E")
test "$dig" = '9d02d717e9ae52211146b24bf0be245cea6d1e9f6bbb12c0d08b08ef4fbb37e7'
test -n "${MMD_QUEUE_RUN_TOKEN:?}" && test -n "${INVOCATION_ID:?}" && test -n "${MMD_GPU_LOCK_FD:?}"
mode="$1"; arm="$2"; phase="$3"
case "$mode:$phase" in
 smoke:pilot1|smoke:pilot2|formal:fit|formal:export) ;;
 smoke:complete) exec "$P" -Bu "$D/code/smoke-spec-v2.py" smoke-terminal ;;
 *) exit 64 ;;
esac
[[ "$arm" == [TCHS] ]]
if [[ "$mode" == smoke ]]; then
 test -s "$D/cpu/$arm/admission.json"
else
 test -s "$D/smoke/$arm/admission.json"
 test -s "$D/smoke-terminal.json"
fi
if [[ "$mode:$phase" == formal:export && -s "$D/formal/$arm/gpu-terminal.json" ]]; then
 exec "$P" -Bu "$D/code/smoke-spec-v2.py" verify-export "$arm"
fi
exec "$P" -Bu "$E" "$phase" --arm "$arm" --mode "$mode"
