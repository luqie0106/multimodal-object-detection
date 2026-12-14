#!/bin/bash
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
cd "${ROOT:-/home/luqie/projects/mmd}"
source runs/research/kiro-round14-s3-20261213a/env.sh
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$p/research/kiro/sam3:$PYTHONPATH"
stage=${1:?oracle or fit}
mkdir "$here/$stage"
pids=()
for pool in P2E2 P13E2; do
    out="$here/$stage/$pool"
    /usr/bin/time -v -o "$out.time" nice -n 19 ionice -c 3 "$CPU_PY" -Bu "$here/study.py" "$stage" "$pool" >"$out.log" 2>"$out.err" &
    pids+=($!)
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
echo "$rc" > "$here/$stage/exit"
exit "$rc"
