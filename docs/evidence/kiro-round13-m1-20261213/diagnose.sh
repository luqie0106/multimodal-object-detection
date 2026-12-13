#!/usr/bin/env bash
set -eu
umask 077
p=$(cd "$(dirname "$0")" && pwd)
cd ~/projects/mmd
test "$(cat "$p/exit")" = 0
source "$PWD/runs/research/kiro-sam-n/src-n2/n2-env.sh"
export CUDA_VISIBLE_DEVICES="" OMP_THREAD_LIMIT=1 PYTHONPATH="$SAMG1:$PWD"
date -Is > "$p/diag.start"
trap 'echo $? > "$p/diag.exit"; date -Is > "$p/diag.end"' EXIT
/usr/bin/time -v -o "$p/diag.time" ionice -c 3 nice -n 19 "$CPU_PY" -B "$p/diagnose.py" >"$p/diag.log" 2>"$p/diag.err"
