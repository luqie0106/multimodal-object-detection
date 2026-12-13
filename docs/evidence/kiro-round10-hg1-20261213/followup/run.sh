#!/usr/bin/env bash
set -eu
umask 077
cd ~/projects/mmd
d=$PWD/runs/research/kiro-sam-n
source "$d/src-n2/n2-env.sh"
source "$d/src-n1/env.sh"
export PYTHONPATH="$SAMG1:$PWD" CUDA_VISIBLE_DEVICES="" BLIS_NUM_THREADS=1 OMP_THREAD_LIMIT=1 VECLIB_MAXIMUM_THREADS=1
h=$(cd "$(dirname "$0")" && pwd)
test ! -e "$h/$1.time"
/usr/bin/time -v -o "$h/$1.time" ionice -c 3 nice -n 19 "$CPU_PY" -uB "$h/$1.py" > "$h/$1.log" 2> "$h/$1.err"
