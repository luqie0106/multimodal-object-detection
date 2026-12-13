#!/usr/bin/env bash
set -euo pipefail
umask 077
p=$(cd "$(dirname "$0")" && pwd)
cd "$p"; sha256sum -c deployed-sha256.txt
cd ~/projects/mmd
d=$PWD/runs/research/kiro-sam-n
source "$d/src-n2/n2-env.sh"
source "$d/src-n1/env.sh"
export PYTHONPATH="$SAMG1:$PWD" CUDA_VISIBLE_DEVICES="" BLIS_NUM_THREADS=1 OMP_THREAD_LIMIT=1 VECLIB_MAXIMUM_THREADS=1
export GIT_CEILING_DIRECTORIES="$p"
test ! -e runs/research/kiro-witness/sw1-h600
test ! -e runs/research/kiro-witness/logs/sw1.exit_code.txt
date -Is > "$p/start"
trap 'echo $? > "$p/exit"; date -Is > "$p/end"' EXIT
ionice -c 3 nice -n 19 "$CPU_PY" -B "$p/preflight.py" >"$p/pre.log" 2>"$p/pre.err"
/usr/bin/time -v -o "$p/resources.txt" ionice -c 3 bash "$p/research/kiro/witness/launch.sh" sw1
