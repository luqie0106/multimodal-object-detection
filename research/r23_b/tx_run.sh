#!/usr/bin/env bash
set -eu
umask 077
cd "$HOME/projects/mmd"
d="$PWD/runs/research/r23-b-20261215"; py="$PWD/runs/ops/r45-production-20261207/prodenv/bin/python"
cd "$HOME/projects/mmd"
stage=$1; cap=$2; sha=$3; attempt=$4
case "$stage" in A|B|C);;*)exit 79;;esac
exec 9>"$d/runner.lock"; flock -n 9
cg="/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)"
rec="$d/$stage-$attempt"
start=$(date +%s)
finish(){
  code=$?
  set +e
  { date -Is; echo "elapsed $(($(date +%s)-start))";echo "exit $code"; cat "$cg/cpu.stat"
    for key in memory.peak memory.swap.peak memory.events; do echo "$key";cat "$cg/$key"; done
  } >"$rec.exit"
  exit "$code"
}
trap finish EXIT
exec >>"$rec.log" 2>&1
[[ ! -e "$d/$stage.json" ]]
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export R23_SOURCE="$sha"
{ date -Is; echo "stage $stage source $sha cap $cap"
  cat "$cg/memory.max" "$cg/memory.swap.max"; grep Cpus_allowed_list /proc/self/status
  sha256sum "$d/execute.py"
} >"$rec.start"
[[ "$(cat "$cg/memory.max")" = 3221225472 && "$(cat "$cg/memory.swap.max")" = 0 ]]
# Two seconds of kill margin and three seconds for service bookkeeping.
( ulimit -t "$((cap-5))"; exec /usr/bin/time -v -o "$rec.time" timeout -k 2 "$((cap-5))" "$py" -Bu "$d/execute.py" "$stage" )
