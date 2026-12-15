#!/usr/bin/env bash
set -eu
umask 077
cd "$HOME/projects/mmd"
d=$(dirname "$(realpath "$0")")
s=$1; cap=$2; n=$3; export R24_SOURCE=$4
exec 9>"$d/task.lock"; flock -n 9
cg="/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)"
rec="$d/$s-$n"
[[ ! -e "$rec.exit" && ! -e "$d/$s.json" ]]
start=$(date +%s%N)
finish(){
  code=$?
  set +e
  { date -Is; echo "elapsed_ns $(($(date +%s%N)-start))";echo "exit $code"; cat "$cg/cpu.stat"
    for key in memory.peak memory.swap.peak memory.events; do echo "$key";cat "$cg/$key"; done
  } >"$rec.exit"
  exit "$code"
}
trap finish EXIT
exec >>"$rec.log" 2>&1
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
py="$PWD/runs/ops/r45-production-20261207/prodenv/bin/python"
script="$d/replay.py"
case "$s" in
 S0|QB) export CUDA_VISIBLE_DEVICES='';;
 capture) export GPU_BUDGET=$((cap-3));py="$PWD/.r45-envs/ltdetr/bin/python"; script="$d/capture.py";;
 *) exit 90;;
esac
date -Is; echo "$R24_SOURCE"; sha256sum "$script"; cat "$cg/memory.max" "$cg/memory.swap.max"; grep Cpus_allowed_list /proc/self/status
(ulimit -t "$((cap-4))";exec /usr/bin/time -v -o "$rec.time" timeout --signal=KILL "$((cap-3))s" "$py" -Bu "$script" "$s")
