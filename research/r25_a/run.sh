#!/bin/bash
# From TX project root via user service, one physical CPU, no swap.
set -eu
umask 077
cd "$HOME/projects/mmd"
d=$(dirname "$(realpath "$0")")
exec 9>"$d/task.lock"; flock -n 9
s=$1; export SRC="$2"
[[ "$s" == A0 || "$s" == B0 ]]
[[ ! -s "$d/$s.json" ]]
cg="/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)"
shopt -s nullglob
left=786
for file in "$d"/*.start; do
  test -s "$file.exit"
  charge=$(awk '/^usage_usec /{cpu=$2/1e6}/^elapsed_ns /{t=$2/1e9} END{print int(cpu>t?cpu:t)+2}' "$file.exit")
  left=$((left-charge))
done
if [[ "$s" == A0 && "$left" -gt 360 ]];then left=360; fi
((left>0))
rec="$d/$s-$(date +%s).start"
start=$(date +%s%N)
finish(){
  code=$?
  set +e
  { date -Is; echo "elapsed_ns $(($(date +%s%N)-start))";echo "exit $code";cat "$cg/cpu.stat"
    for key in memory.peak memory.swap.peak memory.events; do echo "$key";cat "$cg/$key";done
  } >"$rec.exit"
  exit "$code"
}
trap finish EXIT
exec >>"$rec.log" 2>&1
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
py="$PWD/runs/ops/r45-production-20261207/prodenv/bin/python"
{ date -Is;echo "source $SRC";echo "seconds $left"; sha256sum "$d/$s.py" "$d/run.sh";cat "$cg/memory.max" "$cg/memory.swap.max";grep Cpus_allowed_list /proc/self/status; } >"$rec"
(ulimit -t "$left";exec /usr/bin/time -v -o "$rec.time" timeout --signal=KILL "$left" "$py" -Bu "$d/$s.py")
