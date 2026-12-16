#!/bin/bash
# TX user systemd-run: serial single-core, memory.max 4G, swap.max 0, nice 19, IO idle.
set -eu
umask 077
d=$(dirname "$(realpath "$0")")
cd "$HOME/projects/mmd"
exec 9>"$d/task.lock"; flock -n 9
[[ ! -s "$d/DAI.json" ]]
cg="/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)"
shopt -s nullglob
cpu=2875
wall=3590
for old in "$d"/*.start; do
  test -s "$old.exit"
  cpu=$((cpu-$(awk '/^usage_usec /{print int($2/1e6)+2}' "$old.exit")))
  wall=$((wall-$(awk '/^elapsed_ns /{print int($2/1e9)+2}' "$old.exit")))
done
((cpu>0 && wall>0))
rec="$d/$(date +%s).start"
start=$(date +%s%N)
finish(){
  code=$?
  set +e
  { date -Is; echo "elapsed_ns $(($(date +%s%N)-start))"; echo "exit $code";cat "$cg/cpu.stat"
    for key in memory.peak memory.swap.peak memory.events; do echo "$key"; cat "$cg/$key"; done
    du -sB1 "$d"
  } >"$rec.exit"
  exit "$code"
}
trap finish EXIT
exec >>"$rec.log" 2>&1
export SRC="$1" CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
py="$PWD/runs/ops/r45-production-20261207/prodenv/bin/python"
{ date -Is;echo "source $SRC"; echo "CPU $cpu wall $wall";sha256sum "$d/dai.py" "$d/run.sh";cat "$cg/memory.max" "$cg/memory.swap.max" "$cg/cpu.max";grep Cpus_allowed_list /proc/self/status; ionice -p $$; } >"$rec"
[[ $(cat "$cg/memory.max") == 4294967296 && $(cat "$cg/memory.swap.max") == 0 ]]
(ulimit -t "$cpu"; exec /usr/bin/time -v -o "$rec.time" timeout --signal=KILL "$wall" "$py" -Bu "$d/dai.py")
