#!/bin/bash
set -eu
umask 077
cd "$HOME/projects/mmd"
d="$PWD/runs/research/r22-r-h3-screen-20261215"
run="$d/pressure-only"
export H3_SOURCE="$1" PYTHONPATH="$d/pressure-source:$PWD" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
exec >>"$run/run.log" 2>&1
exec 9>"$d/h3-cpu.lock"
flock -n 9
[[ -s "$d/primary.json" && ! -e "$run/pressure.json" ]] || exit 78
cg="/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)"
cpu=0
shopt -s nullglob
for f in "$d"/attempt-*.start "$run"/attempt-*.start; do
  [[ -s "$f.exit" ]] || exit 78
  cpu=$((cpu + $(awk '/^usage_usec /{print int($2/1000000)+2}' "$f.exit")))
done
cap=$((710-cpu)) # includes separate 5.08-core-second identity dry check and setup cushion.
((cap>145))
start=$(date +%s)
f="$run/attempt-$start.start"
finish(){
  code=$?;set +e
  { date -Is;echo "exit $code";echo "wall_seconds $(($(date +%s)-start))";cat "$cg/cpu.stat"
    for n in memory.peak memory.swap.peak memory.events; do echo "$n";cat "$cg/$n";done
  } >"$f.exit"
  exit "$code"
}
trap finish EXIT
{ date -Is;echo "source $H3_SOURCE";echo "remaining_cpu_limit_seconds $cap";cat "$cg/memory.max" "$cg/memory.swap.max"
  grep Cpus_allowed_list /proc/self/status
  sha256sum "$d/pressure-source/h3_screen/"{frozen_pressure_inputs.py,pressure.py,pressure.sh} "$d/primary.json"
} >"$f"
vp="$PWD/runs/ops/r45-production-20261207/prodenv/bin/python"
( ulimit -t "$cap"; exec /usr/bin/time -v -o "$f.time" timeout -k 2 600 "$vp" -Bu "$d/pressure-source/h3_screen/pressure.py" )
