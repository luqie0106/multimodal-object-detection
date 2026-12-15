#!/bin/bash
# systemd-run --user --unit=mmd-r22-r-h1-20261215 -p Nice=19 -p IOSchedulingClass=idle -p MemoryMax=3G -p MemorySwapMax=0 -p CPUAffinity=0 /bin/bash OUT/source/h1/launch.sh COMMIT
set -eu
umask 077
cd "$HOME/projects/mmd"
d="$PWD/runs/research/r22-r-h1-20261215"
p="$PWD/runs/ops/r45-production-20261207/prodenv/bin/python"
export H1_SOURCE="$1" PYTHONPATH="$d/source" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
exec >>"$d/run.log" 2>&1
exec 9>"$d/runner.lock"
flock -n 9
[[ ! -s "$d/result.json" ]] || exit 0
cg="/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)"
cpu=0; wall=0
shopt -s nullglob
for f in "$d"/attempt-*.start; do
  [[ -s "$f.exit" ]] || exit 78
  cpu=$((cpu + $(awk '/^usage_usec / {print int($2/1000000)+2}' "$f.exit")))
  wall=$((wall + $(awk '/^wall_seconds / {print $2+2}' "$f.exit")))
done
cpucap=$((360-cpu-5)); wallcap=$((600-wall-7))
((cpucap > 0 && wallcap > 0))
start=$(date +%s)
f="$d/attempt-$start.start"
finish() {
    code=$?
    set +e
    { date -Is; echo "exit $code"; echo "wall_seconds $(($(date +%s)-start))"
      cat "$cg/cpu.stat"
      for k in memory.peak memory.swap.peak memory.events; do echo "$k"; cat "$cg/$k"; done
    } > "$f.exit"
    exit "$code"
}
trap finish EXIT
{ date -Is; echo "source $H1_SOURCE"; echo "cpu_limit $cpucap"; echo "wall_limit $wallcap"
  cat "$cg/memory.max" "$cg/memory.swap.max"
  grep Cpus_allowed_list /proc/self/status
  sha256sum "$d"/source/{r22.py,rank.py,h1/{PROTOCOL.md,transfer.py,launch.sh}}
} > "$f"
( ulimit -t "$cpucap"; exec /usr/bin/time -v -o "$f.time" timeout -k 2 "$wallcap" "$p" -Bu "$d/source/h1/transfer.py" )
