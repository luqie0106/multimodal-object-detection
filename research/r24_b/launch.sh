#!/bin/bash
# systemd-run --user -p Nice=19 -p IOSchedulingClass=idle -p CPUAffinity=0-2 -p MemorySwapMax=0 -p MemoryMax=3G/5G ... launch.sh a/b sha
set -eu
umask 077
cd "$HOME/projects/mmd"
d="$PWD/runs/research/r24-b-k1-20261215"
export SRC="$2" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' PYTHONPATH="$d:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
exec >>"$d/$1.log" 2>&1
exec 9>"$d/run.lock"
flock -n 9
[[ ! -s "$d/$1.json" ]] || exit 0
cg="/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)"
cpu=0;wall=0
shopt -s nullglob
for f in "$d"/*.start; do
  [[ -s "$f.exit" ]] || exit 78
  cpu=$((cpu + $(awk '/^usage_usec /{print int($2/1000000)+3}' "$f.exit")))
  wall=$((wall + $(awk '/^wall_seconds /{print $2+3}' "$f.exit")))
done
cap=$((2980-cpu)); wt=$((4490-wall))
((cap>0 && wt>0))
start=$(date +%s)
f="$d/$1-$start.start"
finish(){
  code=$?;set +e
  { date -Is;echo "exit $code";echo "wall_seconds $(($(date +%s)-start))";cat "$cg/cpu.stat"
    for n in memory.peak memory.swap.peak memory.events; do echo "$n"; cat "$cg/$n"; done
  } >"$f.exit"
  exit "$code"
}
if [[ $1 == b ]]; then
  cp "$d/../round18-e0-20261214b/protocol.md" "$d/protocol.md"
  # Budget applies to all workers; watchdog debits from the service cgroup, not individual processes.
  ( while sleep 2; do
      if awk -v n="$cap" '/^usage_usec /{exit !($2>=n*1e6)}' "$cg/cpu.stat"; then
        kill -TERM "$$"; exit
      fi
    done ) &
  guard=$!
fi
trap 'if [ -n "${guard:-}" ]; then kill "$guard" 2>/dev/null || :; fi; finish' EXIT
{ date -Is;echo "source $SRC";echo "cpu_limit_seconds $cap wall_limit $wt"
  cat "$cg/memory.max" "$cg/memory.swap.max";grep Cpus_allowed_list /proc/self/status
  sha256sum "$d"/{FREEZE.md,ledger.py,launch.sh,"$1.py"}
} >"$f"
p="$PWD/runs/ops/r45-production-20261207/prodenv/bin/python"
( ulimit -t "$cap"; exec /usr/bin/time -v -o "$f.time" timeout -k 2 "$wt" "$p" -Bu "$d/$1.py" )
