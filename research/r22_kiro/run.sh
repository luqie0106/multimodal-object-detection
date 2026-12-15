#!/bin/bash
# systemd-run --user --unit=... -p Nice=19 -p IOSchedulingClass=idle -p MemoryMax=3G -p MemorySwapMax=0 -p CPUAffinity=0 ... run.sh zero|rank COMMIT
set -eu
umask 077
cd "$HOME/projects/mmd"
d="$PWD/runs/research/r22-kiro-20261215"
py="$PWD/runs/ops/r45-production-20261207/prodenv/bin/python"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export R22_SOURCE="$2"
stage=$1
case "$stage" in
zero) cap=3600; entry=r22.py; report=report.json;;
rank) cap=720; entry=rank.py; report=rank.json; grep -q '"R":true' "$d/report.json" || exit 78;;
*)exit 79;;
esac
exec >>"$d/$stage.log" 2>&1
exec 9>"$d/runner.lock"
flock -n 9
[[ ! -s "$d/$report" ]] || exit 0
cgroup="/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)"
cpu=0;wall=0
shopt -s nullglob
for p in "$d"/"$stage"-*.start; do
  [[ -s "$p.exit" ]] || exit 78
  cpu=$((cpu + $(awk '/^usage_usec /{print int($2/1000000)+3}' "$p.exit")))
  wall=$((wall + $(awk '/^elapsed /{print $2+3}' "$p.exit")))
done
start=$(date +%s)
rec="$d/$stage-$start.start"
finish(){
  code=$?
  set +e
  { date -Is; echo "elapsed $(($(date +%s)-start))";echo "exit $code"; cat "$cgroup/cpu.stat"
    for key in memory.peak memory.swap.peak memory.events; do echo "$key";cat "$cgroup/$key"; done
  } >"$rec.exit"
  exit "$code"
}
trap finish EXIT
export R22_CPU=$((cap-cpu-6)) R22_WALL=$((cap-wall-6))
{ date -Is; echo "$stage $R22_SOURCE $R22_CPU $R22_WALL"
  cat "$cgroup/memory.max" "$cgroup/memory.swap.max";grep Cpus_allowed_list /proc/self/status
  sha256sum "$d/$entry" "$d/r22_calcs.py" "$PWD/runs/research/r21-a0-20261215/a0.py"
} >"$rec"
((R22_CPU > 0 && R22_WALL > 0))
( ulimit -t "$R22_CPU"; exec /usr/bin/time -v -o "$rec.time" timeout -k 2 "$R22_WALL" "$py" -Bu "$d/$entry" )

