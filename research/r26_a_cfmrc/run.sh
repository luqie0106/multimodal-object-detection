#!/bin/bash
# Run once per completed stage; cumulative limits including prior non-zero exits.
set -euo pipefail
umask 077
cd "$HOME/projects/mmd"
d=$(dirname "$(realpath "$0")"); mode=$1; export SRC=$2
cg="/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)"
exec 8>>"$d/own.lock"; flock -n 8
shopt -s nullglob
cpu=10795; wall=14395; gpu=13195
for old in "$d"/*.start; do
  test -s "$old.exit" || exit 78
  cpu=$((cpu-$(awk '/^usage_usec /{print int($2/1e6)+1}' "$old.exit")))
  wall=$((wall-$(awk '/^elapsed_ns /{print int($2/1e9)+1}' "$old.exit")))
  gpu=$((gpu-$(awk '/^locked_ns /{print int($2/1e9)+1}' "$old.exit")))
done
((cpu>0 && wall>0 && gpu>0))
stamp=$(date +%s%N); held=0;gpu_ns=0
rec="$d/$mode-$stamp.start"
finish(){
  rc=$?
  set +e
  end=$(date +%s%N)
  if ((held>0)); then held=$((end-held));fi
  { date -Is; echo "elapsed_ns $((end-stamp))";echo "locked_ns $((held+gpu_ns))";echo "exit $rc";cat "$cg/cpu.stat"
    for k in memory.peak memory.swap.peak memory.events; do echo "$k"; cat "$cg/$k"; done
    du -sB1 "$d"
  } >"$rec.exit"
  exit "$rc"
}
trap finish EXIT
exec >>"$rec.log" 2>&1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$PWD" CG="$cg" REMCPU=$cpu REMGPU=$gpu REMWALL=$wall
export CUDA_VISIBLE_DEVICES=""
py="$PWD/.r45-envs/ltdetr/bin/python"
{ date -Is;echo "source $SRC";echo "cpu $cpu wall $wall gpu $gpu";sha256sum "$d"/*.py "$d"/*.sh "$d/admission.json";cat "$cg/memory.max" "$cg/memory.swap.max" "$cg/cpu.max";grep Cpus_allowed_list /proc/self/status;ionice -p $$; } >"$rec"
[[ $(cat "$cg/memory.max") == 7516192768 && $(cat "$cg/memory.swap.max") == 0 ]]
case "$mode" in
 prepare) [[ ! -f "$d/data.json" ]];cmd=(taskset -c 0 "$py" -Bu "$d/prepare.py");;
 stage1) source "$d/stage.sh";exit 0;;
 g0)
  [[ -s "$d/data.json" && -s "$d/pairs-reviewed.txt" ]]
  exec 9<>"$PWD/runs/ops/mmd-next-stage-20261209.gpu.lock";flock -n 9
  held=$(date +%s%N)
  python3 -c 'import json;assert all(x["status"] in ["done","skipped","cancelled"] for x in json.load(open("runs/ops/training-queue/state.json"))["tasks"])'
  [[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
  nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
  export CUDA_VISIBLE_DEVICES=0
  if ((wall>gpu));then wall=$gpu;fi
  cmd=(taskset -c 0-1 "$py" -Bu "$d/cf.py" "$mode")
  ;;
 *) exit 2;;
esac
(ulimit -t "$cpu";exec /usr/bin/time -v -o "$rec.time" timeout -k 2s "$wall" "${cmd[@]}")
