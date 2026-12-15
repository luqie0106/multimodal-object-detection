#!/bin/bash
set -euo pipefail
umask 077
here=$(dirname "$(realpath "$0")")
cd "$HOME/projects/mmd"
export SRC="$1" PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export ATTEMPT="$(date +%s)"
exec 8>"$here/task.lock"; flock -n 8
[[ ! -s "$here/C0.json" ]]
cg="/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)"
shopt -s nullglob
left=574
core=718
gpu=358
for rec in "$here"/*.start; do
  test -s "$rec.exit"
  left=$((left-$(awk '/^elapsed_ns /{print int($2/1e9)+2}' "$rec.exit")))
  core=$((core-$(awk '/^usage_usec /{print int($2/1e6)+2}' "$rec.exit")))
  if [[ -s "$rec.gpu" ]]; then
    gpu=$((gpu-$(awk '/^gpu_elapsed_ns /{print int($2/1e9)+2}' "$rec.gpu")))
  fi
done
((left>0 && core>0))
rec="$here/C0-$ATTEMPT.start"
start=$(date +%s%N)
finish(){
  code=$?
  set +e
  { date -Is;echo "elapsed_ns $(($(date +%s%N)-start))";echo "exit $code";cat "$cg/cpu.stat"
    for key in memory.peak memory.swap.peak memory.events; do echo "$key";cat "$cg/$key";done
  } >"$rec.exit"
  exit "$code"
}
trap finish EXIT
exec >>"$rec.log" 2>&1
{ date -Is;echo "source $SRC";echo "remaining_wall_s $left";echo "remaining_core_s $core";echo "remaining_gpu_s $gpu"
  sha256sum "$here"/C0_*.py "$here/run_c0.sh";cat "$cg/memory.max" "$cg/memory.swap.max" "$cg/cpu.max"
  grep Cpus_allowed_list /proc/self/status; } >"$rec"
if [[ ! -s "$here/capture.json" ]]; then
  ((gpu>0))
  (
    exec 9>>runs/ops/mmd-next-stage-20261209.gpu.lock; flock -n 9
    begin=$(date +%s%N)
    gpu_end(){
      code=$?; set +e
      { date -Is;echo "gpu_elapsed_ns $(($(date +%s%N)-begin))";echo "exit $code"; } >"$rec.gpu"
      exit "$code"
    }
    trap gpu_end EXIT
    export GPU_BUDGET="$gpu"
    GPU_START_MONO=$("$PWD/.r45-envs/ltdetr/bin/python" -c 'import time; print(time.monotonic())')
    export GPU_START_MONO
    # Two execution threads pinned to two physical cores for the BF16 capture.
    (ulimit -t "$core";exec /usr/bin/time -v -o "$rec.gpu.time" timeout --signal=KILL "$((gpu<left?gpu:left))"       taskset -c 0,1 "$PWD/.r45-envs/ltdetr/bin/python" -Bu "$here/C0_capture.py")
  )
fi
echo "C0 capture finished and shared lock released; starting labels only after choice freeze"
used=$(awk '/^usage_usec /{print int($2/1e6)+1}' "$cg/cpu.stat")
core=$((core-used))
left=$((left-($(date +%s%N)-start)/1000000000-1))
((left>0 && core>0))
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1
(ulimit -t "$core";exec /usr/bin/time -v -o "$rec.cpu.time" timeout --signal=KILL "$left"   taskset -c 0 "$PWD/runs/ops/r45-production-20261207/prodenv/bin/python" -Bu "$here/C0_score.py")
