#!/usr/bin/env bash
set -euo pipefail
umask 077
out=$(dirname "$(realpath "$0")")
cd "$HOME/projects/mmd"
export SRC="$1" PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1 BLIS_NUM_THREADS=1
exec 8>"$out/task.lock"; flock -n 8
[[ ! -s "$out/result.json" ]]
cg="/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)"
shopt -s nullglob
wall=502
cores=574
gpu=214
for a in "$out"/*.start; do
  [[ -s "$a.exit" ]]
  wall=$((wall-$(awk '/^elapsed_ns / {print int($2/1e9)+2}' "$a.exit")))
  cores=$((cores-$(awk '/^usage_usec / {print int($2/1e6)+2}' "$a.exit")))
  if [[ -s "$a.gpu" ]]; then gpu=$((gpu-$(awk '/^gpu_elapsed_ns / {print int($2/1e9)+2}' "$a.gpu"))); fi
done
((wall>0 && cores>0))
start=$(date +%s%N)
rec="$out/B1T-$(date +%s).start"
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
{ date -Is;echo "source $SRC";echo "wall $wall";echo "cores $cores";echo "gpu $gpu";
  sha256sum "$out"/*.py "$out/run.sh";cat "$cg/memory.max" "$cg/memory.swap.max" "$cg/cpu.max";
  grep Cpus_allowed_list /proc/self/status; } >"$rec"
pyp="$PWD/runs/ops/r45-production-20261207/prodenv/bin/python"
pyg="$PWD/.r45-envs/ltdetr/bin/python"
get_budget(){
  leftwall=$((wall-($(date +%s%N)-start)/1000000000-1))
  leftcores=$((cores-$(awk '/^usage_usec /{print int($2/1e6)+1}' "$cg/cpu.stat")))
  ((leftwall>0 && leftcores>0))
}
cpu(){
  get_budget
  (export CUDA_VISIBLE_DEVICES='';ulimit -t "$leftcores";exec /usr/bin/time -v -o "$rec.$1.time"      timeout --signal=KILL "$leftwall" taskset -c 0 "$pyp" -Bu "$out/b1_transfer.py" "$1")
}
if [[ ! -s "$out/heads.json" ]]; then cpu fit; fi
if [[ ! -s "$out/h_parents.json" ]]; then cpu parents; fi
if [[ ! -s "$out/capture.json" ]]; then
  get_budget
  ((gpu>0))
  lim=$((gpu<leftwall?gpu:leftwall))
  # At most two physical host cores; CPU remaining is counted in the service cgroup.
  lim=$((lim<leftcores/2?lim:leftcores/2))
  ((lim>0))
  (
    exec 9>>runs/ops/mmd-next-stage-20261209.gpu.lock; flock -n 9
    begin=$(date +%s%N)
    gpu_end(){
      code=$?
      set +e
      { date -Is;echo "gpu_elapsed_ns $(($(date +%s%N)-begin))";echo "exit $code"; } >"$rec.gpu"
      exit "$code"
    }
    trap gpu_end EXIT
    export GPU_BUDGET="$lim"
    GPU_START_MONO=$("$pyg" -c 'import time; print(time.monotonic())')
    export GPU_START_MONO
    (ulimit -t "$leftcores";exec /usr/bin/time -v -o "$rec.gpu.time" timeout --signal=KILL "$lim"       taskset -c 0,1 "$pyg" -Bu "$out/capture.py")
  )
fi
if [[ ! -s "$out/scores_locked.json" ]]; then cpu predict; fi
cpu score
