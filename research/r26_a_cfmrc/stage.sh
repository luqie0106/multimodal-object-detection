#!/bin/bash
# Called only by run.sh stage1, inside one unprivileged persistent user service.
# GPU lock is released during single-core unified scoring. No retry loop.
gpu_ns=0
statcpu(){ awk '/^usage_usec /{print int($2/1000000)+1}' "$cg/cpu.stat"; }
run(){
  local arm=$1 step=$2 quota limit begun
  shift 2
  quota=$((cpu-$(statcpu)-4)); limit=$((wall-($(date +%s%N)-stamp)/1000000000-4))
  if [[ "$step" == train-export ]];then
    rem=$((gpu-gpu_ns/1000000000-5));if ((limit>rem));then limit=$rem;fi
  fi
  ((quota>0 && limit>0))
  begun=$(date +%s%N)
  echo "$arm $step begin $(date -Is) cpu_left=$quota wall_left=$limit" | tee -a "$rec.steps"
  rc=0;(ulimit -t "$quota";exec /usr/bin/time -v -o "$rec.$arm.$step.time" timeout -k 2s "$limit" "$@") || rc=$?
  echo "$arm $step end $(date -Is) code=$rc wall_ns=$(($(date +%s%N)-begun)) cpu_used_s=$(statcpu)" | tee -a "$rec.steps"
  ((rc==0)) || exit "$rc"
}
[[ -s "$d/data.json" && -s "$d/pairs-reviewed.txt" && -s "$d/admission.json" && ! -e "$d/result.json" ]]
pyscore="$PWD/runs/ops/r45-production-20261207/prodenv/bin/python"
if [[ ! -s "$d/ref.json" ]];then
  run ref score taskset -c 0 "$pyscore" -Bu "$d/score.py" ref
fi
for key in real rgb real2 realA; do
   if [[ ! -s "$d/$key-done.json" ]];then
     exec 9<>"$PWD/runs/ops/mmd-next-stage-20261209.gpu.lock"; flock -n 9
     held=$(date +%s%N)
     python3 -c 'import json;assert all(x["status"] in ["done","skipped","cancelled"] for x in json.load(open("runs/ops/training-queue/state.json"))["tasks"])'
     taken=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader); [[ -z "$taken" ]]
     nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
     export CUDA_VISIBLE_DEVICES=0
     run "$key" train-export taskset -c 0-1 "$py" -Bu "$d/arm.py" "$key"
     export CUDA_VISIBLE_DEVICES=""
     flock -u 9; exec 9>&-
     gpu_ns=$((gpu_ns+$(date +%s%N)-held));held=0
     echo "locked_ns_cumulative_this_service $gpu_ns" >>"$rec.steps"
   fi
   if [[ ! -s "$d/$key-score.json" || ( "$key" == realA && ! -s "$d/result.json" ) ]]; then
     run "$key" score taskset -c 0 "$pyscore" -Bu "$d/score.py" "$key"
   fi
done
test -s "$d/result.json"
