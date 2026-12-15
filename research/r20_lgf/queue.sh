#!/bin/bash
# TX, systemd --user. Each GPUsecond includes import/teardown and failed attempts.
set -euo pipefail
cd "$HOME/projects/mmd"
job=$PWD/runs/research/r20-lgf-20261215a
src=$job/src
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
cpu=$PWD/runs/ops/r45-production-20261207/prodenv/bin/python
exec >>"$job/queue.log" 2>&1
exec 9>>runs/ops/mmd-next-stage-20261209.gpu.lock
flock -n 9 || { echo "GPU locked";exit 73; }
if [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]; then echo "GPU occupied";exit 73;fi
trap 'rc=$?; echo "$(date -Is) $rc" >>"$job/exits"' EXIT
touch "$job/cost.tsv"
run_gpu(){
  local stage="$1" cap="$2" cost="$3"
  local all spent sec start rc end log reserved
  all=$(awk '{s+=$3} END{print s+0}' "$job/cost.tsv")
  spent=$(awk -v c="$cost" '$1==c{s+=$3} END{print s+0}' "$job/cost.tsv")
  sec=$(( cap - spent ))
  if (( sec>25200-all )); then sec=$((25200-all));fi
  if [[ "$stage" == R ]];then
    reserved=$(awk '$1=="export"{s+=$3} END{print 1800-s}' "$job/cost.tsv")
    if ((sec>25200-all-reserved));then sec=$((25200-all-reserved));fi
  fi
  export LGF_TRAIN_CAP=$sec
  if [[ -f "$job/active" ]];then echo 'Unexpected interruption; charge elapsed GPU before resumption';exit 74;fi
  ((sec>12)) || exit 75
  start=$(date +%s); log=$job/$stage-$start
  echo "$cost $stage $start $sec" >"$job/active"
  echo "$(date -Is) $stage start budget=$sec $py"
  rc=0
  /usr/bin/time -v -o "$log.time" timeout -k 4s $((sec-10))s "$py" -Bu "$src/fold.py" "$stage" >"$log.log" 2>&1 || rc=$?
  end=$(date +%s)
  echo "$cost $stage $((end-start+1)) $rc $start $end" >>"$job/cost.tsv"
  mv "$job/active" "$log.attempt"
  echo "$(date -Is) $stage rc=$rc"
  if ((rc)); then tail -20 "$log.log";exit "$rc";fi
}
for model in D R; do
  if [[ $model == D ]];then py=$PWD/.r45-envs/ltdetr/bin/python; cap=16200
  else py=$PWD/.r45-envs/rfdetr-lowenc/bin/python;cap=10800;fi
  [[ -s "$job/$model/complete.json" ]] || run_gpu "$model" "$cap" "$model"
  [[ -s "$job/$model/H.json" && -s "$job/$model/A.json" && -s "$job/$model/B.json" ]] || run_gpu "$model-export" 1800 export
  [[ -s "$job/$model/single.json" ]] || CUDA_VISIBLE_DEVICES='' /usr/bin/time -v -o "$job/$model/single.time" "$cpu" -Bu "$src/single.py" "$model"
  if grep -q '"review": true' "$job/$model/single.json" && [[ ! -s "$job/$model/review-cleared.json" ]];then echo "Review required: $model";exit 76;fi
done
echo "$(date -Is) export and scoring complete"

