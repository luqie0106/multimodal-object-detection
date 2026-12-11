#!/usr/bin/env bash
set -Eeuo pipefail

attempt=$1
stage_id=$2
action=$3
shift 3
stage="$attempt/stages/$stage_id"
prep="$attempt/prep"
source=/root/autodl-tmp/r46/code/ecdetseg
python="$attempt/py311/bin/python"
config="$prep/configs/ecdet/ecdet_x_1024_mmd.yml"
if [[ ! -d "$stage" || -e "$stage/stdout.log" || -e "$stage/stderr.log" || -e "$stage/exit_code.txt" ]]; then
  printf 'Use a fresh R46 stage directory.\n' >&2
  exit 2
fi

finish() {
  local status=$?
  trap - EXIT
  printf '%s\n' "$status" > "$stage/exit_code.tmp"
  mv "$stage/exit_code.tmp" "$stage/exit_code.txt"
  if (( status != 0 )); then
    printf '{"status":"failed","stage":"%s","action":"%s","exit_code":%d,"stdout":"stdout.log","stderr":"stderr.log"}\n' \
      "$stage_id" "$action" "$status" > "$stage/failure_receipt.json"
  fi
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
exec > "$stage/stdout.log" 2> "$stage/stderr.log"

if [[ $(cat "$attempt/install.exit") != 0 ]]; then
  printf 'The isolated install has not passed.\n' >&2
  exit 20
fi
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$source"

if [[ "$action" == score || "$action" == audit ]]; then
  export CUDA_VISIBLE_DEVICES=""
else
  exec 9> /root/autodl-tmp/r46/.admission-gpu.lock
  if ! flock -n 9; then
    printf 'An R46 admission phase already holds the GPU lock.\n' >&2
    exit 21
  fi
  nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv > "$stage/gpu_before.csv"
  nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader > "$stage/gpu_processes_before.csv"
  memory=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)
  if [[ -s "$stage/gpu_processes_before.csv" ]] || (( memory != 0 )); then
    printf 'GPU 0 occupied, memory.used=%s MiB.\n' "$memory" >&2
    exit 22
  fi
  export CUDA_VISIBLE_DEVICES=0
fi

cd "$source"
case "$action" in
  ops)
    "$python" -u "$prep/probe_sm75_fp16.py" --source-root "$source" --output "$stage/operators.json"
    ;;
  audit)
    "$python" -u "$prep/audit_ecdet_checkpoint.py" --source-root "$source" \
      --config "$config" --output "$stage/checkpoint_audit.json"
    ;;
  step|epoch|resume)
    batch_size=$1
    shift
    "$python" -u "${R46_UPDATE_PROBE:-$prep/probe_ecdet_update.py}" --source-root "$source" \
      --config "$config" --output-dir "$stage" --batch-size "$batch_size" --mode "$action" "$@"
    ;;
  export)
    "$python" -u "$prep/probe_ecdet_h600.py" export --source-root "$source" \
      --config "$config" --output-dir "$stage" --checkpoint "$1"
    ;;
  score)
    "$python" -u "$prep/probe_ecdet_h600.py" score --output-dir "$stage" --export-dir "$1"
    ;;
  *)
    printf 'Unsupported admission phase: %s\n' "$action" >&2
    exit 23
    ;;
esac
