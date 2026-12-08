#!/usr/bin/env bash
# Run the synthetic native CUDA probe in a fresh directory after installation.
set -Eeuo pipefail

run=$1
prefix=$2
probe=$3
install_exit=$4

if [[ ! -d "$run" || -e "$run/stdout.log" || -e "$run/stderr.log" || -e "$run/exit_code.txt" ]]; then
  printf 'Use a fresh Co-DETR stage directory.\n' >&2
  exit 2
fi

finish() {
  local status=$?
  trap - EXIT
  printf '%s\n' "$status" > "$run/exit_code.tmp"
  mv -- "$run/exit_code.tmp" "$run/exit_code.txt"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
exec > "$run/stdout.log" 2> "$run/stderr.log"

for ((attempt=0; attempt<180; attempt++)); do
  [[ ! -s "$install_exit" ]] || break
  sleep 5
done
if [[ ! -s "$install_exit" ]] || [[ $(cat "$install_exit") != 0 ]]; then
  printf 'The independent Co-DETR environment did not pass installation.\n' >&2
  exit 20
fi

exec 9> /root/autodl-tmp/r46/.admission-gpu.lock
if ! flock -n 9; then
  printf 'An R46 stage holds the GPU lock.\n' >&2
  exit 21
fi
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv > "$run/gpu_before.csv"
nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader > "$run/gpu_processes_before.csv"
memory=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)
if [[ -s "$run/gpu_processes_before.csv" ]] || (( memory != 0 )); then
  printf 'GPU 0 occupied, memory.used=%s MiB.\n' "$memory" >&2
  exit 22
fi

export CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout --signal=TERM --kill-after=15s 90s "$prefix/bin/python" -u "$probe" --output-json "$run/operators.json"
