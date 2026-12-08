#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
  printf 'Usage: %s RUN_DIR ADMISSION_ATTEMPT_DIR [trainer arguments...]\n' "$0" >&2
}

if (( $# < 2 )); then
  usage
  exit 2
fi

run_dir=$1
attempt_dir=$2
invocation_dir=$PWD
shift 2

if [[ ! -d "$run_dir" || ! -d "$attempt_dir" ]]; then
  printf 'RUN_DIR and ADMISSION_ATTEMPT_DIR must already exist.\n' >&2
  exit 2
fi
run_dir=$(cd -- "$run_dir" && pwd -P)
attempt_dir=$(cd -- "$attempt_dir" && pwd -P)

trainer_args=()
while (( $# )); do
  case "$1" in
    --resume)
      trainer_args+=("$1")
      shift
      if (( $# )); then
        resume_path=$1
        if [[ "$resume_path" != /* ]]; then
          resume_path="$invocation_dir/$resume_path"
        fi
        trainer_args+=("$resume_path")
        shift
      fi
      ;;
    --resume=*)
      resume_path=${1#--resume=}
      if [[ "$resume_path" != /* ]]; then
        resume_path="$invocation_dir/$resume_path"
      fi
      trainer_args+=("--resume=$resume_path")
      shift
      ;;
    *)
      trainer_args+=("$1")
      shift
      ;;
  esac
done

source_root=/root/autodl-tmp/r46/code/ecdetseg
python="$attempt_dir/py311/bin/python"
trainer="$run_dir/train_ecdet_formal.py"
probe="$run_dir/probe_ecdet_update.py"
h600_probe="$run_dir/probe_ecdet_h600.py"
config="$run_dir/configs/ecdet/ecdet_x_1024_mmd_formal.yml"
gpu_lock=/root/autodl-tmp/r46/.admission-gpu.lock
preflight=0
for arg in "${trainer_args[@]}"; do
  if [[ "$arg" == --preflight ]]; then
    preflight=1
  fi
done

if [[ ! -d "$run_dir" || -e "$run_dir/stdout.log" || -e "$run_dir/stderr.log" || \
      -e "$run_dir/exit_code.txt" || -e "$run_dir/exit_code.tmp" || \
      -e "$run_dir/gpu_before.csv" || -e "$run_dir/gpu_processes_before.csv" || \
      -e "$run_dir/.formal-launch.lock" || -e "$run_dir/h600-export" || \
      -e "$run_dir/h600-score" || -e "$run_dir/final.pth" || \
      -e "$run_dir/epochs.jsonl" || -e "$run_dir/run.json" || \
      -e "$run_dir/complete.json" ]]; then
  printf 'Use an existing fresh formal run directory.\n' >&2
  exit 2
fi
if ! mkdir -- "$run_dir/.formal-launch.lock"; then
  printf 'Another launcher is already using this formal run directory.\n' >&2
  exit 2
fi

finish() {
  local status=$?
  trap - EXIT
  printf '%s\n' "$status" > "$run_dir/exit_code.tmp"
  mv -- "$run_dir/exit_code.tmp" "$run_dir/exit_code.txt"
  rmdir -- "$run_dir/.formal-launch.lock"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
exec > "$run_dir/stdout.log" 2> "$run_dir/stderr.log"

if [[ ! -d "$source_root" ]]; then
  printf 'Pinned ECDet source root is missing: %s\n' "$source_root" >&2
  exit 20
fi
if [[ ! -x "$python" ]]; then
  printf 'Isolated Python interpreter is missing or not executable: %s\n' "$python" >&2
  exit 20
fi
if [[ ! -f "$trainer" || ! -f "$probe" || ! -f "$h600_probe" || ! -f "$config" ]]; then
  printf 'Run directory must contain the formal trainer, both probes, and ECDet config.\n' >&2
  exit 20
fi
if [[ ! -d "$(dirname -- "$gpu_lock")" ]]; then
  printf 'GPU lock directory is missing: %s\n' "$(dirname -- "$gpu_lock")" >&2
  exit 21
fi

export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$source_root"

exec 9> "$gpu_lock"
if ! flock -n 9; then
  printf 'Another R46 admission job holds the GPU lock.\n' >&2
  exit 21
fi

nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu \
  --format=csv > "$run_dir/gpu_before.csv"
nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_gpu_memory \
  --format=csv,noheader > "$run_dir/gpu_processes_before.csv"
memory=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)
if [[ -s "$run_dir/gpu_processes_before.csv" ]] || (( memory != 0 )); then
  printf 'GPU 0 is occupied, memory.used=%s MiB.\n' "$memory" >&2
  exit 22
fi

export CUDA_VISIBLE_DEVICES=0
cd "$run_dir"
if (( preflight )); then
  train_limit=10m
else
  train_limit=7h
fi
if timeout --signal=TERM --kill-after=30s "$train_limit" "$python" -u "$trainer" \
  --source-root "$source_root" \
  --config "$config" \
  --output-dir "$run_dir" \
  "${trainer_args[@]}"; then
  train_status=0
else
  train_status=$?
fi
if (( train_status != 0 )); then
  printf 'Formal training exited with status %s.\n' "$train_status" >&2
  exit "$train_status"
fi

if (( preflight )); then
  printf 'Preflight complete; H600 export and score were skipped.\n'
  exit 0
fi

run_phase() {
  local phase_dir=$1
  shift
  local status
  if [[ -e "$phase_dir" ]]; then
    printf 'H600 phase output already exists: %s\n' "$phase_dir" >&2
    return 23
  fi
  mkdir -- "$phase_dir"
  if "$@" > "$phase_dir/stdout.log" 2> "$phase_dir/stderr.log"; then
    status=0
  else
    status=$?
  fi
  printf '%s\n' "$status" > "$phase_dir/exit_code.tmp"
  mv -- "$phase_dir/exit_code.tmp" "$phase_dir/exit_code.txt"
  return "$status"
}

if run_phase "$run_dir/h600-export" "$python" -u \
  "$h600_probe" export \
  --source-root "$source_root" \
  --config "$config" \
  --output-dir "$run_dir/h600-export" \
  --checkpoint "$run_dir/final.pth" \
  --expected-last-epoch 49; then
  :
else
  status=$?
  printf 'H600 export failed with status %s.\n' "$status" >&2
  exit "$status"
fi

if run_phase "$run_dir/h600-score" "$python" -u \
  "$h600_probe" score \
  --output-dir "$run_dir/h600-score" \
  --export-dir "$run_dir/h600-export"; then
  :
else
  status=$?
  printf 'H600 score failed with status %s.\n' "$status" >&2
  exit "$status"
fi
