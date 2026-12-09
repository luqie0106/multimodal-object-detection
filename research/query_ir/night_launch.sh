#!/usr/bin/env bash
# Single unattended controller; run under user systemd with explicit RAM/Swap limits.
set -uo pipefail
if [[ $# -lt 2 ]]; then exit 64; fi
code_root=$1
out=$2
shift 2
repo=/home/luqie/projects/mmd
py="$repo/.r45-envs/ltdetr/bin/python"
mkdir -p "$out/controller-logs"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$code_root:$repo" CUDA_VISIBLE_DEVICES=0
"$py" -B "$code_root/research/query_ir/night.py" --root "$repo" --code "$code_root" --out "$out" "$@" \
  > "$out/controller-logs/controller.stdout.log" 2> "$out/controller-logs/controller.stderr.log"
rc=$?
printf '%s\n' "$rc" > "$out/controller-logs/controller.exit_code.txt"
exit "$rc"
