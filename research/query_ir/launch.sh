#!/usr/bin/env bash
# Single workload only. Invoke with systemd-run, as the existing RPSB launchers.
set -uo pipefail
if [[ $# -lt 3 ]]; then exit 64; fi
code_root=$1
out=$2
stage=$3
shift 3
repo=/home/luqie/projects/mmd
py="$repo/.r45-envs/ltdetr/bin/python"
if [[ -e "$out/logs/$stage.exit_code.txt" ]]; then exit 73; fi
mkdir -p "$out/logs"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$code_root:$repo"
if [[ "$stage" == cpu-* ]]; then export CUDA_VISIBLE_DEVICES=""; fi
"$py" -B -u "$code_root/research/query_ir/run.py" "$@" --root "$repo" --out "$out/$stage" \
  > "$out/logs/$stage.stdout.log" 2> "$out/logs/$stage.stderr.log"
rc=$?
printf '%s\n' "$rc" > "$out/logs/$stage.exit_code.txt"
exit "$rc"
