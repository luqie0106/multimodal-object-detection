#!/usr/bin/env bash
set -uo pipefail
repo=/home/luqie/projects/mmd
out=$repo/runs/research/align_next_p1_20261208
stage=${1:?extract or fit}
attempt=${2:?unique attempt name}
case "$stage" in extract|fit) ;; *) exit 64 ;; esac
logs=$out/recovery/$attempt
mkdir -p "$logs"
[[ ! -e "$logs/exit_code.txt" ]] || exit 73
export PYTHONPATH="$repo" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
if [[ "$stage" == fit ]]; then export CUDA_VISIBLE_DEVICES=""; fi
# 239 seconds charged by the preserved failure ledger; retain original total 900.
export MMD_P1_GPU_SECONDS_CAP=${MMD_P1_GPU_SECONDS_CAP:-661}
"$repo/.r45-envs/ltdetr/bin/python" -B -u "$repo/research/align_next/ir_probe.py" "$stage" --root "$repo" --out "$out" \
  > "$logs/stdout.log" 2> "$logs/stderr.log"
rc=$?
printf '%s\n' "$rc" > "$logs/exit_code.txt"
exit "$rc"
