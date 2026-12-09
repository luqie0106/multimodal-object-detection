#!/usr/bin/env bash
set -uo pipefail
out=/home/luqie/projects/mmd/runs/research/query_ir_20261208/corners-20261209
code=$out/delivery-code
mkdir -p "$out/finalizer-logs"
exec >"$out/finalizer-logs/stdout.log" 2>"$out/finalizer-logs/stderr.log"
trap 'rc=$?; printf "%s\n" "$rc" > "$out/finalizer-logs/exit_code.txt"' EXIT
# Wait only for the existing chain; never restart train/export/score here.
while [[ ! -f "$out/launcher-logs/phase2.exit_code.txt" ]]; do
  if ! systemctl --user is-active --quiet mmd-query-ir-corners-pair-20261209.service; then
    sleep 5
    [[ -f "$out/launcher-logs/phase2.exit_code.txt" ]] || exit 75
  fi
  sleep 10
done
[[ "$(cat "$out/launcher-logs/phase2.exit_code.txt")" == 0 ]] || exit 1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
/home/luqie/projects/mmd/.r45-envs/ltdetr/bin/python -B "$code/finalize.py" --root "$out" --templates "$out/delivery-templates"
