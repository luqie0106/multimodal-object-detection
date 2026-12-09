#!/usr/bin/env bash
set -uo pipefail
repo=/home/luqie/projects/mmd
out=$repo/runs/research/align_next_p1_corrected_20261209
py=$repo/.r45-envs/ltdetr/bin/python
mkdir -p "$out/logs" "$out/source_code"
export PYTHONPATH="$repo" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
cp "$repo/research/align_next/ir_probe.py" "$repo/research/align_next/ir_probe_corrected.py" "$out/source_code/"
trap 'rc=$?; printf "%s\n" "$rc" > "$out/logs/chain.exit_code.txt"' EXIT
for stage in extract fit; do
  if [[ -f "$out/logs/$stage.exit_code.txt" ]] && [[ "$(cat "$out/logs/$stage.exit_code.txt")" == 0 ]]; then continue; fi
  if [[ "$stage" == fit ]]; then export CUDA_VISIBLE_DEVICES=""; else export CUDA_VISIBLE_DEVICES=0; fi
  "$py" -B -u "$repo/research/align_next/ir_probe_corrected.py" "$stage" --out "$out" \
     > "$out/logs/$stage.stdout.log" 2> "$out/logs/$stage.stderr.log"
  rc=$?
  printf '%s\n' "$rc" > "$out/logs/$stage.exit_code.txt"
  [[ "$rc" == 0 ]] || exit "$rc"
done
