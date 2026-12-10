#!/usr/bin/env bash
set -euo pipefail
cd /home/luqie/projects/mmd
out=runs/ops/ecdet-closeout-fusion-20261210
while [[ ! -f "$out/exit_code.txt" ]]; do sleep 5; done
[[ "$(cat "$out/exit_code.txt")" == 0 ]]
py=runs/ops/r45-production-20261207/prodenv/bin/python
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
set +e
"$py" -B "$out/source/stability.py" --root "$PWD" --results "$PWD/$out/results" >"$out/stability.stdout.log" 2>"$out/stability.stderr.log"
code=$?
printf '%s\n' "$code" >"$out/stability.exit_code.txt"
[[ "$code" == 0 ]] || exit "$code"
"$py" -B "$out/source/report.py" --root "$PWD" --results "$PWD/$out/results" --deployment "$PWD/$out/source/production_base.json" --out "$PWD/$out/delivery" >"$out/report.stdout.log" 2>"$out/report.stderr.log"
code=$?
printf '%s\n' "$code" >"$out/report.exit_code.txt"
exit "$code"
