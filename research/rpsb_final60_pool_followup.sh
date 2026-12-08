#!/usr/bin/env bash
# CPU-only bootstrap after the frozen score run exits successfully.
set -uo pipefail
cd /home/luqie/projects/mmd || exit 72
base=runs/ops/rpsb-final60-pool-20261208
attempt=$base/${SCORE_ATTEMPT:-attempt-06}
while [[ ! -f $attempt/exit_code.txt ]]; do sleep 20; done
code=$(cat "$attempt/exit_code.txt")
if [[ $code != 0 ]]; then echo "score failed $code"; exit "$code"; fi
PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= \
    "$PWD/runs/ops/r45-production-20261207/prodenv/bin/python" -B -u \
    research/rpsb_final60_pool_bootstrap.py --root "$PWD" \
    --results "$attempt/results" --out "$base/bootstrap"
code=$?
echo "$code" > "$base/bootstrap.exit_code.txt"
exit "$code"
