#!/usr/bin/env bash
set -euo pipefail
ATTEMPT=${1:?attempt required}
ROOT=/home/luqie/projects/mmd
test "$(cat "$ATTEMPT/exit_code.txt")" = 0
test ! -e "$ATTEMPT/postprocess.exit_code.txt"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
trap 'rc=$?; printf "%s\n" "$rc" > "$ATTEMPT/postprocess.exit_code.txt"' EXIT
nice -n 19 ionice -c 3 "$ROOT/.r45-envs/ltdetr/bin/python" -B -u "$ATTEMPT/src/report.py" \
  --results "$ATTEMPT/results" --plan "$ATTEMPT/src/plan.json" \
  --production-base "$ATTEMPT/src/production_base.json" --output "$ATTEMPT/delivery" \
  >"$ATTEMPT/logs/report.stdout.log" 2>"$ATTEMPT/logs/report.stderr.log"
