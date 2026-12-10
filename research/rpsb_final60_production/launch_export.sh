#!/usr/bin/env bash
set -uo pipefail
# Final60 Test1000 export chain on tx: RPSB then RGB-only (real mode). Env: ATTEMPT (required), LIMIT (0 = all 1000), OUT_BASE.
# stdout/stderr go to separate per-arm logs; each arm's exit code is persisted; chain exit code in $att/exit_code.txt.
repo=/home/luqie/projects/mmd
B=$repo/runs/ops/rpsb-train-20261208
att="${OUT_BASE:-$repo/runs/ops/rpsb-final60-production-20261208}/${ATTEMPT:?ATTEMPT required}"
if [[ -e "$att" ]]; then echo "output_exists=$att" >&2; exit 73; fi
mkdir -p "$att/logs"
date -Is > "$att/started.txt"
git -C "$repo" rev-parse HEAD > "$att/repository_commit.txt"
sha256sum "$repo/research/rpsb_final60_production/export_test1000.py" "$repo/research/rpsb_train.py" > "$att/source_sha256.txt"
cd "$repo" || exit 72
final=0
for arm in rpsb rgb; do
  nice -n 5 env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$repo" \
    "$repo/.r45-envs/ltdetr/bin/python" -B -u research/rpsb_final60_production/export_test1000.py --root "$repo" --arm "$arm" \
    --run "$B/$arm-60" --test-root "$repo/datasets/Test1000" --out "$att/$arm" --limit "${LIMIT:-0}" \
    > "$att/logs/$arm.stdout.log" 2> "$att/logs/$arm.stderr.log"
  code=$?
  echo "$code" > "$att/logs/$arm.exit_code.txt"
  [[ $code != 0 ]] && final=$code
done
echo "$final" > "$att/exit_code.txt"
date -Is > "$att/ended.txt"
printf 'status=%s\nlogs=%s\nexit_code=%s\n' "$final" "$att/logs" "$att/exit_code.txt"
exit "$final"
