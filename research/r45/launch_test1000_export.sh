#!/usr/bin/env bash
set -uo pipefail
# R45 Final+Best Test1000 candidate export on Tianxuan (ext4 output). Env: ATTEMPT (required), LIMIT (0 = all 1000).
# stdout/stderr go to separate per-stage logs; each stage's exit code is persisted.
repo=/home/luqie/projects/mmd
att="$repo/runs/ops/r45-test1000-20261207/${ATTEMPT:?ATTEMPT required}"
ck=/mnt/mmdtraining/r45-large-1616-01/formal/native/exported_models
if [[ -e "$att" ]]; then echo "output_exists=$att" >&2; exit 73; fi
mkdir -p "$att/logs"
date -Is > "$att/started.txt"
git -C "$repo" rev-parse HEAD > "$att/repository_commit.txt"
sha256sum "$repo/research/r45/export_test1000.py" > "$att/source_sha256.txt"
cd "$repo" || exit 72
final_code=0
for role in Final Best; do
  case $role in Final) pt="$ck/exported_last.pt";; Best) pt="$ck/exported_best.pt";; esac
  nice -n 5 env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$repo" \
    "$repo/.r45-envs/ltdetr/bin/python" -B -u research/r45/export_test1000.py --checkpoint "$pt" --role "$role" \
    --out "$att/$role" --test-root "$repo/datasets/Test1000" --limit "${LIMIT:-0}" \
    > "$att/logs/$role.stdout.log" 2> "$att/logs/$role.stderr.log"
  code=$?
  echo "$code" > "$att/logs/$role.exit_code.txt"
  [[ $code != 0 ]] && final_code=$code
done
echo "$final_code" > "$att/exit_code.txt"
date -Is > "$att/ended.txt"
printf 'status=%s\nlogs=%s\nexit_code=%s\n' "$final_code" "$att/logs" "$att/exit_code.txt"
exit "$final_code"
