#!/usr/bin/env bash
set -uo pipefail
# R47 GPU same-backend replay on Tianxuan. Env: ATTEMPT (required), SELECTION (fixed8|h600), ROLE, MODES.
# stdout/stderr go to separate logs; the workload exit code is persisted to exit_code.txt.
repo=/home/luqie/projects/mmd
att="$repo/runs/ops/r47-gpu-20261207/${ATTEMPT:?ATTEMPT required}"
if [[ -e "$att" ]]; then echo "output_exists=$att" >&2; exit 73; fi
mkdir -p "$att"
date -Is > "$att/started.txt"
git -C "$repo" rev-parse HEAD > "$att/repository_commit.txt"
sha256sum "$repo/research/r47/diagnose.py" > "$att/source_sha256.txt"
cd "$repo" || exit 72
set +e
nice -n 5 env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$repo" \
  "$repo/.r45-envs/ltdetr/bin/python" -B -u research/r47/diagnose.py --root "$repo" --output "$att/results" \
  --selection "${SELECTION:-fixed8}" --role "${ROLE:-Final100}" --modes "${MODES:-actual,biasfix}" --device cuda --budget-minutes 120 \
  > "$att/stdout.log" 2> "$att/stderr.log"
code=$?
set -e
echo "$code" > "$att/exit_code.txt"
date -Is > "$att/ended.txt"
printf 'status=%s\nstdout=%s\nstderr=%s\nexit_code=%s\n' "$code" "$att/stdout.log" "$att/stderr.log" "$att/exit_code.txt"
exit "$code"
