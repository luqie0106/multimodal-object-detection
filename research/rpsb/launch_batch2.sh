#!/usr/bin/env bash
set -uo pipefail
# RPSB real-detection two-update admission on Tianxuan. Env: ATTEMPT (required, unique).
# stdout/stderr go to separate logs; the workload exit code is persisted to exit_code.txt.
repo=/home/luqie/projects/mmd
att="$repo/runs/ops/rpsb-batch2-20261208/${ATTEMPT:?ATTEMPT required}"
if [[ -e "$att" ]]; then echo "output_exists=$att" >&2; exit 73; fi
mkdir -p "$att"
date -Is > "$att/started.txt"
git -C "$repo" rev-parse HEAD > "$att/repository_commit.txt"
sha256sum "$repo/research/rpsb_batch2_admission.py" "$repo/research/rpsb_detect_admission.py" "$repo/research/rpsb/model.py" > "$att/source_sha256.txt"
cd "$repo" || exit 72
set +e
nice -n 5 env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 NUMBA_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$repo" \
  "$repo/.r45-envs/ltdetr/bin/python" -B -u research/rpsb_batch2_admission.py --root "$repo" --threads 2 --batch "${BATCH:-2}" --accumulate "${ACCUM:-1}" --phases "${PHASES:-formal:40,dense:40}" --epoch "${EPOCH:-10}" --output "$att/results" \
  > "$att/stdout.log" 2> "$att/stderr.log"
code=$?
set -e
echo "$code" > "$att/exit_code.txt"
date -Is > "$att/ended.txt"
printf 'status=%s\nstdout=%s\nstderr=%s\nexit_code=%s\n' "$code" "$att/stdout.log" "$att/stderr.log" "$att/exit_code.txt"
exit "$code"
