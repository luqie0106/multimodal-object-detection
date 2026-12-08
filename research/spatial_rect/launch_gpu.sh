#!/usr/bin/env bash
set -uo pipefail
# C4 square vs 768x1344 GPU H600 paired inference on Tianxuan. Env: ATTEMPT (required, unique), LIMIT (0 = full 600).
# stdout/stderr go to separate log files; the workload exit code is persisted to exit_code.txt.
repo=/home/luqie/projects/mmd
att="$repo/runs/ops/spatial-rect-c4-gpu-20261207/${ATTEMPT:?ATTEMPT required}"
if [[ -e "$att" ]]; then echo "output_exists=$att" >&2; exit 73; fi
mkdir -p "$att"
date -Is > "$att/started.txt"
git -C "$repo" rev-parse HEAD > "$att/repository_commit.txt"
sha256sum "$repo/research/spatial_rect/gpu_h600.py" "$repo/research/spatial_rect/cpu_admission.py" > "$att/source_sha256.txt"
cd "$repo" || exit 72
set +e
nice -n 10 env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  "$repo/.r45-envs/ltdetr/bin/python" -B -u research/spatial_rect/gpu_h600.py --root "$repo" --output "$att/results" \
  --limit "${LIMIT:-0}" > "$att/stdout.log" 2> "$att/stderr.log"
code=$?
set -e
echo "$code" > "$att/exit_code.txt"
date -Is > "$att/ended.txt"
printf 'status=%s\nstdout=%s\nstderr=%s\nexit_code=%s\n' "$code" "$att/stdout.log" "$att/stderr.log" "$att/exit_code.txt"
exit "$code"
