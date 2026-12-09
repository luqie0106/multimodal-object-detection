#!/usr/bin/env bash
set -u

ROOT=/home/luqie/projects/mmd
OUT="$ROOT/runs/research/align_next_p2_20261208"
LAUNCH_LOG="$ROOT/runs/research/align_next_p2_20261208-launch"
PY="$ROOT/.r45-envs/ltdetr/bin/python"

if [ "$#" -ne 5 ]; then
    exit 64
fi

P0_DIR=$1
P1_DIR=$2
P0_GPU_SECONDS=$3
P1_TOTAL_GPU_SECONDS=$4
P2_GPU_SECONDS=$5

mkdir -p "$LAUNCH_LOG"
"$PY" -B -u "$ROOT/research/align_next/p2_run.py" \
    --root "$ROOT" \
    --out "$OUT" \
    --python "$PY" \
    --p0-dir "$P0_DIR" \
    --p1-dir "$P1_DIR" \
    --p0-gpu-seconds "$P0_GPU_SECONDS" \
    --p1-total-gpu-seconds "$P1_TOTAL_GPU_SECONDS" \
    --gpu-budget-seconds "$P2_GPU_SECONDS" \
    > "$LAUNCH_LOG/runner.stdout.log" 2> "$LAUNCH_LOG/runner.stderr.log"
rc=$?
printf '%s\n' "$rc" > "$OUT/exit_code.txt"
exit "$rc"
