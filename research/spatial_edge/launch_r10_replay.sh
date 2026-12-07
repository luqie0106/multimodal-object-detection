#!/usr/bin/env bash
set -euo pipefail

# Tianxuan-only replay of the existing R10 B0/B1/B2 protocol.
# The transferred candidate files stay on Tianxuan; this script writes outputs
# only below runs/ops/spatial-edge-20261207.
repo_root=/home/luqie/projects/mmd
run_root="$repo_root/runs/ops/spatial-edge-20261207"
input_root="$run_root/inputs"
attempt_root="$run_root/r10-replay-01"
result_root="$attempt_root/results"
python_bin="$repo_root/.r45-envs/ltdetr/bin/python"

if [[ -e "$result_root" || -e "$attempt_root/complete.json" ]]; then
  echo "refusing to overwrite existing R10 replay output" >&2
  exit 64
fi
mkdir -p "$attempt_root"
started_at=$(date -Is)
printf '%s\n' "$started_at" > "$attempt_root/started.txt"
printf '%s\n' "$(git -C "$repo_root" rev-parse HEAD)" > "$attempt_root/repository_commit.txt"
sha256sum \
  "$input_root/route2-r10-a0-whole768.json.gz" \
  "$input_root/route2-r10-a1-tile768.json.gz" \
  "$input_root/route2-r10-a1-tile768.raw.json.gz" \
  "$input_root/route2-dfine-l8_s0-last.json.gz" \
  "$input_root/source/r10_fix.py" > "$attempt_root/source_sha256.txt"
tail -1 /mnt/mmdtraining/r45-large-1616-01/formal/updates.jsonl > "$attempt_root/r45_update_before.json"

set +e
/usr/bin/time -f 'elapsed_seconds=%e max_rss_kib=%M' -o "$attempt_root/time.txt" \
  nice -n 19 taskset -c 7 env \
    CUDA_VISIBLE_DEVICES='' \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    PYTHONPATH="$input_root/source:$repo_root" \
    "$python_bin" -B -u "$input_root/source/r10_fix.py" \
      --dataset "$repo_root/datasets/Train2000" \
      --val-list "$input_root/source-h600-manifest.txt" \
      --scene-file "$input_root/historical-scene.json" \
      --a-1 "$input_root/route2-dfine-l8_s0-last.json.gz" \
      --a0 "$input_root/route2-r10-a0-whole768.json.gz" \
      --a1 "$input_root/route2-r10-a1-tile768.json.gz" \
      --a1-raw "$input_root/route2-r10-a1-tile768.raw.json.gz" \
      --draws 600 \
      --out "$result_root" \
      > "$attempt_root/stdout.log" 2> "$attempt_root/stderr.log"
exit_code=$?
set -e
ended_at=$(date -Is)
printf '%s\n' "$ended_at" > "$attempt_root/ended.txt"
printf '%s\n' "$exit_code" > "$attempt_root/exit_code.txt"
tail -1 /mnt/mmdtraining/r45-large-1616-01/formal/updates.jsonl > "$attempt_root/r45_update_after.json"
if [[ "$exit_code" == 0 && -f "$result_root/r10_fix.json" ]]; then
  printf '{"exit_code":0,"started":"%s","ended":"%s","result":"results/r10_fix.json"}\n' \
    "$started_at" "$ended_at" > "$attempt_root/complete.json"
fi
exit "$exit_code"
