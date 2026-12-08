#!/usr/bin/env bash
set -euo pipefail

# Tianxuan-only R10 B3 run. Usage: launch_r10_b3.sh <b0check|full>
# Run inside a transient user unit (systemd-run --user ... MemoryMax=3G); pins one
# CPU, nice 19, single thread. Outputs only below runs/ops/spatial-edge-20261207/b3-01-<stage>.
stage=${1:?stage b0check|full|dump}
# dump = rerun of full that also persists per-box B0raw/B3/B3dropOnly banks (approved replay, same algorithm)
case "$stage" in b0check) extra=(--b0-only); attempt=01 ;; full) extra=(); attempt=01 ;; dump) extra=(); attempt=02 ;; *) echo "bad stage" >&2; exit 64 ;; esac
repo_root=/home/luqie/projects/mmd
run_root="$repo_root/runs/ops/spatial-edge-20261207"
input_root="$run_root/inputs"
attempt_root="$run_root/b3-$attempt-$stage"
python_bin="$repo_root/.r45-envs/ltdetr/bin/python"
cpu=${B3_CPU:-5}

if [[ -e "$attempt_root" ]]; then echo "refusing to overwrite $attempt_root" >&2; exit 64; fi
mkdir -p "$attempt_root"
cp "$run_root/b3-src/run_r10_b3.py" "$attempt_root/run_r10_b3.py"
date -Is > "$attempt_root/started.txt"
sha256sum "$attempt_root/run_r10_b3.py" "$input_root/source/fusion.py" \
  "$input_root/route2-r10-a1-tile768.raw.json.gz" "$input_root/route2-r10-a0-whole768.json.gz" \
  "$run_root/r10-replay-01/results/r10_fix.json" > "$attempt_root/source_sha256.txt"
tail -1 /mnt/mmdtraining/r45-large-1616-01/formal/updates.jsonl > "$attempt_root/r45_update_before.json"

set +e
/usr/bin/time -f 'elapsed_seconds=%e max_rss_kib=%M' -o "$attempt_root/time.txt" \
  nice -n 19 taskset -c "$cpu" env CUDA_VISIBLE_DEVICES='' \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    PYTHONPATH="$input_root/source:$repo_root" \
    "$python_bin" -B -u "$attempt_root/run_r10_b3.py" \
      --inputs "$input_root" --dataset "$repo_root/datasets/Train2000" \
      --manifest "$input_root/source-h600-manifest.txt" --scene "$input_root/historical-scene.json" \
      --historical "$run_root/r10-replay-01/results/r10_fix.json" \
      --output "$attempt_root/results" "${extra[@]}" \
      > "$attempt_root/stdout.log" 2> "$attempt_root/stderr.log"
exit_code=$?
set -e
date -Is > "$attempt_root/ended.txt"
echo "$exit_code" > "$attempt_root/exit_code.txt"
tail -1 /mnt/mmdtraining/r45-large-1616-01/formal/updates.jsonl > "$attempt_root/r45_update_after.json"
exit "$exit_code"
