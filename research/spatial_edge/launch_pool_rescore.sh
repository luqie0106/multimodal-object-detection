#!/usr/bin/env bash
set -euo pipefail

# Tianxuan-only CPU rescoring of the persisted R10 B3 banks inside frozen V35-V38 pools.
# Run inside a transient user unit (systemd-run --user ... MemoryMax=3G). One CPU, nice 19, one thread, no GPU.
repo_root=/home/luqie/projects/mmd
run_root="$repo_root/runs/ops/spatial-edge-20261207"
attempt_root="$run_root/pool-rescore-${POOL_ATTEMPT:-01}"
python_bin="$repo_root/.r45-envs/ltdetr/bin/python"
cpu=${POOL_CPU:-5}

if [[ -e "$attempt_root" ]]; then echo "refusing to overwrite $attempt_root" >&2; exit 64; fi
mkdir -p "$attempt_root"
cp "$run_root/b3-src/rescore_pools.py" "$attempt_root/rescore_pools.py"
date -Is > "$attempt_root/started.txt"
git -C "$repo_root" rev-parse HEAD > "$attempt_root/repository_commit.txt"
sha256sum "$attempt_root/rescore_pools.py" "$run_root/b3-src/teammate_r44_rescore.py" \
  "$run_root/b3-02-dump/results/"*.gz "$run_root/b3-02-dump/results/b3_results.json" \
  "$run_root/inputs/route2-r10-a0-whole768.json.gz" "$run_root/inputs/route2-r10-a1-tile768.json.gz" \
  "$run_root/b3-src/fallback_stems.txt" > "$attempt_root/source_sha256.txt"
tail -1 /mnt/mmdtraining/r45-large-1616-01/formal/updates.jsonl > "$attempt_root/r45_update_before.json"

set +e
/usr/bin/time -f 'elapsed_seconds=%e max_rss_kib=%M' -o "$attempt_root/time.txt" \
  nice -n 19 taskset -c "$cpu" env CUDA_VISIBLE_DEVICES='' \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    PYTHONPATH="$repo_root:$run_root/inputs/source" \
    "$python_bin" -B -u "$attempt_root/rescore_pools.py" \
      --root "$repo_root" --inputs "$run_root/inputs" --dump "$run_root/b3-02-dump/results" \
      --fallback-list "$run_root/b3-src/fallback_stems.txt" --versions "${POOL_VERSIONS:-V36,V38,V35,V37}" \
      --output "$attempt_root/results" \
      > "$attempt_root/stdout.log" 2> "$attempt_root/stderr.log"
exit_code=$?
set -e
date -Is > "$attempt_root/ended.txt"
echo "$exit_code" > "$attempt_root/exit_code.txt"
tail -1 /mnt/mmdtraining/r45-large-1616-01/formal/updates.jsonl > "$attempt_root/r45_update_after.json"
exit "$exit_code"
