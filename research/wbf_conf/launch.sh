#!/usr/bin/env bash
set -euo pipefail
# Tianxuan CPU-only WBF conf study. Start inside: systemd-run --user -p MemoryMax=3G ...
# Env: ATTEMPT (required, unique), VERSIONS, TYPES, GRID ("tau:cut,..."), CPU, EXTRA (extra run_conf.py args).
repo=/home/luqie/projects/mmd
run="$repo/runs/ops/wbf-conf-20261207"
att="$run/${ATTEMPT:?ATTEMPT required}"
if [[ -e "$att" ]]; then echo "refusing to overwrite $att" >&2; exit 64; fi
mkdir -p "$att"
date -Is > "$att/started.txt"
git -C "$repo" rev-parse HEAD > "$att/repository_commit.txt"
sha256sum "$run/src/run_conf.py" "$run/src/wbf_conf_core.py" > "$att/source_sha256.txt"
env | grep -E '^(ATTEMPT|VERSIONS|TYPES|GRID|CPU|EXTRA)=' > "$att/params.txt" || true
tail -1 /mnt/mmdtraining/r45-large-1616-01/formal/updates.jsonl | cut -c1-60 > "$att/r45_update_before.json"
set +e
nice -n 19 ionice -c3 taskset -c "${CPU:-5}" env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  PYTHONPATH="$repo:$run/src:$repo/runs/ops/spatial-edge-20261207/inputs/source" \
  "$repo/.r45-envs/ltdetr/bin/python" -B -u "$run/src/run_conf.py" --root "$repo" --versions "${VERSIONS:-V36,V38,V35,V37}" \
  --types "${TYPES:-avg,max_lib,max_raw,box_and_model_avg,absent_model_aware_avg,arith_mean,w_mean}" \
  --grid "${GRID:-0.001:0.001}" ${EXTRA:-} --output "$att/out" > "$att/stdout.log" 2> "$att/stderr.log"
code=$?
set -e
date -Is > "$att/ended.txt"; echo "$code" > "$att/exit_code.txt"
tail -1 /mnt/mmdtraining/r45-large-1616-01/formal/updates.jsonl | cut -c1-60 > "$att/r45_update_after.json"
exit "$code"
