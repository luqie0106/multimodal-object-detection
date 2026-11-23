#!/usr/bin/env bash
# E5 scale sweep: run make_results_zip.py on ONE existing checkpoint at several imgsz values, nothing else varies.
# Usage: BASELINE_RESULTS=<dir with results.zip + score.json> tools/teammate/e05_scale_sweep.sh <best.pt> <out-dir>
# BASELINE_RESULTS is required and never defaulted: use a Route 2 output (e.g. the E1 1024 holdout directory),
# never a Route 1 artifact.
# Env: PYTHON (python), DATASET (<repo>/datasets/Train2000), VAL_LIST (<repo>/.e02-split/multimodal_val_30.txt),
#      SCALES ("1024 1152 1280 1536"), DEVICE (0)
# Scoring is entirely make_results_zip.py's (--val-list/--dataset/--baseline-results); this script only changes :IMGSZ.
# Per scale it writes <out-dir>/imgsz_N/ (results.zip, score.json, comparison.json) and, under <out-dir>/logs/,
# imgsz_N.stdout.log, imgsz_N.stderr.log, imgsz_N.exit_code and (if nvidia-smi exists) imgsz_N.vram_peak_mib.
# vram_peak_mib is WHOLE-GPU memory.used sampled every 2 s, so it also counts any other job on that card.
# A failing scale (e.g. OOM at 1536) is recorded and the next one still runs; no retries. Exit code is the worst one.
# To survive SSH disconnects: nohup bash tools/teammate/e05_scale_sweep.sh ... > sweep.launch.log 2>&1 &
# Then summarize: python tools/teammate/summarize_scales.py <out-dir>
set -u
root="$(cd "$(dirname "$0")/../.." && pwd)"
PYTHON="${PYTHON:-python}"
DATASET="${DATASET:-$root/datasets/Train2000}"
VAL_LIST="${VAL_LIST:-$root/.e02-split/multimodal_val_30.txt}"
SCALES="${SCALES:-1024 1152 1280 1536}"
DEVICE="${DEVICE:-0}"
BASELINE_RESULTS="${BASELINE_RESULTS:?set BASELINE_RESULTS to the holdout baseline directory}"
ckpt="${1:?checkpoint required}"
out="${2:?output directory required}"

[ -f "$ckpt" ] || { echo "missing checkpoint: $ckpt" >&2; exit 1; }
for s in $SCALES; do
  [ -e "$out/imgsz_$s" ] && { echo "refusing to overwrite $out/imgsz_$s" >&2; exit 1; }
done
mkdir -p "$out/logs"

worst=0
for s in $SCALES; do
  log="$out/logs/imgsz_$s"
  echo "scale=$s stdout=$log.stdout.log stderr=$log.stderr.log"
  poller=""
  if [ "$DEVICE" -ge 0 ] 2>/dev/null && command -v nvidia-smi >/dev/null 2>&1; then
    ( while :; do nvidia-smi -i "$DEVICE" --query-gpu=memory.used --format=csv,noheader,nounits; sleep 2; done ) \
      > "$log.vram_samples" 2>/dev/null &
    poller=$!
  fi
  "$PYTHON" -B -u "$root/make_results_zip.py" --model "$ckpt:$s" --val-list "$VAL_LIST" --dataset "$DATASET" \
    --baseline-results "$BASELINE_RESULTS" --output "$out/imgsz_$s" --device "$DEVICE" \
    > "$log.stdout.log" 2> "$log.stderr.log"
  code=$?
  if [ -n "$poller" ]; then
    kill "$poller" 2>/dev/null; wait "$poller" 2>/dev/null
    sort -n "$log.vram_samples" | tail -1 > "$log.vram_peak_mib"; rm -f "$log.vram_samples"
  fi
  echo "$code" > "$log.exit_code"
  echo "scale=$s exit_code=$code"
  [ "$code" -gt "$worst" ] && worst="$code"
done
echo "$worst" > "$out/logs/sweep_exit_code.txt"
echo "sweep_exit_code=$worst"
exit "$worst"
