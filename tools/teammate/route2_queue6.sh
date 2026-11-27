#!/usr/bin/env bash
# Route 2 queue 6 (server, detached). Replaces queue 5's remaining steps; M1/M2 seed 1 are intentionally NOT queued.
# 1) wait for the already-running M2 seed 0 (never touched), score it, stage-A F1 replacement
# 2) X-IR (rgbir early fusion) and X-D (rgbdepth early fusion), seed 0, same recipe as E1/RGBDT (batch 8, workers 4, 60 ep, 1024)
# 3) single-model score, F1 slot replacement (a1024) and independent 13th-member add, with E1-RGB / RGBDT-seed1 controls
# Fixed 1400/600 split, no Test1000, no retries: a failed step is logged and the rest continues only where it does not depend on it.
cd /root/autodl-tmp/mmd || exit 1
PY=/root/miniconda3/bin/python
export PYTHON=$PY BATCH=8 EPOCHS=60 IMGSZ=1024 PYTHONPATH=/root/autodl-tmp/mmd
Q=runs/route2_queue6; mkdir -p "$Q"
st() { echo "$(date +%T) $*" >> "$Q/status.log"; }
B=runs/val/route2/route2-e1-rgb-b8-w4-1024
CAND=runs/route2_f1/candidates
M1=route2-m1s0-irbranch-b8-w4; M2=route2-m2s0-irgate-b8-w4
XIR=route2-xir-s0-rgbir-b8-w4; XD=route2-xd-s0-rgbdepth-b8-w4
E1=route2-e1-rgb-b8-w4; RGBDT1=route2-e1s1-rgbdt-b8-w4

score() {
  local name=$1
  [ -f "runs/val/route2/$name-1024/score.json" ] && { st "score exists $name"; return 0; }
  "$PY" -B -u make_results_zip.py --model "runs/rgbdt/$name/weights/best.pt:1024" --val-list .e02-split/multimodal_val_30.txt \
    --dataset datasets/Train2000 --baseline-results "$B" --output "runs/val/route2/$name-1024" > "$Q/score-$name.stdout.log" 2> "$Q/score-$name.stderr.log"
  st "SCORE $name exit=$?"
}
collect() {
  local name=$1
  [ -f "$CAND/$name.json.gz" ] && { st "candidates exist $name"; return 0; }
  CUDA_VISIBLE_DEVICES=0 "$PY" -B -u tools/teammate/route2_f1_collect.py --run "runs/rgbdt/$name" --output "$CAND" --imgsz 1024 > "$Q/collect-$name.stdout.log" 2> "$Q/collect-$name.stderr.log"
  st "COLLECT $name exit=$?"
}
replace() {  # replace <outdir> <case>...
  local out=$1; shift; local args=()
  for c in "$@"; do args+=(--case "$c"); done
  CUDA_VISIBLE_DEVICES= "$PY" -B -u tools/teammate/route2_f1_replace.py score --output "runs/route2_f1/$out" "${args[@]}" > "$Q/$out.stdout.log" 2> "$Q/$out.stderr.log"
  st "F1 REPLACE $out exit=$?"
}
train() {  # train <name> <modality> [extra]; seed stays at the train_bt.py default 0, like E1 and RGBDT seed 0
  local name=$1 mod=$2 d; shift 2
  d=runs/rgbdt/$name
  bash tools/teammate/run_train.sh start "$mod" "$name" --workers 4 --seed 0 "$@" > "$Q/$name.launch.log" 2>&1 || { st "LAUNCH FAIL $name"; return 1; }
  (nohup bash -c "while [ ! -f $d/exit_code.txt ]; do nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader; sleep 5; done" > "$d/gpu_samples.csv" 2>/dev/null &)
  st "START $name ($mod seed 0)"
  until [ -f "$d/exit_code.txt" ]; do sleep 60; done
  local code; code=$(cat "$d/exit_code.txt"); st "END $name exit=$code"; return "$code"
}

st "queue6 start; waiting for $M2"
until [ -f "runs/rgbdt/$M2/exit_code.txt" ]; do sleep 30; done
st "M2 exit=$(cat runs/rgbdt/$M2/exit_code.txt)"
[ "$(cat runs/rgbdt/$M2/exit_code.txt)" = 0 ] && score $M2

# Stage A: M1/M2 seed 0 against the controls
for c in $E1 $RGBDT1 $M1 $M2; do [ "$(cat runs/rgbdt/$c/exit_code.txt 2>/dev/null)" = 0 ] && collect $c; done
replace f1_m_stageA F1-M1s0:a1024:$M1 F1-M2s0:a1024:$M2 F1-E1rgbs0-ctl:a1024:$E1 F1-RGBDTs1-ctl:a1024:$RGBDT1

# Input-level fusion controls
train $XIR rgbir && score $XIR
train $XD rgbdepth && score $XD
for c in $XIR $XD; do [ "$(cat runs/rgbdt/$c/exit_code.txt 2>/dev/null)" = 0 ] && collect $c; done
replace f1_x_stage F1-XIR-rep:a1024:$XIR F1-XD-rep:a1024:$XD F1-XIR-add:ADD:$XIR F1-XD-add:ADD:$XD \
  F1-M1-add:ADD:$M1 F1-M2-add:ADD:$M2 F1-E1rgb-add-ctl:ADD:$E1 F1-RGBDTs1-add-ctl:ADD:$RGBDT1 \
  F1-E1rgbs0-ctl:a1024:$E1 F1-RGBDTs1-ctl:a1024:$RGBDT1
st "queue6 finished"; echo 0 > "$Q/exit_code.txt"
