#!/usr/bin/env bash
# Route 2 queue 7 (server, detached). Replaces queue 6 after X-IR; order: X-IR read-out -> IR-only (seeds 0,1) -> X-D (last, optional).
# Fixed 1400/600 split, batch 8, workers 4, 60 epochs, 1024, no Test1000, no retries.
# IR-only = ordinary 3-channel YOLO11s fine-tune on datasets/Train2000_ir (visible -> infrared symlink, same labels, same split lists),
# so every recipe detail equals E1 RGB; only the pixels differ. HSV augmentation stays at the default, as in E1.
cd /root/autodl-tmp/mmd || exit 1
PY=/root/miniconda3/bin/python
export PYTHON=$PY BATCH=8 EPOCHS=60 IMGSZ=1024 PYTHONPATH=/root/autodl-tmp/mmd
Q=runs/route2_queue7; mkdir -p "$Q"
st() { echo "$(date +%T) $*" >> "$Q/status.log"; }
B=runs/val/route2/route2-e1-rgb-b8-w4-1024
CAND=runs/route2_f1/candidates
XIR=route2-xir-s0-rgbir-b8-w4; XD=route2-xd-s0-rgbdepth-b8-w4
IR0=route2-iro-s0-ir-b8-w4; IR1=route2-iro-s1-ir-b8-w4
E1=route2-e1-rgb-b8-w4; E1S1=route2-e1s1-rgb-b8-w4; RGBDT1=route2-e1s1-rgbdt-b8-w4
IRDS=datasets/Train2000_ir

score() {  # score <name> [dataset]
  local name=$1 ds=${2:-datasets/Train2000}
  [ -f "runs/val/route2/$name-1024/score.json" ] && { st "score exists $name"; return 0; }
  "$PY" -B -u make_results_zip.py --model "runs/rgbdt/$name/weights/best.pt:1024" --val-list .e02-split/multimodal_val_30.txt \
    --dataset "$ds" --baseline-results "$B" --output "runs/val/route2/$name-1024" > "$Q/score-$name.stdout.log" 2> "$Q/score-$name.stderr.log"
  st "SCORE $name exit=$?"
}
collect() {  # collect <name> [dataset]
  local name=$1 ds=${2:-datasets/Train2000}
  [ -f "$CAND/$name.json.gz" ] && { st "candidates exist $name"; return 0; }
  CUDA_VISIBLE_DEVICES=0 "$PY" -B -u tools/teammate/route2_f1_collect.py --run "runs/rgbdt/$name" --dataset "$ds" --output "$CAND" --imgsz 1024 > "$Q/collect-$name.stdout.log" 2> "$Q/collect-$name.stderr.log"
  st "COLLECT $name exit=$?"
}
replace() {  # replace <outdir> <case>...
  local out=$1; shift; local args=()
  for c in "$@"; do args+=(--case "$c"); done
  CUDA_VISIBLE_DEVICES= "$PY" -B -u tools/teammate/route2_f1_replace.py score --output "runs/route2_f1/$out" "${args[@]}" > "$Q/$out.stdout.log" 2> "$Q/$out.stderr.log"
  st "F1 REPLACE $out exit=$?"
}
train() {  # train <name> <modality> <seed> <dataset> [extra]
  local name=$1 mod=$2 seed=$3 ds=$4 d; shift 4
  d=runs/rgbdt/$name
  DATASET=$ds bash tools/teammate/run_train.sh start "$mod" "$name" --workers 4 --seed "$seed" "$@" > "$Q/$name.launch.log" 2>&1 || { st "LAUNCH FAIL $name"; return 1; }
  (nohup bash -c "while [ ! -f $d/exit_code.txt ]; do nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader; sleep 5; done" > "$d/gpu_samples.csv" 2>/dev/null &)
  st "START $name ($mod seed $seed dataset $ds)"
  until [ -f "$d/exit_code.txt" ]; do sleep 60; done
  local code; code=$(cat "$d/exit_code.txt"); st "END $name exit=$code"; return "$code"
}

st "queue7 start; waiting for $XIR"
until [ -f "runs/rgbdt/$XIR/exit_code.txt" ]; do sleep 30; done
st "X-IR exit=$(cat runs/rgbdt/$XIR/exit_code.txt)"

# 1) IR-only smoke first: a data/path problem should surface in a minute, before X-IR scoring delays it.
DATASET=$IRDS bash tools/teammate/run_train.sh start rgb route2-iro-smoke --workers 4 --smoke > "$Q/iro-smoke.launch.log" 2>&1
until [ -f runs/rgbdt/route2-iro-smoke/exit_code.txt ]; do sleep 10; done
smoke=$(cat runs/rgbdt/route2-iro-smoke/exit_code.txt); st "IR-only smoke exit=$smoke"

# 2) X-IR read-out
if [ "$(cat runs/rgbdt/$XIR/exit_code.txt)" = 0 ]; then
  score $XIR
  for c in $E1 $RGBDT1 $XIR; do collect $c; done
  replace f1_xir F1-XIR-rep:a1024:$XIR F1-XIR-add:ADD:$XIR F1-E1rgbs0-ctl:a1024:$E1 F1-RGBDTs1-ctl:a1024:$RGBDT1 \
    F1-E1rgb-add-ctl:ADD:$E1 F1-RGBDTs1-add-ctl:ADD:$RGBDT1
fi

# 3) IR-only seeds 0 and 1 (skipped if the smoke failed)
if [ "$smoke" = 0 ]; then
  train $IR0 rgb 0 $IRDS && { score $IR0 $IRDS; collect $IR0 $IRDS; }
  train $IR1 rgb 1 $IRDS && { score $IR1 $IRDS; collect $IR1 $IRDS; }
  collect $E1S1
  replace f1_iro F1-IRO-s0-add:ADD:$IR0 F1-IRO-s1-add:ADD:$IR1 F1-E1rgb-add-ctl:ADD:$E1 F1-E1rgbs1-add-ctl:ADD:$E1S1
else
  st "IR-only skipped: smoke failed"
fi

# 4) X-D last (optional): kill this shell by PID to skip it
train $XD rgbdepth 0 datasets/Train2000 && { score $XD; collect $XD; \
  replace f1_xd F1-XD-rep:a1024:$XD F1-XD-add:ADD:$XD F1-E1rgbs0-ctl:a1024:$E1 F1-E1rgb-add-ctl:ADD:$E1; }
st "queue7 finished"; echo 0 > "$Q/exit_code.txt"
