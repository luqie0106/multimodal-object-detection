#!/usr/bin/env bash
# Route 2 round-4 GPU queue (server, detached). NOT started automatically: the user decides whether and which stages to launch.
# Usage:  bash tools/teammate/route2_round4_queue.sh <stage> [<stage> ...]     stages run in the given order, one at a time
#   iro2   IR-only YOLO11s seed 2 (same recipe as seeds 0/1; tests whether the IR consistency signal survives a new source model)
#   e4bal  D-FINE-S seed 0 on the E4 class-balanced train json (only the train json differs from the seed-0 run)
#   e1s2   YOLO11s RGB seed 2 (paired control of iro2: same recipe, RGB pixels)
#   l8     D-FINE-L (B4, COCO-pretrained), batch 8, lr scaled by 8/32, 60 epochs, original train json
#   l1024  D-FINE-L 1024 input, batch 2, lr scaled 2/32, multi-scale 768-1280 (base_size 1024), 60 epochs
#   long   D-FINE-S seed 0, 93 epochs / stop_epoch 81 = same number of training samples as e4bal (60 x 2158 rows ~ 93 x 1400); official custom-S uses 220/200
# Every stage: stdout/stderr go straight to log files, the exit code is persisted, no retries, fixed 1400/600 split, no Test1000.
# CPU post-processing is run niced with OMP_NUM_THREADS=2 so it never competes with training.
cd /root/autodl-tmp/mmd || exit 1
PY=/root/miniconda3/bin/python
DPY=/root/autodl-tmp/dfine_work/venv/bin/python
DW=/root/autodl-tmp/dfine_work
CAND=runs/route2_f1/candidates
Q=runs/route2_round4; mkdir -p "$Q"
st() { echo "$(date +%T) $*" >> "$Q/status.log"; }
RT1280_SHA=45cb40628d7c4d5240ab46d76907087f1494a3855090882ead43c680d3fbe928

dfine_stage() {  # dfine_stage <tag> <config-name> <seed> [coco weights file]
  local tag=$1 cfgname=$2 seed=$3 W=${4:-dfine_s_coco.pth} SZ=${5:-640} R=$DW/run_$1
  local CFG=$DW/D-FINE/configs/dfine/custom/$cfgname
  [ -f "$CFG" ] || { st "MISSING $CFG"; return 1; }
  [ -e "$R" ] && { st "REFUSE: $R exists"; return 1; }
  mkdir -p "$R"; cp "$CFG" "$R/config_used.yml"; sha256sum "$DW/$W" > "$R/weights_sha256.txt"
  st "START dfine $tag"
  ( cd $DW/D-FINE && CUDA_VISIBLE_DEVICES=0 "$DPY" -B -u train.py -c "configs/dfine/custom/$cfgname" --use-amp --seed=$seed \
      -t ../$W --output-dir "$R/out" > "$R/stdout.log" 2> "$R/stderr.log"; echo $? > "$R/exit_code" )
  local code; code=$(cat "$R/exit_code"); st "END dfine $tag exit=$code"; [ "$code" = 0 ] || return 1
  local name=route2-dfine-$tag
  for pair in "$name-last:$R/out/last.pth" "$name-bestAP:$R/out/best_stg2.pth"; do
    local n=${pair%%:*} ck=${pair#*:}
    [ -f "$ck" ] || { st "SKIP collect $n"; continue; }
    PYTHONPATH=/root/autodl-tmp/mmd:$DW/D-FINE CUDA_VISIBLE_DEVICES=0 "$DPY" -B -u tools/teammate/dfine_collect.py --config "$CFG" \
      --checkpoint "$ck" --name "$n" --output "$CAND" --size $SZ --device cuda:0 > "$Q/collect-$n.stdout.log" 2> "$Q/collect-$n.stderr.log"
    st "COLLECT $n exit=$?"
  done
  # env prefix, NOT export: an exported empty CUDA_VISIBLE_DEVICES leaked into later GPU stages (iro2/e1s2 failed 'CUDA is unavailable')
  local CPU="env PYTHONPATH=/root/autodl-tmp/mmd:/root/autodl-tmp/mmd/tools/teammate CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=2"
  nice -n 10 $CPU $PY -B -u tools/teammate/route2_baseline_replace.py --output runs/route2_f1/strong_$tag \
    --new $name-last:nms --new $name-bestAP:nms > "$Q/strong_$tag.stdout.log" 2> "$Q/strong_$tag.stderr.log"
  st "STRONG BASELINE $tag exit=$?"
  nice -n 10 $CPU $PY -B -u tools/teammate/route2_v07proxy.py --output runs/route2_v06/v07proxy_$tag --rt1280 runs/route2_v06/rt1280/candidates.json.gz \
    --rt1280-sha $RT1280_SHA --new $name-last:nms --new $name-bestAP:nms > "$Q/v07proxy_$tag.stdout.log" 2> "$Q/v07proxy_$tag.stderr.log"
  st "V07PROXY $tag exit=$?"
}

iro2_stage() {
  local name=route2-iro-s2-ir-b8-w4 d=runs/rgbdt/route2-iro-s2-ir-b8-w4 IRDS=datasets/Train2000_ir
  [ -e "$d" ] && { st "REFUSE: $d exists"; return 1; }
  export PYTHON=$PY BATCH=8 EPOCHS=60 IMGSZ=1024 PYTHONPATH=/root/autodl-tmp/mmd
  st "START iro2"
  DATASET=$IRDS bash tools/teammate/run_train.sh start rgb "$name" --workers 4 --seed 2 > "$Q/$name.launch.log" 2>&1 || { st "LAUNCH FAIL iro2"; return 1; }
  until [ -f "$d/exit_code.txt" ]; do sleep 60; done
  local code; code=$(cat "$d/exit_code.txt"); st "END iro2 exit=$code"; [ "$code" = 0 ] || return 1
  CUDA_VISIBLE_DEVICES=0 "$PY" -B -u tools/teammate/route2_f1_collect.py --run "$d" --dataset $IRDS --output "$CAND" --imgsz 1024 \
    > "$Q/collect-$name.stdout.log" 2> "$Q/collect-$name.stderr.log"
  st "COLLECT iro2 exit=$?"
}

e1s2_stage() {
  local name=route2-e1s2-rgb-b8-w4 d=runs/rgbdt/route2-e1s2-rgb-b8-w4
  [ -e "$d" ] && { st "REFUSE: $d exists"; return 1; }
  export PYTHON=$PY BATCH=8 EPOCHS=60 IMGSZ=1024 PYTHONPATH=/root/autodl-tmp/mmd
  st "START e1s2"
  DATASET=datasets/Train2000 bash tools/teammate/run_train.sh start rgb "$name" --workers 4 --seed 2 > "$Q/$name.launch.log" 2>&1 || { st "LAUNCH FAIL e1s2"; return 1; }
  until [ -f "$d/exit_code.txt" ]; do sleep 60; done
  local code; code=$(cat "$d/exit_code.txt"); st "END e1s2 exit=$code"; [ "$code" = 0 ] || return 1
  CUDA_VISIBLE_DEVICES=0 "$PY" -B -u tools/teammate/route2_f1_collect.py --run "$d" --dataset datasets/Train2000 --output "$CAND" --imgsz 1024     > "$Q/collect-$name.stdout.log" 2> "$Q/collect-$name.stderr.log"
  st "COLLECT e1s2 exit=$?"
}

for stage in "$@"; do
  case $stage in
    iro2) iro2_stage ;;
    e1s2) e1s2_stage ;;
    e4bal) dfine_stage e4bal_s0 dfine_s_route2_e4bal.yml 0 ;;
    l8) dfine_stage l8_s0 dfine_l_route2_b8.yml 0 dfine_l_coco.pth ;;
    l1024) dfine_stage l1024_b2_s0 dfine_l_r1024_b2.yml 0 dfine_l_coco.pth 1024 ;;
    long) dfine_stage long_s0 dfine_s_route2_long.yml 0 ;;
    *) st "unknown stage $stage" ;;
  esac
done
st "queue finished"; echo 0 > "$Q/exit_code"
