#!/usr/bin/env bash
# D-FINE higher-resolution candidate export (server, detached, INFERENCE ONLY, no training).
# Waits for the seed-1 post chain to finish so the healthy training/scoring is never disturbed, then exports the pre-registered
# checkpoint (last.pth, EMA) of both seeds at 800 and 960 (D-FINE-S was trained with multi-scale 480..800 around 640; 960 is
# outside that range and is reported as such), then scores the increment on the F1+RT-1400 strong baseline with class-aware
# NMS .70 on the D-FINE view, weight 1 (same pre-registered treatment as 640). Fixed 1400/600 holdout, no Test1000.
cd /root/autodl-tmp/mmd || exit 1
DPY=/root/autodl-tmp/dfine_work/venv/bin/python
PY=/root/miniconda3/bin/python
CFG=/root/autodl-tmp/dfine_work/D-FINE/configs/dfine/custom/dfine_s_route2.yml
CAND=runs/route2_f1/candidates
Q=runs/route2_dfine_hr; mkdir -p "$Q"
st() { echo "$(date +%T) $*" >> "$Q/status.log"; }
st "waiting for runs/route2_dfine_post_s1/exit_code"
until [ -f runs/route2_dfine_post_s1/exit_code ]; do sleep 30; done
st "seed-1 chain finished"
new=()
for seed in 0 1; do
  ck=/root/autodl-tmp/dfine_work/run_s$seed/out/last.pth
  [ "$seed" = 0 ] && ck=/root/autodl-tmp/dfine_work/run_s0/out/last.pth
  for size in 800 960; do
    name=route2-dfine-s${seed}-last-${size}
    PYTHONPATH=/root/autodl-tmp/mmd:/root/autodl-tmp/dfine_work/D-FINE CUDA_VISIBLE_DEVICES=0 \
      "$DPY" -B -u tools/teammate/dfine_collect_hr.py --config "$CFG" --checkpoint "$ck" --name "$name" --output "$CAND" \
      --size "$size" --device cuda:0 > "$Q/collect-$name.stdout.log" 2> "$Q/collect-$name.stderr.log"
    c=$?; st "COLLECT $name exit=$c"
    [ "$c" = 0 ] && new+=(--new "$name:nms")
  done
done
[ "${#new[@]}" -gt 0 ] || { st "nothing collected"; echo 1 > "$Q/exit_code"; exit 1; }
export PYTHONPATH=/root/autodl-tmp/mmd:/root/autodl-tmp/mmd/tools/teammate CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=2
nice -n 10 $PY -B -u tools/teammate/route2_baseline_replace.py --output runs/route2_f1/strong_dfine_hr "${new[@]}" \
  > "$Q/strong_dfine_hr.stdout.log" 2> "$Q/strong_dfine_hr.stderr.log"
st "STRONG BASELINE hr exit=$?"
st "chain finished"; echo 0 > "$Q/exit_code"
