#!/usr/bin/env bash
# CPU-only check (server, detached, low priority): do the single-model signals of E4 / E2 balanced sampling and of the IR-using
# models carry into the strong baseline F1 + RT-DETR-1400? Added as one extra view, class-aware NMS .70, weight 1 (pre-registered,
# same treatment as D-FINE), with the matching plain-RGB controls of the same seeds. Starts only after the D-FINE HR chain ended,
# so it never competes with training/export. Fixed 1400/600 holdout, no Test1000.
cd /root/autodl-tmp/mmd || exit 1
Q=runs/route2_e4_strong; mkdir -p "$Q"
st() { echo "$(date +%T) $*" >> "$Q/status.log"; }
st "waiting for runs/route2_dfine_hr/exit_code"
t=$(date +%s)
until [ -f runs/route2_dfine_hr/exit_code ] || [ $(( $(date +%s)-t )) -ge 21600 ]; do sleep 60; done
st "starting"
export PYTHONPATH=/root/autodl-tmp/mmd:/root/autodl-tmp/mmd/tools/teammate CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=2
nice -n 10 /root/miniconda3/bin/python -B -u tools/teammate/route2_baseline_replace.py --output runs/route2_f1/strong_e4_xir \
  --new route2-e1-rgb-b8-w4:nms --new route2-e1s1-rgb-b8-w4:nms \
  --new route2-e4-bal-rgb-b8-w4:nms --new route2-e4s1-bal-rgb-b8-w4:nms --new route2-e2s1-rfs010-rgb-b8-w4:nms \
  --new route2-xir-s0-rgbir-b8-w4:nms --new route2-m2s0-irgate-b8-w4:nms --new route2-iro-s0-ir-b8-w4:nms \
  > "$Q/strong_e4_xir.stdout.log" 2> "$Q/strong_e4_xir.stderr.log"
st "STRONG BASELINE e4/xir exit=$?"
st "chain finished"; echo 0 > "$Q/exit_code"
