#!/usr/bin/env bash
# D-FINE view weight 4 = the weight the captain froze for RT-DETR; ONE pre-registered point, not a search. CPU only, low priority,
# runs after the E4/X-IR chain so it never competes with training or export. Class-aware NMS .70 on the D-FINE view, weight 4,
# fixed 1400/600 holdout, no Test1000. Uses whichever D-FINE candidate caches exist.
cd /root/autodl-tmp/mmd || exit 1
Q=runs/route2_dfine_weight; mkdir -p "$Q"
st() { echo "$(date +%T) $*" >> "$Q/status.log"; }
st "waiting for runs/route2_e4_strong/exit_code"
t=$(date +%s)
until [ -f runs/route2_e4_strong/exit_code ] || [ $(( $(date +%s)-t )) -ge 28800 ]; do sleep 60; done
args=()
for n in route2-dfine-s0-last route2-dfine-s0-bestAP route2-dfine-s1-last route2-dfine-s1-bestAP; do
  [ -f runs/route2_f1/candidates/$n.json.gz ] && args+=(--new "$n:nms")
done
[ "${#args[@]}" -gt 0 ] || { st "no D-FINE candidates found"; echo 1 > "$Q/exit_code"; exit 1; }
export PYTHONPATH=/root/autodl-tmp/mmd:/root/autodl-tmp/mmd/tools/teammate CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=2
nice -n 10 /root/miniconda3/bin/python -B -u tools/teammate/route2_baseline_replace.py --output runs/route2_f1/strong_dfine_w4 --new-weight 4 "${args[@]}" \
  > "$Q/strong_dfine_w4.stdout.log" 2> "$Q/strong_dfine_w4.stderr.log"
st "STRONG BASELINE dfine w4 exit=$?"
st "chain finished"; echo 0 > "$Q/exit_code"
