#!/usr/bin/env bash
# D-FINE post-training chain (server, detached). Waits for run_s1 to finish, then:
#   1) collect H600 candidates from last.pth EMA (pre-registered primary) and best_stg2.pth (secondary), GPU, one pass each
#   2) historical F1 controlled ADD (with E1 RGB control), CPU
#   3) strong baseline (F1 + RT-1400 NMS .70 w4) increment, with and without class-aware NMS on the D-FINE view, CPU
# Fixed 1400/600 holdout, no Test1000, no retries; a failed step is logged and later steps that depend on it are skipped.
cd /root/autodl-tmp/mmd || exit 1
PY=/root/miniconda3/bin/python
DPY=/root/autodl-tmp/dfine_work/venv/bin/python
R=/root/autodl-tmp/dfine_work/run_s1
CFG=/root/autodl-tmp/dfine_work/D-FINE/configs/dfine/custom/dfine_s_route2.yml
CAND=runs/route2_f1/candidates
Q=runs/route2_dfine_post_s1; mkdir -p "$Q"
st() { echo "$(date +%T) $*" >> "$Q/status.log"; }
st "waiting for $R/exit_code"
until [ -f "$R/exit_code" ]; do sleep 30; done
code=$(cat "$R/exit_code"); st "training exit=$code"
[ "$code" = 0 ] || { st "training failed; chain stopped"; echo 1 > "$Q/exit_code"; exit 1; }

collect() {  # collect <name> <checkpoint>
  local name=$1 ckpt=$2
  [ -f "$ckpt" ] || { st "SKIP $name (missing $ckpt)"; return 1; }
  PYTHONPATH=/root/autodl-tmp/mmd:/root/autodl-tmp/dfine_work/D-FINE CUDA_VISIBLE_DEVICES=0 \
    "$DPY" -B -u tools/teammate/dfine_collect.py --config "$CFG" --checkpoint "$ckpt" --name "$name" --output "$CAND" \
    --device cuda:0 > "$Q/collect-$name.stdout.log" 2> "$Q/collect-$name.stderr.log"
  local c=$?; st "COLLECT $name exit=$c"; return $c
}
P=route2-dfine-s1-last; S=route2-dfine-s1-bestAP
collect $P $R/out/last.pth; okP=$?
best=$(ls $R/out/best_stg2.pth 2>/dev/null || ls $R/out/best_stg1.pth 2>/dev/null)
[ -n "$best" ] && { collect $S "$best"; okS=$?; } || okS=1

export PYTHONPATH=/root/autodl-tmp/mmd:/root/autodl-tmp/mmd/tools/teammate CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=2
E1=route2-e1-rgb-b8-w4
if [ "$okP" = 0 ]; then
  nice -n 5 $PY -B -u tools/teammate/route2_f1_replace.py score --output runs/route2_f1/f1_dfine_s1_last \
    --case F1-DFINE-last-add:ADD:$P --case F1-E1rgb-add-ctl:ADD:$E1 > "$Q/f1_dfine_s1_last.stdout.log" 2> "$Q/f1_dfine_s1_last.stderr.log"
  st "F1 ADD last exit=$?"
  nice -n 5 $PY -B -u tools/teammate/route2_baseline_replace.py --output runs/route2_f1/strong_dfine_s1_last \
    --new $P --new $P:nms > "$Q/strong_dfine_s1_last.stdout.log" 2> "$Q/strong_dfine_s1_last.stderr.log"
  st "STRONG BASELINE last exit=$?"
fi
if [ "$okS" = 0 ]; then
  nice -n 5 $PY -B -u tools/teammate/route2_f1_replace.py score --output runs/route2_f1/f1_dfine_s1_best \
    --case F1-DFINE-best-add:ADD:$S > "$Q/f1_dfine_s1_best.stdout.log" 2> "$Q/f1_dfine_s1_best.stderr.log"
  st "F1 ADD best exit=$?"
  nice -n 5 $PY -B -u tools/teammate/route2_baseline_replace.py --output runs/route2_f1/strong_dfine_s1_best \
    --new $S --new $S:nms > "$Q/strong_dfine_s1_best.stdout.log" 2> "$Q/strong_dfine_s1_best.stderr.log"
  st "STRONG BASELINE best exit=$?"
fi
st "chain finished"; echo 0 > "$Q/exit_code"
