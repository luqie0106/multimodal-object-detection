#!/bin/bash
# Usage on TX: bash .../cpu.sh [GPU queue's PID]. No polling, no access to GPU.
set -euo pipefail
cd "$HOME/projects/mmd"
d=$PWD/runs/research/r20-lgf-20261215a
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
py=$PWD/runs/ops/r45-production-20261207/prodenv/bin/python
if [[ -n ${1:-} ]]; then
 python3 - "$1" <<'PY'
import os,select,sys
try: fd=os.pidfd_open(int(sys.argv[1]))
except ProcessLookupError: pass
else:
 q=select.poll();q.register(fd,select.POLLIN);q.poll()
PY
fi
exec >>"$d/cpu.log" 2>&1
trap 'rc=$?; echo "$(date -Is) $rc" >> "$d/cpu-exits"; exit "$rc"' EXIT
[[ ! -e $d/active && -s $d/R/single.json && -s $d/D/single.json ]] || { echo 'waiting for valid detector endpoints';exit 77; }
start=$(date +%s)
# Count failed attempts too. Charge the entire D1–D3 process including bootstrap, not just fit.
shopt -s nullglob
remaining=$(awk '/User time \(seconds\)|System time \(seconds\)/{s+=$NF}END{print int(21600-s-60)}' "$d"/cpu-*.time /dev/null)
[[ "$remaining" -gt 0 ]]
status(){ if [[ -s $d/results/lgf.json ]];then python3 -c "import json; print(json.load(open('$d/results/lgf.json'))['status'])";fi; }
case "$(status)" in
 G-C_passed) ;;
 stop_*|request_production_approval) exit 0;;
 *) echo "$(date -Is) D1-D3 start"; (ulimit -t "$remaining" && /usr/bin/time -v -o "$d/cpu-$start.time" "$py" -Bu "$d/src/run.py") || exit "$?";;
esac
if [[ $(status) == G-C_passed ]];then
  echo "$(date -Is) fixed-pool replay"
  spent=$(awk '{s+=$1}END{print s+0}' "$d"/pool-cost.tsv 2>/dev/null) || spent=0
  ((spent<5395))
  t=$(date +%s);rc=0
  /usr/bin/time -v -o "$d/pool-$t.time" timeout -k 3s $((5395-spent))s "$py" -Bu "$d/src/pool.py" || rc=$?
  echo "$(($(date +%s)-t+1)) $rc" >>"$d/pool-cost.tsv";exit "$rc"
fi
