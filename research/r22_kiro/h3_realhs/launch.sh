#!/bin/bash
set -euo pipefail
umask 077
cd "$HOME/projects/mmd"
d="$PWD/runs/production/r22-r-h3-realhs-20261215"
export H3P_SOURCE="$1" PYTHONPATH="$d/source:$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec >>"$d/run.log" 2>&1
exec 9>"$d/runner.lock"
flock -n 9
[[ ! -s "$d/complete.json" ]] || exit 78
cg="/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)"
usage(){ awk '/^usage_usec /{print $2}' "$cg/cpu.stat"; }
receipt(){
    { date -Is; echo "exit $1"; echo "wall_seconds $2"; echo "core_usec $3"
      cat "$cg/cpu.stat"
      for k in memory.peak memory.swap.peak memory.events; do echo "$k"; cat "$cg/$k"; done
    }
}
cp="$PWD/runs/ops/r45-production-20261207/prodenv/bin/python"
gp="$PWD/.r45-envs/ltdetr/bin/python"
cpu_phase(){
  phase=$1
  local t c x cap n
  cap=592
  shopt -s nullglob
  for p in "$d"/anchor-*.start "$d"/finish-*.start; do
    [[ -s "$p.exit" ]] || exit 78
    n=$(awk '/^core_usec /{print int($2/1000000)+2}' "$p.exit")
    cap=$((cap-n))
  done
  if [[ "$phase" == anchor && "$cap" -gt 545 ]];then cap=545;fi
  ((cap>0)) || exit 75
  t=$(date +%s); c=$(usage); x="$d/$phase-$t.start"
  { date -Is; echo "cpu_cap $cap"; echo "source $H3P_SOURCE"; sha256sum "$d/source/h3_realhs/"{PROTOCOL.md,pack.py,export.py,prod_contract.py,launch.sh}; } >"$x"
  code=0
  ( ulimit -t "$cap"; export CUDA_VISIBLE_DEVICES=''; exec /usr/bin/time -v -o "$x.time" timeout -k 2 600 "$cp" -Bu "$d/source/h3_realhs/pack.py" "$phase" ) || code=$?
  receipt "$code" "$(($(date +%s)-t))" "$(($(usage)-c))" > "$x.exit"
  return "$code"
}
gpu_phase(){
  local t c code
  exec 8<>"$PWD/runs/ops/mmd-next-stage-20261209.gpu.lock"
  flock -n 8 || { echo 'GPU lock is held';exit 75; }
  [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || { echo 'GPU occupied';exit 75; }
  [[ ! -f "$d/export.start" ]] || exit 78
  t=$(date +%s); c=$(usage)
  date -Is >"$d/export.start";code=0
  /usr/bin/time -v -o "$d/export.time" timeout -k 2 "${H3P_GPU_TIMEOUT:-473}" "$gp" -Bu "$d/source/h3_realhs/export.py" || code=$?
  receipt "$code" "$(($(date +%s)-t))" "$(($(usage)-c))" >"$d/export.exit"
  return "$code"
}
[[ -s "$d/anchor_admission.json" ]] || cpu_phase anchor
[[ -s "$d/XFinal-test-edge.pt" ]] || (gpu_phase)
cpu_phase finish
