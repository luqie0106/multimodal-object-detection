#!/bin/bash
set -eu
umask 077
cd "$HOME/projects/mmd"
d="$PWD/runs/research/r22-r-h2-20261215"
export H2_SOURCE="$1" PYTHONPATH="$d/source:$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
exec >>"$d/run.log" 2>&1
exec 9>"$d/runner.lock"
flock -n 9
[[ ! -e "$d/export.start" && ! -e "$d/result.json" ]] || exit 78
cgroup="/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)"
usage(){ awk '/^usage_usec /{print $2}' "$cgroup/cpu.stat"; }
receipt(){
    { date -Is; echo "exit $1"; echo "wall_seconds $2"; echo "core_usec $3"
      cat "$cgroup/cpu.stat"
      for k in memory.peak memory.swap.peak memory.events; do echo "$k"; cat "$cgroup/$k"; done
    }
}
p="$PWD/.r45-envs/ltdetr/bin/python"
(
  # Existing shared GPU lock; acquire without waiting and refuse an external active compute job.
  exec 8<>"$PWD/runs/ops/mmd-next-stage-20261209.gpu.lock"
  flock -n 8 || { echo "GPU lock is held"; exit 75; }
  nvidia-smi --query-gpu=index,name --format=csv,noheader
  [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || { echo "GPU is occupied"; exit 75; }
  t=$(date +%s); c=$(usage)
  { date -Is; echo "$H2_SOURCE"; sha256sum "$d"/source/h2/{contract.py,PROTOCOL.md,export.py,score.py,launch.sh}; } > "$d/export.start"
  set +e
  /usr/bin/time -v -o "$d/export.time" timeout -k 2 296 "$p" -Bu "$d/source/h2/export.py"
  code=$?
  receipt "$code" "$(($(date +%s)-t))" "$(($(usage)-c))" > "$d/export.exit"
  exit "$code"
)
[[ -s "$d/XFinal-H-edge.pt" && -s "$d/export.json" ]] || exit 78
export CUDA_VISIBLE_DEVICES=''
p="$PWD/runs/ops/r45-production-20261207/prodenv/bin/python"
t=$(date +%s); c=$(usage)
date -Is > "$d/score.start"
set +e
( ulimit -t 175; exec /usr/bin/time -v -o "$d/score.time" timeout -k 2 240 taskset -c 0 "$p" -Bu "$d/source/h2/score.py" )
code=$?
receipt "$code" "$(($(date +%s)-t))" "$(($(usage)-c))" > "$d/score.exit"
exit "$code"
