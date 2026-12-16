#!/bin/bash
set -euo pipefail
d="$(dirname "$0")"
python="$PWD/.r45-envs/ltdetr/bin/python"
score="$PWD/runs/ops/r45-production-20261207/prodenv/bin/python"
c="/sys/fs/cgroup$(awk -F: '$1==0 {print $3}' /proc/self/cgroup)"
test "$(cat "$c/memory.max")" = 10737418240
test "$(cat "$c/memory.swap.max")" = 0
test "$(df --output=avail -B1 "$d" | tail -1)" -gt 10737418240
test ! -e "$d/train"
{
  date -Is
  systemctl --user show mmd-ecdet-dense-a700-20261216a-idleorder.service -p ActiveState -p SubState \
       -p InvocationID -p MainPID -p CPUQuotaPerSecUSec -p MemoryMax -p MemorySwapMax -p RuntimeMaxUSec -p Environment
  grep '^Cpus_allowed_list:' /proc/self/status
  cat "$c"/{cpu.max,memory.max,memory.swap.max}
} >"$d/launch.txt"
# Enforce whole-unit CPU and disk ceilings including workers and both stages.
# Four-core quota means 4 CPU-s per second; stop at least 40s CPU early.
mainpid=$$
monitor() {
  while sleep 1; do
    millis=$(awk '$1=="usage_usec"{print int($2/1000)}' "$c/cpu.stat")
    bytes=$(du -s -B1 "$d" | cut -f1)
    if (( millis > 17938000 || bytes > 8538742528 )); then
      printf 'Guard stop CPU ms=%s allocated disk B=%s\n' "$millis" "$bytes" >>"$d/budget.stop"
      kill -TERM "$mainpid"
      return
    fi
  done
}
monitor &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
# Native F_A formal entry acquires the shared GPU lock internally, prior to CUDA.
"$python" -Bu "$d/dense_train.py"
# The child has exited and released its GPU lock. CPU scoring stays FIFO-serial.
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    BLIS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 taskset -c 6 "$score" -Bu "$d/dense_score.py"
