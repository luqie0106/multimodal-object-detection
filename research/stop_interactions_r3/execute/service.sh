#!/bin/bash
set -euo pipefail
d="$(dirname "$0")"
py="$PWD/runs/ops/r45-production-20261207/prodenv/bin/python"
c="/sys/fs/cgroup$(awk -F: '$1==0 {print $3}' /proc/self/cgroup)"
export T0="$("$py" -B -c 'import time;print(time.monotonic())')"
{
    date -Is
    echo "source $FROZEN_SHA"
    systemctl --user show mmd-rf2-hx-r3-20261216a-idrepair.service -p ActiveState -p SubState -p MainPID -p InvocationID -p AllowedCPUs -p CPUAffinity -p Nice -p IOSchedulingClass -p MemoryMax -p MemorySwapMax -p RuntimeMaxUSec -p LimitCPU -p StandardOutput -p Environment
    grep '^Cpus_allowed_list:' /proc/self/status
    cat "$c"/{cpu.max,memory.max,memory.swap.max}
} > "$d/launch.txt"
test "$(cat "$c/memory.max")" = 3221225472
test "$(cat "$c/memory.swap.max")" = 0
test "$(awk '/^Cpus_allowed_list:/{print $2}' /proc/self/status)" = 6
test "$(df --output=avail -B1 "$d" | tail -1)" -gt 900000000
test -z "$CUDA_VISIBLE_DEVICES"
test ! -e "$d/joint-sealed.pkl"
for stage in prepare_decode prepare_score; do
    spent=$(awk '$1=="usage_usec"{print int($2/1000000)+1}' "$c/cpu.stat")
    limit=$((692-spent))
    echo "$stage start $(date -Is); CPU cgroup ceiling remaining $limit"
    test "$limit" -gt 0
    (ulimit -t "$limit"; exec "$py" -Bu "$d/$stage.py")
    test "$(du -sb "$d" | cut -f1)" -lt 849961375
done
