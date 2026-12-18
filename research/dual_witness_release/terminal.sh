#!/bin/bash
set -u
d="$(realpath "$(dirname "$0")")"
c="/sys/fs/cgroup$(awk -F: '$1==0 {print $3}' /proc/self/cgroup)"
{
    date -Is
    printf 'service_result=%s\nexit_code=%s\nexit_status=%s\ninvocation=%s\n' "$SERVICE_RESULT" "$EXIT_CODE" "$EXIT_STATUS" "$INVOCATION_ID"
    for f in cpu.stat cpu.max memory.peak memory.max memory.swap.max memory.events io.stat; do
        echo "[$f]"
        if test -r "$c/$f"; then cat "$c/$f"; else echo 'not delegated'; fi
    done
    du -sb "$d"
} >"$d/service.tmp"
mv -n "$d/service.tmp" "$d/service.receipt"
