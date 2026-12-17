#!/bin/bash
set -eu
d="$(dirname "$0")"
c="/sys/fs/cgroup$(awk -F: '$1==0 {print $3}' /proc/self/cgroup)"
{
    date -Is
    printf 'source=%s\nservice_result=%s\nexit_code=%s\nexit_status=%s\ninvocation=%s\n' "$(cat "$d/source")" "$SERVICE_RESULT" "$EXIT_CODE" "$EXIT_STATUS" "$INVOCATION_ID"
    for f in cpu.stat cpu.max memory.peak memory.max memory.swap.max memory.events io.stat; do
        echo "[$f]"
        if test -r "$c/$f"; then cat "$c/$f"; else echo 'not delegated'; fi
    done
    grep '^Cpus_allowed_list:' /proc/self/status
    du -sb "$d"
} >"$d/service.receipt"
