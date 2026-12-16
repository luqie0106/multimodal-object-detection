#!/bin/bash
set -eu
d="$(dirname "$0")"
c="/sys/fs/cgroup$(awk -F: '$1==0 {print $3}' /proc/self/cgroup)"
{
 date -Is
 printf 'service_result=%s\nexit_code=%s\nexit_status=%s\n' "$SERVICE_RESULT" "$EXIT_CODE" "$EXIT_STATUS"
 for f in cpu.stat cpu.max cpuset.cpus.effective memory.peak memory.max memory.swap.max io.stat; do
   printf '[%s]\n' "$f"
   if test -r "$c/$f"; then cat "$c/$f"; else printf 'not delegated\n'; fi
 done
 grep '^Cpus_allowed_list:' /proc/self/status
 du -sb "$d"
} >"$d/service.receipt"
