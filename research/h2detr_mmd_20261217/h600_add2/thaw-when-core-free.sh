#!/usr/bin/env bash
set -eu
s=mmd-h2-m-h600-add2-r1-20261218a.service
d=runs/research/astra-h2detr-h600-add2-20261218a
for i in $(seq 1 54); do
 systemctl --user is-active --quiet "$s" || exit 0
 if ! test -d /proc/726554 && awk '/^(MemAvailable:)/{exit !($2>6*1024*1024)}' /proc/meminfo &&     awk '/^some/{split($2,a,"=");exit !(a[2]<1)}' /proc/pressure/memory &&     awk '/^full/{split($2,a,"=");exit !(a[2]<1)}' /proc/pressure/io; then
  systemctl --user thaw "$s"
  (date -Is; systemctl --user show "$s" -p FreezerState -p MainPID -p CPUUsageNSec) > "$d/resource-resume.txt"
  exit 0
 fi
 sleep 8
done
date -Is > "$d/resource-wait-expired.txt"
exit 75
