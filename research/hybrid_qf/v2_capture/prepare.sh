#!/bin/bash
set -eu
cd "$HOME/projects/mmd"
for pair in "$@"; do
 s=${pair%%:*}; full=${pair#*:}; stage=${full%%:*}; dirs=${full#*:}
 d="$PWD/runs/research/v2-train1400-${stage}-20261218a"
 for ((i=0; i<${#dirs}; i++)); do
  k=${dirs:i:1}
  awk '$1=="MemAvailable:" && $2<7340032{exit 75}' /proc/meminfo || exit 75
  py="$PWD/.r45-envs/ltdetr/bin/python"; [ "$k" != R ] || py="$PWD/.r45-envs/rfdetr-lowenc/bin/python"
  set +e
  /usr/bin/time -f "%U %S %e %M" -o "$d/cpu-$k.time" "$py" -Bu "$d/export.py" "$s" "$k" "$d" --cpu > "$d/cpu-$k.log" 2>&1
  rc=$?
  set -e
  printf "%s\n" "$rc" > "$d/cpu-$k.exit"
 done
done
