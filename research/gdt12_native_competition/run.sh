#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$HOME/projects/mmd"
D="$PWD/runs/research/gdt12-native-competition-20261218a"
GUARD="$PWD/runs/ops/cpu-sidecar-guard-20261217a"
PY="$PWD/runs/ops/r45-production-20261207/prodenv/bin/python"
cd "$D/src"; sha256sum --quiet -c source.sha256; cd - >/dev/null
test "${CUDA_VISIBLE_DEVICES-x}" = ''
exec 7<>"$GUARD/replay-heavy.lock"
/usr/bin/flock -n 7 || exit 75
test ! -e "$D/started"
date --iso-8601=seconds > "$D/started"
trap 'rc=$?; printf "%s\n" "$rc" > "$D/exit_code.txt"; date --iso-8601=seconds > "$D/finished"; exit "$rc"' EXIT
run() {
 local mode="$1" budget="$2"
 (
  ulimit -t "$budget"; ulimit -f 150000
  /usr/bin/time -o "$D/$mode.resource" -f '%U %S %e %M %x' "$PY" -Bu "$D/src/replay.py" "$mode" "$D/out"
 )
}
run seal 180
left="$(awk '{n=580-int($1+$2+1); print n}' "$D/seal.resource")"
test "$left" -gt 0
run score "$left"
test -s "$D/out/result.json"
