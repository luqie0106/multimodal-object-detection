#!/usr/bin/env bash
# Stream the frozen H600 stage-quality receipt under a small CPU-only limit.
set -u
ROOT=/home/luqie/projects/mmd
RUN="$ROOT/runs/research/heterogeneous-kd-20261209/pool-denominator-01"
PY="$ROOT/runs/ops/r45-production-20261207/prodenv/bin/python"
SCRIPT="$RUN/source/audit_pool_denominators.py"
OUT="$RUN/pool_denominator_audit.json"
if [[ -e "$OUT" || ! -s "$SCRIPT" ]]; then
  printf 'refusing to overwrite or missing source\n' >&2
  exit 73
fi
"$PY" -B "$SCRIPT" --out "$OUT" > "$RUN/stdout.log" 2> "$RUN/stderr.log"
rc=$?
printf '%s\n' "$rc" > "$RUN/exit_code.txt"
printf '{"exit_code":%s,"report":"%s"}\n' "$rc" "$OUT"
exit "$rc"
