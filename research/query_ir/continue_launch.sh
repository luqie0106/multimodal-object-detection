#!/usr/bin/env bash
# Small serial workload launcher: each stage owns separate logs and exit status.
set -uo pipefail
code=${1:?code root}
out=${2:?output root}
entry=${3:?phase2 or diagnose}
shift 3
repo=/home/luqie/projects/mmd
mkdir -p "$out/launcher-logs"
export PYTHONPATH="$code:$repo" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
stage_out=$out
if [[ "$entry" == diagnose ]]; then stage_out=$out/work; fi
log=$out/launcher-logs/$entry
[[ ! -e "$log.exit_code.txt" ]] || exit 73
"$repo/.r45-envs/ltdetr/bin/python" -B -u "$code/research/query_ir/$entry.py" --root "$repo" --out "$stage_out" "$@" \
  > "$log.stdout.log" 2> "$log.stderr.log"
rc=$?
printf '%s\n' "$rc" > "$log.exit_code.txt"
exit "$rc"
