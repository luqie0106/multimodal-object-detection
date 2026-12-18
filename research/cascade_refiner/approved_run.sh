#!/usr/bin/env bash
# This file is a prepared payload, not an approval or a live queue entry.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1
repo="$(realpath -- "${1:?TX repo}")"
out="$(realpath -- "${2:?new output directory}")"
source_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$repo"
test "$(find "$out" -mindepth 1 -maxdepth 1 -print -quit)" = ''
test "${CAS_R_SCOPE:-}" = "AUTHORIZED:CAS-R:B700-only"
test "${CAS_R_APPROVAL:-}" = "Sentinel_3a1a8dbe55508191952ff3fd1884036c" 
test "${CAS_R_BUDGET_SHA:-}" = "$(sha256sum "$source_dir/PROTOCOL.md" | cut -d' ' -f1)"
export PYTHONPATH="$repo"
producer="$repo/.r45-envs/ltdetr/bin/python"
scorer="$repo/runs/ops/r45-production-20261207/prodenv/bin/python"
driver="$source_dir/run.py"
cap_disk() { test "$(du -sb -- "$out" | cut -f1)" -lt 1073741824; }
export CUDA_VISIBLE_DEVICES=
"$scorer" "$driver" prepare --root "$repo" --out "$out"
cap_disk
(
    flock -n 9
    read -r begin _ </proc/uptime
    lock_receipt() {
       read -r end _ </proc/uptime
       awk -v b="$begin" -v e="$end" 'BEGIN {printf "%.2f\n",e-b}' >"$out/gpu-lock-seconds.txt"
    }
    trap lock_receipt EXIT
    "$scorer" - "$out" <<'PY'
from pathlib import Path
import json, sys, time
p=Path(sys.argv[1])
a=json.loads((p/'bank-a.json').read_text())
with (p/'decision.json').open('x') as f:
    json.dump(dict(approved=True,scope='CAS-R:B700-only',a_bank_sha256=a['output_sha'],gpu_deadline=time.monotonic()+1800), f)
PY
    export CUDA_VISIBLE_DEVICES=0
    cmd=( "$producer" "$driver" train --root "$repo" --out "$out" --approval "$out/decision.json" )
    # One shared timeout across fit + export, not a renewed cap per child.
    timeout -s TERM -k 2s 1792 bash -euc '"$0" "$@"; exec "$0" "$1" export "${@:3}"' "${cmd[@]}"
) 9<>"$repo/runs/ops/mmd-next-stage-20261209.gpu.lock"
cap_disk
"$scorer" "$driver" score --root "$repo" --out "$out"
cap_disk
