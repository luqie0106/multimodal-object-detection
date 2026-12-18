#!/usr/bin/env bash
# One approved attempt: old model → shared B700 export → original CPU scoring.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=
repo="$(realpath -- "${1:?}")"
out="$(realpath -- "${2:?}")"
src="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
old="$repo/runs/research/cas-r-wbf-roi-20261218a"
cd "$repo"
test "$(find "$out" -mindepth 1 -maxdepth 1 -print -quit)" = ''
test "${CAS_R_SCOPE:-}" = "AUTHORIZED:CAS-R:B700-only"
test "${CAS_R_APPROVAL:-}" = "Sentinel_f786f6843a508191a51baeee4c774503"
test "${CAS_R_BUDGET_SHA:-}" = "$(sha256sum "$src/PROTOCOL.md" | cut -d' ' -f1)"
(
 cd "$old"
 sha256sum -c - <<'SHA'
e124c643c5254e3a8f68f591b468fa8063350e0caf8c46a54d9781218b87ac6a  complete.json
e2b17efa986f201b8a5ec472d96be7f75ccffe953a3e2c246ca249e9be044273  result/endpoints.pt
2fec05b143ab08e9423db40e28b8c5c4f9fcf1083e4a919d79f9ab50c5866551  result/train-admission.json
81a3c85b5709cc89a101642b25d2cd6ff3db34ad111082a6dd07068cfbbf4f62  result/fit.json
b8f4bbd6c68cf9eca5c39474c142fb4da4d2926c21de8b664bd0cf93c4665710  result/A-proposals.npz
SHA
 cp -- result/endpoints.pt result/fit.json "$out/"
)
export PYTHONPATH="$repo"
np="$repo/runs/ops/r45-production-20261207/prodenv/bin/python"
pt="$repo/.r45-envs/ltdetr/bin/python"
(
 flock -n 9
 read -r begin _ </proc/uptime
 lock_receipt() {
   read -r end _ </proc/uptime
   awk -v b="$begin" -v e="$end" 'BEGIN {printf "%.2f\n",e-b}' >"$out/gpu-lock-seconds.txt"
 }
 trap lock_receipt EXIT
 "$np" - "$out" <<'PY'
from pathlib import Path
import json, sys, time
with (Path(sys.argv[1])/'decision.json').open('x') as f:
    json.dump(dict(approved=True,scope='CAS-R:B700-only',gpu_deadline=time.monotonic()+180),f)
PY
 CUDA_VISIBLE_DEVICES=0 timeout -s TERM -k 2s 175 "$pt" "$src/run.py" export --root "$repo" --out "$out" --approval "$out/decision.json"
) 9<>"$repo/runs/ops/mmd-next-stage-20261209.gpu.lock"
"$np" "$src/run.py" score --root "$repo" --out "$out"
