#!/usr/bin/env bash
# One bounded native DEIM + KD engineering admission on TX, under the shared GPU lease.
set -Eeuo pipefail
ROOT=/home/luqie/projects/mmd
BASE="$ROOT/runs/ops/heterogeneous-kd-20261209/native-admission-06"
SCRIPT="$BASE/source/native_admission.py"
RESPONSE="$BASE/source/response.py"
LT_CACHE=${LT_SHARED_VIEW_CACHE:?set exact LT shared-view2 NPZ}
LT_SHA=${LT_SHARED_VIEW_SHA:?set exact LT shared-view2 SHA}
C4_CACHE=${C4_SHARED_VIEW_CACHE:?set exact C4 shared-view2 NPZ}
C4_SHA=${C4_SHARED_VIEW_SHA:?set exact C4 shared-view2 SHA}
CANONICAL_VIEW=${CANONICAL_RGB_UINT8_PATH:?set exact shared-view2 RGB array}
CANONICAL_SHA=${CANONICAL_RGB_UINT8_SHA:?set exact shared-view2 RGB array SHA}
RUN="$BASE/attempt-06"
LOCK="$ROOT/runs/ops/mmd-next-stage-20261209.gpu.lock"

if [[ ! -d "$BASE/source" || -e "$RUN" ]]; then
  printf 'Missing staged source or attempt already exists.\n' >&2
  exit 2
fi
mkdir -p "$BASE/launcher"
exec >"$BASE/launcher/stdout.log" 2>"$BASE/launcher/stderr.log"
finish() {
  rc=$?
  trap - EXIT
  printf '%s\n' "$rc" >"$BASE/launcher/exit_code.tmp"
  mv "$BASE/launcher/exit_code.tmp" "$BASE/launcher/exit_code.txt"
  exit "$rc"
}
trap finish EXIT
exec 9>"$LOCK"
/usr/bin/flock -n 9 || { printf 'shared GPU lock busy\n' >&2; exit 75; }

python3 - "$RUN" <<'PY'
import json, pathlib, subprocess, sys
out = pathlib.Path(sys.argv[1])
mem = pathlib.Path('/proc/meminfo').read_text().splitlines()
avail = int(next(x for x in mem if x.startswith('MemAvailable:')).split()[1])
swap = int(next(x for x in mem if x.startswith('SwapFree:')).split()[1])
psi = pathlib.Path('/proc/pressure/memory').read_text().splitlines()
some = next(x for x in psi if x.startswith('some '))
avg10 = float(next(y.split('=')[1] for y in some.split() if y.startswith('avg10=')))
gpu = subprocess.run(['nvidia-smi','--query-gpu=name,memory.used,memory.total,utilization.gpu','--format=csv,noheader'],text=True,capture_output=True,check=True).stdout.strip()
apps = subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,capture_output=True,check=True).stdout.strip()
rec={'mem_available_kib':avail,'swap_free_kib':swap,'memory_psi':psi,'gpu':gpu,'compute_apps':apps}
out.parent.mkdir(parents=True,exist_ok=True)
(out.parent/'resource_preflight.json').write_text(json.dumps(rec,indent=2)+'\n')
if avail < 6*1024*1024 or avg10 > 1.0 or apps:
    raise SystemExit('resource gate failed: '+json.dumps(rec))
PY

export PYTHONPATH="$ROOT"
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$ROOT/.r45-envs/ltdetr/bin/python" -u "$SCRIPT" \
  --run "$RUN" --response "$RESPONSE" \
  --lt-cache "$LT_CACHE" --lt-sha "$LT_SHA" \
  --c4-cache "$C4_CACHE" --c4-sha "$C4_SHA" \
  --canonical-view "$CANONICAL_VIEW" --canonical-sha "$CANONICAL_SHA" --max-gpu-seconds 60
rc=$?
printf '%s\n' "$rc" >"$RUN/exit_code.txt"
printf 'run=%s\nexit_code=%s\n' "$RUN" "$rc"
exit "$rc"
