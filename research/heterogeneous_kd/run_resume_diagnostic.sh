#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/home/luqie/projects/mmd
BASE="$ROOT/runs/ops/heterogeneous-kd-20261209/native-admission-08"
SOURCE="$BASE/source"
RUN="$BASE/attempt-08-diagnostic-02"
LAUNCHER="$BASE/launcher-02"
LOCK="$ROOT/runs/ops/mmd-next-stage-20261209.gpu.lock"
CHECKPOINT="$ROOT/runs/ops/heterogeneous-kd-20261209/native-admission-07/attempt-07/kd-resume-step1.pth"
PRIOR_RECEIPT="$ROOT/runs/ops/heterogeneous-kd-20261209/native-admission-07/attempt-07/receipt.json"
LT_CACHE="$ROOT/runs/ops/heterogeneous-kd-20261209/shared-view2/LT/lt_train2_responses.npz"
C4_CACHE="$ROOT/runs/ops/heterogeneous-kd-20261209/shared-view2/C4/c4_train2_responses.npz"
CANONICAL_VIEW="$ROOT/runs/ops/heterogeneous-kd-20261209/shared-view2/canonical_rgb_uint8.npy"
LT_SHA=6006c74753ae3b63c3d8b26910396366bb6e7c213ce78955d5f79c87e3ced68f
C4_SHA=391d9edfa201c21b4a70d0512b05066c2ae9553d2980167ddd2895bf9733d70c
CANONICAL_SHA=b07399b5de407ba7edec44ef31949e5151d6e785205ae0bda779bc5cbbc21f1c

if [[ ! -f "$SOURCE/resume_diagnostic.py" || -e "$RUN" ]]; then
  echo "Missing staged diagnostic or attempt-08 already exists." >&2
  exit 2
fi
mkdir -p "$LAUNCHER"
exec >"$LAUNCHER/stdout.log" 2>"$LAUNCHER/stderr.log"
finish() {
  rc=$?
  trap - EXIT
  printf '%s\n' "$rc" >"$LAUNCHER/exit_code.tmp"
  mv "$LAUNCHER/exit_code.tmp" "$LAUNCHER/exit_code.txt"
  exit "$rc"
}
trap finish EXIT

exec 9>"$LOCK"
/usr/bin/flock -n 9 || { echo "shared GPU lock busy"; exit 75; }

python3 - "$RUN" <<'PY'
import json, pathlib, subprocess, sys
out=pathlib.Path(sys.argv[1]).parent; out.mkdir(parents=True,exist_ok=True)
mem=pathlib.Path('/proc/meminfo').read_text().splitlines()
avail=int(next(x for x in mem if x.startswith('MemAvailable:')).split()[1])
swap=int(next(x for x in mem if x.startswith('SwapFree:')).split()[1])
psi=pathlib.Path('/proc/pressure/memory').read_text().splitlines()
some=next(x for x in psi if x.startswith('some '))
avg10=float(next(y.split('=')[1] for y in some.split() if y.startswith('avg10=')))
gpu=subprocess.run(['nvidia-smi','--query-gpu=name,memory.used,memory.total,utilization.gpu','--format=csv,noheader'],text=True,capture_output=True,check=True).stdout.strip()
apps=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,capture_output=True,check=True).stdout.strip()
record={'mem_available_kib':avail,'swap_free_kib':swap,'memory_psi':psi,'gpu':gpu,'compute_apps':apps}
out.mkdir(parents=True,exist_ok=True)
(out/'resource_preflight-diagnostic-02.json').write_text(json.dumps(record,indent=2)+'\n')
if avail<6*1024*1024 or avg10>1.0 or apps:
    raise SystemExit('resource gate failed: '+json.dumps(record))
PY

export PYTHONPATH="$ROOT"
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$ROOT/.r45-envs/ltdetr/bin/python" -u "$SOURCE/resume_diagnostic.py" \
  --run "$RUN" --response "$SOURCE/response.py" \
  --checkpoint "$CHECKPOINT" --prior-receipt "$PRIOR_RECEIPT" \
  --lt-cache "$LT_CACHE" --lt-sha "$LT_SHA" \
  --c4-cache "$C4_CACHE" --c4-sha "$C4_SHA" \
  --canonical-view "$CANONICAL_VIEW" --canonical-sha "$CANONICAL_SHA" \
  --max-gpu-seconds 20
rc=$?
printf '%s\n' "$rc" >"$RUN/exit_code.txt"
printf 'run=%s\nexit_code=%s\n' "$RUN" "$rc"
exit "$rc"
