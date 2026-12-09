#!/usr/bin/env bash
# ECDet-X formal 50e launcher (tx). Modes: verify (identity checks only, launches nothing) | admission | fresh | resume.
# NOT started automatically: every mode needs explicit user authorization.
# Verifies the executing scripts, pinned source/patch, config+includes, official
# weights and the passed admission receipts before any GPU process exists.
set -Eeuo pipefail

ROOT=/home/luqie/projects/mmd/runs/research/ecdet_x_migration_20261209
SCRIPTS="$ROOT/formal-scripts-07"
PYTHON=/home/luqie/projects/mmd/.r45-envs/ltdetr/bin/python
SOURCE_ROOT="$ROOT/source-guarded-04/ecdetseg"
PATCH_RECEIPT="$ROOT/source-guarded-04/prepare_source_receipt.json"
CONFIG="$ROOT/config-overlay-03/ecdet/ecdet_x_tx_1024_mmd_formal.yml"
OVERLAY_RECEIPT="$ROOT/config-overlay-03/overlay_receipt.json"
WEIGHTS="$ROOT/ecdet_x_o3652coco.pth"
ADMISSION_RECEIPT="$ROOT/gpu-admission-root-final04/admission_receipt.json"
WEIGHTS_SHA=be9c77cd4def8aadd0cc679944ba57412f363de2d44f7c6b900289e61316314c

MODE=${1:?mode: verify|admission|fresh|resume}
RUN_ID=${2:?fresh run id, e.g. formal-final-20261209a}
[[ "$MODE" =~ ^(verify|admission|fresh|resume)$ ]] || { echo "bad mode" >&2; exit 2; }
[[ "$RUN_ID" =~ ^[a-zA-Z0-9._-]+$ ]] || { echo "bad run id" >&2; exit 2; }
OUT="$ROOT/$RUN_ID"
JOB="$ROOT/$RUN_ID-job"
if [[ "$MODE" != resume ]]; then
  [[ ! -e "$OUT" && ! -e "$JOB" ]] || { echo "refusing to reuse $RUN_ID" >&2; exit 2; }
fi
# resume: arg3 = checkpoint file name inside the run dir (default last.pth); arg4 = optional
# bounded-admission batch cap (only for the restore-entry admission with admission_last.pth).
RESUME_NAME=${3:-last.pth}
[[ "$MODE" != resume || "$RESUME_NAME" =~ ^[a-zA-Z0-9._-]+\.pth$ ]] || { echo "bad checkpoint name" >&2; exit 2; }
[[ "$MODE" != resume || -f "$OUT/$RESUME_NAME" ]] || { echo "resume needs $OUT/$RESUME_NAME" >&2; exit 3; }
if [[ "$MODE" == resume && -n "${4:-}" && "$RESUME_NAME" != admission_last.pth ]]; then
  echo "bounded batch cap is only allowed with admission_last.pth" >&2; exit 2; fi

# ---- identity verification (no GPU) ----
( cd "$SCRIPTS" && sha256sum -c SHA256SUMS >/dev/null ) || { echo "script SHA mismatch" >&2; exit 4; }
"$PYTHON" -B - "$OVERLAY_RECEIPT" "$CONFIG" "$ADMISSION_RECEIPT" "$WEIGHTS" "$WEIGHTS_SHA" "$ROOT" <<'PY'
import hashlib, json, sys
from pathlib import Path
overlay, config, admission, weights, wsha, root = sys.argv[1:7]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
ov = json.load(open(overlay)); cfg_root = Path(ov["config_root"])
assert ov["status"] == "passed"
for rel, expected in ov["files_sha256"].items():
    assert sha(cfg_root / rel) == expected, f"include/config drift: {rel}"
assert sha(config) == ov["files_sha256"]["ecdet/ecdet_x_tx_1024_mmd_formal.yml"]
assert sha(weights) == wsha and Path(weights).stat().st_size == 200357826, "weights"
adm = json.load(open(admission))
assert adm["status"] == "passed" and adm["amp_dtype"] == "bfloat16", "BF16 admission receipt"
assert adm["resume_replay"]["paired_replay_state_and_rng_within_tolerance"] is True
assert adm["config_sha256"] == sha(config), "config differs from the admitted one"
assert adm["weight_sha256"] == wsha
print("identity ok")
PY

if [[ "$MODE" == verify ]]; then echo "verify only: nothing launched"; exit 0; fi
mkdir -m 700 -p "$JOB"
ARGS=(--source-root "$SOURCE_ROOT" --source-patch-receipt "$PATCH_RECEIPT" --config "$CONFIG"
      --pretrained-checkpoint "$WEIGHTS" --output-dir "$OUT" --repo-root /home/luqie/projects/mmd
      --amp-dtype bfloat16)
case "$MODE" in
  admission) ARGS+=(--admission-stop-after-batches "${3:?batches, e.g. 12}") ;;
  resume)    ARGS+=(--resume "$OUT/$RESUME_NAME")
             [[ -z "${4:-}" ]] || ARGS+=(--admission-stop-after-batches "$4") ;;
esac

# stdout/stderr go straight to files; exit code is persisted for retrieval.
UNIT="mmd-ecdet-$RUN_ID-$MODE"
RUNNER="$JOB/run_$MODE.sh"
cat >"$RUNNER" <<EOF
#!/usr/bin/env bash
set +e
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cd "$SCRIPTS"
"$PYTHON" -B train_formal.py ${ARGS[@]@Q} >>"$JOB/stdout_$MODE.log" 2>>"$JOB/stderr_$MODE.log"
code=\$?
printf '%s\n' "\$code" >"$JOB/exit_code_$MODE.tmp" && mv "$JOB/exit_code_$MODE.tmp" "$JOB/exit_code_$MODE.txt"
exit \$code
EOF
chmod 700 "$RUNNER"
LIMITS=()
[[ "$MODE" != admission && -z "${4:-}" ]] || LIMITS=(-p RuntimeMaxSec=300)   # hard wall-clock cap for bounded admission
systemd-run --user --unit="$UNIT" "${LIMITS[@]}" --description="ECDet-X formal $MODE $RUN_ID" \
  -p Nice=10 -p IOSchedulingClass=best-effort -p IOSchedulingPriority=7 \
  -p MemoryHigh=9G -p MemoryMax=10G -p MemorySwapMax=0 -p KillMode=control-group \
  /bin/bash "$RUNNER"
printf 'launched unit=%s\nlogs=%s\nexit_code_file=%s\n' "$UNIT" "$JOB" "$JOB/exit_code_$MODE.txt"
