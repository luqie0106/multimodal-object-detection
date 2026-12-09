#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/home/luqie/projects/mmd/runs/research/ecdet_x_migration_20261209
SCRIPT_DIR="$ROOT/agent-scripts-02"
JOB_DIR="$ROOT/tx-cpu-load-04"
SOURCE="$ROOT/source/EdgeCrafter-d8752b75c9beaecfcdd0e5cd207bae3b6946ae23/ecdetseg"
SOURCE_ARCHIVE="$ROOT/EdgeCrafter-d8752b75.zip"
STAGED_WEIGHT="$ROOT/ecdet_x_o3652coco.wap-relay.part"
CANONICAL_WEIGHT="$ROOT/ecdet_x_o3652coco.pth"
PATCHED_ROOT="$ROOT/source-guarded-03"
CONFIG_ROOT="$ROOT/config-overlay-03"
CPU_RECEIPT="$JOB_DIR/cpu-load/receipt.json"
EXPECTED_BYTES=200357826
EXPECTED_SHA256=be9c77cd4def8aadd0cc679944ba57412f363de2d44f7c6b900289e61316314c
PYTHON=/home/luqie/projects/mmd/.r45-envs/ltdetr/bin/python

if [[ -e "$JOB_DIR" ]]; then
  printf 'Refusing to overwrite existing CPU load stage: %s\n' "$JOB_DIR" >&2
  exit 2
fi
mkdir -m 700 "$JOB_DIR"
exec >"$JOB_DIR/stdout.log" 2>"$JOB_DIR/stderr.log"

finish() {
  code=$?
  trap - EXIT
  printf '%s\n' "$code" >"$JOB_DIR/exit_code.tmp"
  mv "$JOB_DIR/exit_code.tmp" "$JOB_DIR/exit_code.txt"
  exit "$code"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

mem_available_kib=$(/usr/bin/awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
swap_used_kib=$(/usr/bin/awk '/^SwapTotal:/ {total=$2} /^SwapFree:/ {free=$2} END {print total-free}' /proc/meminfo)
psi_avg10=$(/usr/bin/awk '/^some / {for (i=2;i<=NF;i++) if ($i ~ /^avg10=/) {split($i,a,"="); print a[2]}}' /proc/pressure/memory)
if (( mem_available_kib < 8 * 1024 * 1024 )); then
  printf 'MemAvailable below 8 GiB: %s KiB\n' "$mem_available_kib" >&2
  exit 31
fi
if (( swap_used_kib > 2 * 1024 * 1024 )); then
  printf 'Swap use above 2 GiB: %s KiB\n' "$swap_used_kib" >&2
  exit 32
fi
if /usr/bin/awk -v v="$psi_avg10" 'BEGIN {exit !(v > 5.0)}'; then
  printf 'Memory PSI avg10 above 5: %s\n' "$psi_avg10" >&2
  exit 33
fi

actual_bytes=$(/usr/bin/stat -c '%s' "$STAGED_WEIGHT")
actual_sha=$(/usr/bin/sha256sum "$STAGED_WEIGHT" | /usr/bin/awk '{print $1}')
if [[ "$actual_bytes" != "$EXPECTED_BYTES" || "$actual_sha" != "$EXPECTED_SHA256" ]]; then
  printf 'TX staged checkpoint failed size/SHA: bytes=%s sha256=%s\n' "$actual_bytes" "$actual_sha" >&2
  exit 34
fi
if [[ -e "$CANONICAL_WEIGHT" ]]; then
  canonical_bytes=$(/usr/bin/stat -c '%s' "$CANONICAL_WEIGHT")
  canonical_sha=$(/usr/bin/sha256sum "$CANONICAL_WEIGHT" | /usr/bin/awk '{print $1}')
  if [[ "$canonical_bytes" != "$EXPECTED_BYTES" || "$canonical_sha" != "$EXPECTED_SHA256" ]]; then
    printf 'Canonical checkpoint exists but has a different identity.\n' >&2
    exit 35
  fi
else
  /usr/bin/ln -T "$STAGED_WEIGHT" "$CANONICAL_WEIGHT"
fi

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

if [[ -f "$PATCHED_ROOT/prepare_source_receipt.json" ]]; then
  "$PYTHON" -c 'import json,sys; assert json.load(open(sys.argv[1]))["status"] == "passed"' \
    "$PATCHED_ROOT/prepare_source_receipt.json"
else
  "$PYTHON" -B "$SCRIPT_DIR/prepare_patched_source.py" \
    --source-root "$SOURCE" --source-archive "$SOURCE_ARCHIVE" \
    --output-root "$PATCHED_ROOT"
fi
if [[ -f "$CONFIG_ROOT/overlay_receipt.json" ]]; then
  "$PYTHON" -c 'import json,sys; assert json.load(open(sys.argv[1]))["status"] == "passed"' \
    "$CONFIG_ROOT/overlay_receipt.json"
else
  "$PYTHON" -B "$SCRIPT_DIR/prepare_config_overlay.py" \
    --source-root "$SOURCE" --output-root "$CONFIG_ROOT"
fi
"$PYTHON" -B "$SCRIPT_DIR/load_pretrained_cpu.py" \
  --source-root "$PATCHED_ROOT/ecdetseg" \
  --source-patch-receipt "$PATCHED_ROOT/prepare_source_receipt.json" \
  --config "$CONFIG_ROOT/ecdet/ecdet_x_tx_1024_mmd_formal.yml" \
  --checkpoint "$CANONICAL_WEIGHT" --output "$CPU_RECEIPT"

printf 'source_sha=verified\nconfig_overlay=verified\ncpu_load_receipt=%s\n' "$CPU_RECEIPT"
