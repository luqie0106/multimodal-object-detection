#!/usr/bin/env bash
set -Eeuo pipefail

# Pull the official release directly on the user's existing WAP VPS. This
# script is run by a bounded transient user systemd unit and writes one fresh
# attempt directory. No project data or credentials are copied to the VPS.
ROOT=/tmp/mmd-ecdet-x-20261209
ATTEMPT=${1:?pass a fresh per-attempt log directory}
OFFICIAL_URL=https://github.com/capsule2077/edgecrafter/releases/download/edgecrafterv1_o365/ecdet_x_o3652coco.pth
EXPECTED_BYTES=200357826
EXPECTED_SHA256=be9c77cd4def8aadd0cc679944ba57412f363de2d44f7c6b900289e61316314c
PART="$ROOT/ecdet_x_o3652coco.pth.part"
FINAL="$ROOT/ecdet_x_o3652coco.pth"
LOCK="$ROOT/.weight-download.lock"

if [[ ! -d "$ROOT" || -e "$ATTEMPT" ]]; then
  printf 'ROOT must exist and ATTEMPT must be fresh.\n' >&2
  exit 2
fi
mkdir -m 700 "$ATTEMPT"
exec >"$ATTEMPT/stdout.log" 2>"$ATTEMPT/stderr.log"

finish() {
  result=$?
  trap - EXIT
  printf '%s\n' "$result" >"$ATTEMPT/exit_code.tmp"
  mv "$ATTEMPT/exit_code.tmp" "$ATTEMPT/exit_code.txt"
  exit "$result"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

exec 9>"$LOCK"
if ! /usr/bin/flock -n 9; then
  printf 'Another WAP transfer holds the asset lock.\n' >&2
  exit 21
fi

if [[ -f "$FINAL" ]]; then
  actual_bytes=$(/usr/bin/stat -c '%s' "$FINAL")
  actual_sha=$(/usr/bin/sha256sum "$FINAL" | /usr/bin/awk '{print $1}')
  if [[ "$actual_bytes" == "$EXPECTED_BYTES" && "$actual_sha" == "$EXPECTED_SHA256" ]]; then
    printf 'status=already_verified\nsize_bytes=%s\nsha256=%s\n' "$actual_bytes" "$actual_sha"
    exit 0
  fi
  printf 'Existing final checkpoint does not match the official asset contract.\n' >&2
  exit 22
fi

resume_bytes=0
if [[ -e "$PART" ]]; then
  resume_bytes=$(/usr/bin/stat -c '%s' "$PART")
  if (( resume_bytes == EXPECTED_BYTES )); then
    actual_sha=$(/usr/bin/sha256sum "$PART" | /usr/bin/awk '{print $1}')
    if [[ "$actual_sha" == "$EXPECTED_SHA256" ]]; then
      mv "$PART" "$FINAL"
      printf 'status=recovered_complete_partial\nsize_bytes=%s\nsha256=%s\n' "$resume_bytes" "$actual_sha"
      exit 0
    fi
    printf 'Complete-sized partial has unexpected SHA-256: %s\n' "$actual_sha" >&2
    exit 23
  elif (( resume_bytes > EXPECTED_BYTES )); then
    printf 'Partial exceeds expected size: %s\n' "$resume_bytes" >&2
    exit 23
  fi
fi

printf 'source_url=%s\nstarted_utc=%s\nresume_bytes=%s\n' \
  "$OFFICIAL_URL" "$(/usr/bin/date -u +%Y-%m-%dT%H:%M:%SZ)" "$resume_bytes"

# One curl invocation per systemd attempt. If it fails, leave PART untouched;
# the next fresh attempt resumes at its current byte offset.
/usr/bin/curl --fail --location --silent --show-error \
  --connect-timeout 15 --max-time 840 --speed-time 45 --speed-limit 16384 \
  --continue-at - --output "$PART" "$OFFICIAL_URL"

actual_bytes=$(/usr/bin/stat -c '%s' "$PART")
actual_sha=$(/usr/bin/sha256sum "$PART" | /usr/bin/awk '{print $1}')
if [[ "$actual_bytes" != "$EXPECTED_BYTES" || "$actual_sha" != "$EXPECTED_SHA256" ]]; then
  printf 'Official asset integrity mismatch: bytes=%s sha256=%s\n' "$actual_bytes" "$actual_sha" >&2
  exit 24
fi
mv "$PART" "$FINAL"
printf 'completed_utc=%s\nsize_bytes=%s\nsha256=%s\n' \
  "$(/usr/bin/date -u +%Y-%m-%dT%H:%M:%SZ)" "$actual_bytes" "$actual_sha"
