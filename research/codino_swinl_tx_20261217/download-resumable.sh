#!/usr/bin/env bash
set -euo pipefail
cd ~/projects/mmd/weights/pretrained/codino
url=https://download.openmmlab.com/mmdetection/v3.0/codetr/co_dino_5scale_swin_large_16e_o365tococo-614254c9.pth
f=${url##*/}
if [[ ! -f "$f" ]]; then
  if [[ ! -f "$f.partial" || $(stat -c%s "$f.partial") -lt 946099183 ]]; then
    curl -fL --retry 6 --retry-all-errors --retry-delay 2 --connect-timeout 20 --limit-rate 6M -C - -o "$f.partial" "$url"
  fi
  test "$(stat -c%s "$f.partial")" = 946099183
  sha256sum "$f.partial" | tee checkpoint.sha256.partial | grep -q "^614254c9"
  mv -n -- "$f.partial" "$f"
fi
sha256sum "$f"
