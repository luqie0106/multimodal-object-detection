#!/bin/zsh
set -euo pipefail
cd "${0:A:h}"
python3 sync_windows.py push \
  --file r9b_submission.py \
  --file r9b_fusion.py \
  --file run_mmd_r9b_submit_windows.ps1 \
  --file mmd_r9b_default.json \
  --file mmd_r9b_enhanced.json \
  --file r9_cpu/d2_rt_duplicates_lib.py \
  --file r9_cpu/util.py \
  --file r8_rt_submission.py \
  --file run_mmd_r8_rt_submit_windows.ps1
