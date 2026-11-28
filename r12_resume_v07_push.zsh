#!/bin/zsh
set -eu
cd "${0:A:h}"
files=(
 r11_deim.py r12_deim_recover.py
 tests/test_r12_deim_config.py tests/test_r12_deim_recover.py
 r10_joint_submission.py r12_v07_submission.py r12_v07_statistics.py run_mmd_r12_v07_windows.ps1
 tests/test_r12_v07_submission.py tests/test_r12_v07_historical.py
 docs/MMD_R12_DEIM_recovery_and_V07.md docs/MMD_R12_V07_execution.md
)
args=()
for file in "${files[@]}"; do
 [[ -f "$file" ]] || { print -u2 "Missing delivery file: $file"; exit 1; }
 args+=(--file "$file")
done
python3 sync_windows.py push "${args[@]}" "$@"
