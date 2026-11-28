#!/bin/zsh
set -eu
cd "${0:A:h}"
files=(
 r11_deim.py r12_deim_transforms.py r12_deim_data_check.py r12_deim_recover.py
 run_mmd_r11_windows.ps1 run_mmd_r12_windows.ps1 mmd_r12_rfdetr.json
 tests/test_r11_deim_runtime_source.py tests/test_r12_deim_transforms.py
 tests/test_r12_deim_data_check.py tests/test_r12_deim_recover.py tests/test_r12_rf.py
 tests/test_r12_windows_runtime.ps1 tests/test_r12_rf_only.ps1
 docs/MMD_R12_data_check.md docs/MMD_R12_transform_fix.md
 docs/MMD_R12_execution_plan.md docs/MMD_R12_independent_research.md
)
args=()
for file in "${files[@]}"; do
 [[ -f "$file" ]] || { print -u2 "Missing delivery file: $file"; exit 1; }
 args+=(--file "$file")
done
python3 sync_windows.py push "${args[@]}" "$@"
