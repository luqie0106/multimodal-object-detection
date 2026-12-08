#!/bin/zsh
set -eu
cd "${0:A:h}"
files=(
 .gitignore r11_deim_setup.py tests/test_r11_deim_setup.py
 run_mmd_r11_windows.ps1 tests/test_r11_windows_runtime.ps1 r12_local_weights.py
 r12_rfdetr.py r12_rf_runtime.py r12_rf_setup.py r12_preflight.py r12_candidate_eval.py
 mmd_r12_rfdetr.json mmd_r12_rf_source.json mmd_r12_rf_compliance.template.json
 run_mmd_r12_windows.ps1 tests/test_r12_rf.py tests/test_r12_encoding.py tests/test_r12_candidate_eval.py tests/test_r12_windows.ps1 tests/test_r12_windows_runtime.ps1
 docs/MMD_R12_independent_research.md docs/MMD_R12_execution_plan.md
)
args=()
for file in "${files[@]}"; do
 [[ -f "$file" ]] || { print -u2 "Missing R12 file: $file"; exit 1; }
 args+=(--file "$file")
done
python3 sync_windows.py push "${args[@]}" "$@"
