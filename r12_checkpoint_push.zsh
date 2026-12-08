#!/bin/zsh
set -eu
cd "${0:A:h}"
files=(
 r12_rf_runtime.py r12_rfdetr.py r12_rf_recover.py r12_deim_recover.py
 r12_rf_lifecycle.py mmd_r12_rfdetr.json run_mmd_r12_windows.ps1
 tests/test_r12_rf.py tests/test_r12_rf_checkpoint.py tests/test_r12_rf_recover.py
 tests/test_r12_windows_runtime.ps1 tests/test_r12_rf_only.ps1 tests/test_r12_final_queue.ps1
 docs/MMD_R12_final_admission.md run_mmd_r12_final_cpu.ps1
)
args=()
for file in "${files[@]}"; do
 [[ -f "$file" ]] || { print -u2 "Missing delivery file: $file"; exit 1; }
 args+=(--file "$file")
done
python3 sync_windows.py push "${args[@]}" "$@"
