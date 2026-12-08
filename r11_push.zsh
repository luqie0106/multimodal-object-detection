#!/bin/zsh
set -eu
cd "${0:A:h}"
files=(
 r11_candidate_eval.py r11_deim.py r11_deim_runtime.py r11_deim_setup.py
 r11_ir.py r11_multimodal_diagnostics.py r11_rt_views.py
 mmd_r11_deim.json mmd_r11_ir.json mmd_r11_rt_views.json mmd_r11_rf_admission.json
 run_mmd_r11_windows.ps1 tests/test_r11_windows.ps1 tests/test_r11_windows_runtime.ps1
 tests/test_r11_candidate_eval.py tests/test_r11_deim.py tests/test_r11_ir.py
 tests/test_r11_multimodal_diagnostics.py tests/test_r11_rt_views.py
 r9_cpu/d2_rt_duplicates_lib.py r9_cpu/util.py
 runs/val/mmd-r4a-scene-reviewed.json
 runs/val/mmd-r4-claude-diagnostics/scene_lists.json
 docs/MMD_R11_execution_plan.md docs/MMD_R11_research_and_implementation.md
 docs/MMD_R11_IR_spec.md docs/MMD_R11_RF_admission.md docs/MMD_R11_data_diagnostics.md
)
args=()
for file in "${files[@]}"; do
 [[ -f "$file" ]] || { print -u2 "Missing R11 source/evidence: $file"; exit 1; }
 args+=(--file "$file")
done
python3 sync_windows.py push "${args[@]}" "$@"
