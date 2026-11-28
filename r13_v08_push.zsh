#!/bin/zsh
set -eu
cd "${0:A:h}"
# Only V08 additions/docs: do not overwrite any running R12/RF dependency.
files=(
 r13_v08_submission.py mmd_r13_v08.json run_mmd_r13_v08_windows.ps1
 tests/test_r13_v08_submission.py tests/test_r13_v08_windows.ps1
 docs/MMD_R13_V08_execution.md docs/MMD_R13_DEIM_independent_research.md
 docs/MMD_R13_experiment_ledger.md mmd_r13_deim_full_proposal.json
 r13_v08_push.zsh
)
args=()
for file in "${files[@]}"; do
 [[ -f "$file" ]] || { print -u2 "Missing V08 delivery file: $file"; exit 1; }
 args+=(--file "$file")
done
python3 sync_windows.py push "${args[@]}" "$@"
