#!/bin/bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
destination="$HOME/Documents/mmd/runs/research/mmd-r29-astra"
mkdir -p "$destination"
scp -r 'tianxuan:C:/Users/96451/projects/mmd/runs/research/mmd-r29-astra/inference' "$destination/"
python3 "$script_dir/verify_v12.py" --root "$destination"
