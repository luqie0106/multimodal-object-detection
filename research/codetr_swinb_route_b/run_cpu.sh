#!/usr/bin/env bash
set -euo pipefail
# Minimal direct entry; no Linux FIFO, CUDA, MPS, or training service.
if [[ $# -ne 6 ]]; then
  echo 'usage: run_cpu.sh PYTHON UPSTREAM OFFICIAL_WEIGHT TRAIN1400_WITNESS PROFILE NEW_OUTPUT_DIR' >&2; exit 2
fi
here="$(cd "$(dirname "$0")" && pwd)"
mkdir "$6"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
unset PYTORCH_ENABLE_MPS_FALLBACK
export PYTHONNOUSERSITE=1
printf '%s\n' "profile=$5" > "$6/command.txt"
set +e
/usr/bin/time -p "$1" -B -u "$here/cpu_witness.py" --source "$2" --weight "$3" --witness "$4" --profile "$5" --receipt "$6/probe.json" --native-feature-witness >"$6/stdout.log" 2>"$6/stderr.log"
rc=$?
printf '%s\n' "$rc" > "$6/exit_code.txt"
exit "$rc"
