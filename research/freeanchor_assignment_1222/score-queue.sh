#!/bin/bash
set -uo pipefail
base="$HOME/.local/share/mmd-q-ssd-20261221/truncation-1222/freeanchor"
d="$base/code"; job="$base/formal-e3"; P="$HOME/miniconda3/envs/fusion/bin/python"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$HOME/projects/mmd" || exit 1
[[ -s "$job/out/export-complete.json" ]] || exit 75
[[ -s "$base/native-official.json" ]] || nice -n19 "$P" -Bu "$d/sealed_single.py"
for arm in F12 O S T; do
 if [[ ! -s "$base/mature-$arm/complete.json" ]]; then
  taskset -c 6 nice -n19 ionice -c3 "$P" -Bu "$d/score.py" "$arm" "$job/out" >> "$base/score-$arm.log" 2>&1 || echo "$arm scoring failed; preserving complete exports and other arms" >&2
 fi
done
for arm in F12 O S T; do [[ -s "$base/mature-$arm/complete.json" ]] || exit 1; done
[[ -s "$base/paired-official.json" ]] || taskset -c 6 nice -n19 ionice -c3 "$P" -Bu "$d/compare.py"
[[ -s "$base/matched-target-attribution.json" ]] || taskset -c 6 nice -n19 ionice -c3 "$P" -Bu "$d/attribution.py"
