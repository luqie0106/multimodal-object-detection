#!/bin/bash
set -euo pipefail
umask 077
src=$(cd "$(dirname "$0")" && pwd)
d=$(dirname "$src")
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TORCH_HOME="$HOME/.cache/torch"
exec 9>>runs/ops/mmd-next-stage-20261209.gpu.lock
flock -n 9 || exit 73
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || exit 74
for label in "$@"; do
  dir=$(python3 -c 'import sys,json;print(json.load(open(sys.argv[1]))["extra"][sys.argv[2]]["run"])' "$src/frozen-plan.json" "$label")
  [ ! -e "$d/$label" ] || exit 75
  date -Is > "$d/$label.start"
  rc=0
  /usr/bin/time -v -o "$d/$label.resources" /usr/bin/timeout --kill-after=15 900 .r45-envs/ltdetr/bin/python -uB "$src/export_test1000.py" --root "$PWD" --test-root "$PWD/datasets/Test1000" --run "$dir" --arm rgb --out "$d/$label" > "$d/$label.stdout" 2> "$d/$label.stderr" || rc=$?
  date -Is > "$d/$label.end"
  echo "$rc" > "$d/$label.exit_code"
  [ "$rc" = 0 ] || { tail -15 "$d/$label.stderr";exit "$rc"; }
  tail -1 "$d/$label.stdout"
done
