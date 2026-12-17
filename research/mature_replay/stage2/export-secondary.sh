#!/bin/bash
set -euo pipefail
d=$(realpath "$(dirname "$0")")
w=$(realpath "$d/../../../..")
cd "$w"
[[ "${CUDA_VISIBLE_DEVICES:-0}" = 0 ]]
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
pyp="$w/.r45-envs/ltdetr/bin/python"
case "$1" in
  dcr) arms=(dcr-base dcr-v);;
  cmga) arms=(cmga-i cmga-r cmga-c);;
  q) arms=(q);;
  g) arms=(g-c g);;
  *) exit 64;;
esac
(cd "$d"; sha256sum -c secondary/secondary.source)
for arm in "${arms[@]}"; do
  /usr/bin/time -v -o "$d/secondary/$arm.time" "$pyp" -Bu "$d/secondary/export.py" "$arm"
done
