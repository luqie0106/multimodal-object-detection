#!/bin/bash
set -eu
cd "$HOME/.local/share/mmd-q-ssd-20261221/astra-grid-h600-1222"
d=$PWD
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR="$d/tmp" XDG_CACHE_HOME="$d/tmp" TORCH_HOME="$d/tmp" MPLCONFIGDIR="$d/tmp"
N="$HOME/miniconda3/envs/fusion/bin/python"
test -s "$d/sealed.json"
if test ! -f pool/before-labels.json; then "$N" -u compose600.py; fi
if test ! -f pool/RESULT.json; then "$N" -u score600.py; fi
