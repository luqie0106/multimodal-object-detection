#!/bin/bash
set -eu
cd "$HOME/.local/share/mmd-q-ssd-20261221/astra-grid-h600-1222"
d=$PWD
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR="$d/tmp" XDG_CACHE_HOME="$d/tmp" TORCH_HOME="$d/tmp" MPLCONFIGDIR="$d/tmp"
N="$HOME/miniconda3/envs/fusion/bin/python"
if test ! -f native-terminal.json; then "$N" -u blind600.py; fi
if test ! -f sealed.json; then "$N" -u pair600.py; fi
