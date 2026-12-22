#!/bin/sh
set -eu
D="$HOME/.local/share/mmd-q-ssd-20261221/dot-florence-native-1222"
cd "$HOME/projects/mmd"
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$D/hf" TORCH_HOME="$D/torch" TMPDIR="$D/tmp"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
P="$HOME/miniconda3/envs/fusion/bin/python"; B=$(TMPDIR=/tmp "$P" -B "$D/stage_vendor.py")
export PYTHONPATH="$B:$D/vendor:$HOME/projects/mmd/runs/ops/deps-transformers-4.55.4-20261217/py"
[ -f "$D/official/before-labels-600.json" ] || "$P" -Bu "$D/h600_native.py"
"$P" -Bu "$D/h600_native.py" verify
[ -f "$D/score/result.json" ] || "$P" -Bu "$D/h600_score.py"
"$P" -Bu "$D/h600_verify.py" > "$D/score/verified.json"
