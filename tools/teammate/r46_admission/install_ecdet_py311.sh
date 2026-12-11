#!/usr/bin/env bash
set -Eeuo pipefail

attempt=$1
prefix="$attempt/py311"
source_root=/root/autodl-tmp/r46/code/ecdetseg
python="$prefix/bin/python"
if [[ ! -d "$attempt" || -e "$prefix" || -e "$attempt/install.exit" || -e "$attempt/conda_create.stdout.log" ]]; then
  printf 'Use a fresh R46 admission attempt directory for installation.\n' >&2
  exit 2
fi
trap 'status=$?; printf "%s\n" "$status" > "$attempt/install.exit.tmp"; mv "$attempt/install.exit.tmp" "$attempt/install.exit"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

stage() {
  local name=$1 status=0
  shift
  "$@" > "$attempt/$name.stdout.log" 2> "$attempt/$name.stderr.log" || status=$?
  printf '%s\n' "$status" > "$attempt/$name.exit"
  return "$status"
}

export CONDA_PKGS_DIRS="$attempt/conda-pkgs"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_PROGRESS_BAR=off

stage conda_create env CONDA_SOLVER=classic /root/miniconda3/bin/conda create -y \
  --prefix "$prefix" --override-channels --no-default-packages \
  --channel https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main \
  'python=3.11' pip
stage pip_torch "$python" -m pip install 'torch==2.6.0' 'torchvision==0.21.0'
stage pip_deps "$python" -m pip install 'numpy==2.0.1' pycocotools PyYAML tensorboard \
  'scipy==1.16.0' calflops transformers tabulate opencv-python-headless
stage pip_check "$python" -m pip check
stage pip_freeze "$python" -m pip freeze
stage imports env PYTHONPATH="$source_root" "$python" -c '
import sys
import torch, torchvision, numpy, scipy, yaml, tensorboard, calflops, transformers, tabulate, cv2
from pycocotools import coco
from engine.core import YAMLConfig
assert sys.version_info[:2] == (3, 11), sys.version
assert scipy.__version__ == "1.16.0" and torch.__version__.split("+")[0] == "2.6.0"
print("python", sys.version)
print("torch", torch.__version__, "built_cuda", torch.version.cuda, "torchvision", torchvision.__version__)
print("numpy", numpy.__version__, "scipy", scipy.__version__, "transformers", transformers.__version__, "cv2", cv2.__version__)
'
