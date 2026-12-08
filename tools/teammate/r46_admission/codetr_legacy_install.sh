#!/usr/bin/env bash
# Install the pinned Co-DETR/MMDetection stack into a brand-new isolated prefix.
# Usage: bash codetr_legacy_install.sh SOURCE_ROOT PREFIX RUN_DIR
# Optional HTTPS mirrors: CODETR_CONDA_CHANNEL=<channel-or-https-url>
#                         CODETR_PIP_INDEX_URL=https://<mirror>/simple
set -Eeuo pipefail

PINNED_COMMIT="26653521e47157fdd819e764b4bb949057ea9f3b"
MMCV_WHEEL_INDEX="https://download.openmmlab.com/mmcv/dist/cu113/torch1.11/index.html"
TORCH_WHEEL_INDEX="https://download.pytorch.org/whl/cu113"

script_path="$(readlink -f "${BASH_SOURCE[0]}")"
if [[ "${1:-}" != "__logged_child" ]]; then
    if [[ "$#" -ne 3 ]]; then
        echo "Usage: bash $script_path SOURCE_ROOT PREFIX RUN_DIR" >&2
        exit 2
    fi
    run_dir="$3"
    mkdir -p -- "$run_dir"
    if [[ -e "$run_dir/install.stdout.log" || -e "$run_dir/install.stderr.log" || -e "$run_dir/exit_code" ]]; then
        echo "Refusing to overwrite an existing installation receipt in $run_dir" >&2
        exit 2
    fi
    set +e
    bash "$script_path" __logged_child "$@" \
        >"$run_dir/install.stdout.log" 2>"$run_dir/install.stderr.log"
    rc=$?
    set -e
    printf '%s\n' "$rc" >"$run_dir/exit_code"
    printf 'install_exit_code=%s\nstdout=%s\nstderr=%s\nreceipt=%s\n' \
        "$rc" "$run_dir/install.stdout.log" "$run_dir/install.stderr.log" "$run_dir/exit_code"
    exit "$rc"
fi
shift

if [[ "$#" -ne 3 ]]; then
    echo "Internal argument error" >&2
    exit 2
fi
source_root="$(readlink -f "$1")"
prefix="$(readlink -m "$2")"
run_dir="$(readlink -m "$3")"
mkdir -p -- "$run_dir"
finish() {
    rc=$?
    printf '%s\n' "$rc" >"$run_dir/exit_code"
}
trap finish EXIT

if [[ ! -d "$source_root/mmdet" || ! -f "$source_root/setup.py" ]]; then
    echo "SOURCE_ROOT must be the vendored Co-DETR checkout root containing mmdet/ and setup.py: $source_root" >&2
    exit 2
fi
if ! command -v conda >/dev/null 2>&1; then
    echo "conda is required; no environment was created" >&2
    exit 2
fi
if [[ -e "$prefix" || -L "$prefix" ]]; then
    echo "Refusing to modify an existing prefix: $prefix" >&2
    exit 2
fi
if [[ "$prefix" != /* ]]; then
    echo "PREFIX must be an absolute new path" >&2
    exit 2
fi
case "$prefix/" in
    "$source_root/"*)
        echo "PREFIX must be outside the vendored source tree: $prefix" >&2
        exit 2
        ;;
esac

actual_commit="$(git -C "$source_root" rev-parse HEAD 2>/dev/null || true)"
if [[ "$actual_commit" != "$PINNED_COMMIT" ]]; then
    echo "Co-DETR source commit mismatch: expected=$PINNED_COMMIT actual=${actual_commit:-not-a-git-checkout}" >&2
    exit 2
fi
if ! git -C "$source_root" diff --quiet || ! git -C "$source_root" diff --cached --quiet; then
    echo "Refusing modified Co-DETR source tree; expected a clean pinned checkout" >&2
    exit 2
fi
if [[ -n "$(git -C "$source_root" status --porcelain --untracked-files=all)" ]]; then
    echo "Refusing a Co-DETR source tree containing untracked files" >&2
    exit 2
fi

conda_channel="${CODETR_CONDA_CHANNEL:-conda-forge}"
pip_index="${CODETR_PIP_INDEX_URL:-https://pypi.org/simple}"
if [[ "$conda_channel" == http://* || "$pip_index" != https://* ]]; then
    echo "Package endpoints must use HTTPS (conda channel may be a named channel)" >&2
    exit 2
fi
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_NO_CACHE_DIR=1
export PYTHONNOUSERSITE=1
export CONDA_PKGS_DIRS="$run_dir/conda-pkgs"
export CONDA_SOLVER=classic

echo "source_root=$source_root"
echo "source_commit=$actual_commit"
echo "prefix=$prefix"
echo "run_dir=$run_dir"
echo "python=3.7.11 torch=1.11.0+cu113 torchvision=0.12.0+cu113 mmcv-full=1.5.0 mmdet=2.25.3"
echo "conda_channel=$conda_channel"
echo "pypi_index_policy=CODETR_PIP_INDEX_URL or https://pypi.org/simple (value omitted)"

conda create --yes --prefix "$prefix" --override-channels --no-default-packages --channel "$conda_channel" \
    python=3.7.11 pip
py="$prefix/bin/python"
"$py" -m pip install --no-cache-dir --index-url "$pip_index" \
    pip==23.3.2 setuptools==67.8.0 wheel==0.41.3

# Python 3.7 compatible dependency pins for MMDetection 2.25.x/MMCV 1.5.x.
"$py" -m pip install --no-cache-dir --index-url "$pip_index" \
    --only-binary=:all: numpy==1.21.6 scipy==1.7.3 matplotlib==3.5.3 Pillow==9.5.0 \
    pycocotools==2.0.7 terminaltables==3.1.10 addict==2.4.0 \
    yapf==0.32.0 pyyaml==6.0.1 packaging==23.2 six==1.16.0 \
    opencv-python==4.8.1.78 cython==0.29.36 \
    typing_extensions==4.7.1 filelock==3.12.2 sympy==1.10.1 \
    networkx==2.6.3 jinja2==3.1.2 MarkupSafe==2.1.3 mpmath==1.2.1 \
    requests==2.31.0

# Install the exact CUDA wheels from their upstream indexes; no source build fallback.
"$py" -m pip install --no-cache-dir --no-deps --index-url "$TORCH_WHEEL_INDEX" \
    torch==1.11.0+cu113 torchvision==0.12.0+cu113
"$py" -m pip install --no-cache-dir --index-url "$pip_index" \
    --no-index --only-binary=:all: --find-links "$MMCV_WHEEL_INDEX" mmcv-full==1.5.0

# Additional runtime requirements from the pinned Co-DETR checkout.
"$py" -m pip install --no-cache-dir --index-url "$pip_index" \
    timm==0.6.13 fvcore==0.1.5.post20221221 fairscale==0.4.6 \
    tensorboard==2.11.2 einops==0.6.1

# Install the vendored Co-DETR checkout without dependency resolution so pip
# cannot replace the exact torch/MMCV wheels above.
"$py" -m pip install --no-cache-dir --no-deps --no-build-isolation -e "$source_root"

"$py" - <<'PY'
import json
import platform
import sys
import torch
import torchvision
import mmcv
import mmdet
from mmcv.ops import MultiScaleDeformableAttention

assert platform.python_version() == "3.7.11", platform.python_version()
assert torch.__version__ == "1.11.0+cu113", torch.__version__
assert torchvision.__version__ == "0.12.0+cu113", torchvision.__version__
assert torch.version.cuda == "11.3", torch.version.cuda
assert mmcv.__version__ == "1.5.0", mmcv.__version__
assert mmdet.__version__ == "2.25.3", mmdet.__version__
print(json.dumps({"python": platform.python_version(), "torch": torch.__version__,
                  "torchvision": torchvision.__version__, "torch_cuda": torch.version.cuda,
                  "mmcv": mmcv.__version__, "mmdet": mmdet.__version__,
                  "multiscale_deformable_attention_import": MultiScaleDeformableAttention.__name__},
                 sort_keys=True))
PY

"$py" -m pip check
echo "Install and CPU import/version checks passed. No GPU probe or model training was run."
