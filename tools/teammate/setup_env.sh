#!/usr/bin/env bash
# One-shot environment setup for Route 2. Installs the fork without touching the base image's torch.
set -eu
cd "$(dirname "$0")/../.." || exit 1

PYTHON="${PYTHON:-python}"
echo "== python: $($PYTHON -V 2>&1)"

echo "== install project (no dependency resolution, image already provides torch/numpy/opencv)"
$PYTHON -m pip install -e . --no-deps

echo "== install WBF dependency"
$PYTHON -m pip install --no-deps "ensemble-boxes==1.0.11"

echo "== import check"
$PYTHON - <<'PY'
missing = []
for name in ("torch", "cv2", "numpy", "yaml", "PIL", "scipy", "matplotlib", "tqdm", "pandas", "psutil"):
    try:
        __import__(name)
    except Exception as exc:
        missing.append(f"{name}: {exc}")
import ultralytics
print("ultralytics", ultralytics.__version__)
print("missing imports:", missing or "none")
raise SystemExit(1 if missing else 0)
PY

echo "== data layout check"
fail=0
for d in datasets/Train2000/visible datasets/Train2000/infrared datasets/Train2000/depth datasets/Train2000/labels datasets/Test1000/visible; do
  if [ -d "$d" ]; then printf '%-32s %s files\n' "$d" "$(ls -1 "$d" | wc -l)"; else echo "MISSING $d"; fail=1; fi
done
for f in weights/pretrained/yolo11s.pt; do
  if [ -f "$f" ]; then sha256sum "$f"; else echo "MISSING $f"; fail=1; fi
done
echo "== expected split hashes (must equal train_bt.py SPLIT_HASHES)"
sha256sum .e02-split/multimodal_70_30.yaml .e02-split/multimodal_train_70.txt .e02-split/multimodal_val_30.txt

exit "$fail"
