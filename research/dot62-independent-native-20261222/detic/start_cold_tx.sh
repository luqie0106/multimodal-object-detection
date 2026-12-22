#!/usr/bin/env bash
set -euo pipefail
cd ~/projects/mmd
D=$PWD/runs/research/dot62-detic-native-20261222a
P="$HOME/miniconda3/envs/fusion/bin/python"
ART="$HOME/.local/share/mmd-q-ssd-20261221/detic-native-20261222a"
clip="d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"
hash="553c80a6364ac7350dd7800f535531175f22c11fa742bda1b50b62121eb5f40f"
umask 077
test "$(stat -c%s "$ART/official-detic-r50-640.pth")" -eq 1173016744
grep 'MemAvailable' /proc/meminfo
if ! test -f "$D/vendor/CLIP/clip/clip.py"; then
  p="$ART/CLIP-pinned.tgz"
  test -s "$p" || { curl -fsSL --max-time 100 "https://codeload.github.com/openai/CLIP/tar.gz/$clip" -o "$p.part"; mv -n "$p.part" "$p"; }
  echo "$hash  $p" | sha256sum -c -
  mkdir -p "$D/vendor/CLIP"
  tar xzf "$p" --strip-components=1 -C "$D/vendor/CLIP"
fi
if ! test -f "$D/deps/wcwidth/__init__.py" || ! test -f "$D/deps/regex/__init__.py"; then
  PIP_CACHE_DIR="$ART/pip-cache" "$P" -m pip install --no-deps --target "$D/deps" wcwidth==0.2.13 regex==2025.7.34
fi
if ! [ -f "$D/timm_0.5.4/timm/version.py" ]; then
  PIP_CACHE_DIR="$ART/pip-cache" "$P" -m pip install --no-deps --target "$D/timm_0.5.4" timm==0.5.4
fi
if [ "${1:-}" = "all32" ]; then
  Q=(--n 32 --output cpu-real32 --reuse-prefix cpu-real4)
  grep -q '"frames": 4' "$D/cpu-real4-aggregate.json"
else
  Q=(--n 4 --output cpu-real4)
fi
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
nice -n 19 ionice -c 3 taskset -c 7 "$P" -Bu "$D/detic_probe.py" "${Q[@]}"
