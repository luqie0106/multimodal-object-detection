#!/bin/bash
set -euo pipefail
D="$HOME/.local/share/mmd-q-ssd-20261221/final250-fixed-20261223a"
cd "$HOME/projects/mmd"
cd "$D"
sha256sum -c - <<'PINS'
052192cd948473f13db34673ba1debd238ecd77aa2b4dabc1368e7999daf5fc6  stage.py
3915dc86ad061c9b54585883307d5646ca73b090f32c1d5471df5ea690d6fced  score.py
04a5a0221b1ecc498d16e041b6e6f1eb306317a05dedd7a1d875bca5ae89901a  donor.py
20482c8fc035883be6af4483f10b6cc45b9cb6f9f4c85a900c4c1fa56f1cfb6f  cold.log
PINS
test -f independent-review.json
test ! -e input-seal.json
export CUDA_VISIBLE_DEVICES= NVIDIA_VISIBLE_DEVICES=void PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR="$D/numba"
PY="$HOME/miniconda3/envs/fusion/bin/python"
cd "$HOME/projects/mmd"
"$PY" -Bu "$D/stage.py" prelabel
"$PY" -Bu "$D/score.py" initial
if test -e "$D/conditional.json"; then
 "$PY" -Bu "$D/stage.py" conditional
 "$PY" -Bu "$D/score.py" conditional
fi
printf 'COMPLETE_FIXED_CPU_E05 '; date -Is
