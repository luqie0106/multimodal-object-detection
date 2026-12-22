#!/bin/bash
set -euo pipefail
D="$HOME/.local/share/mmd-q-ssd-20261221/dot-pose-final-1222";cd "$D"; mkdir -p upstream/{models,modules}
u='https://raw.githubusercontent.com/Daniil-Osokin/lightweight-human-pose-estimation.pytorch/d23c284b09acf27a163e1febd511e7482cac25ed'
for rel in models/with_mobilenet.py modules/conv.py modules/keypoints.py; do
 if [ ! -e "upstream/$rel" ];then curl --fail --location --silent --show-error --retry 2 "$u/$rel" -o "upstream/$rel.part";mv "upstream/$rel.part" "upstream/$rel";fi
done
if [ ! -e checkpoint_iter_370000.pth ];then curl --fail --location --silent --show-error --retry 2 'https://download.01.org/opencv/openvino_training_extensions/models/human_pose_estimation/checkpoint_iter_370000.pth' -o weight.incomplete;check=$(stat -c %s weight.incomplete);test "$check" = 87959810;mv weight.incomplete checkpoint_iter_370000.pth;fi
cd "$HOME/projects/mmd";PY="$HOME/miniconda3/envs/fusion/bin/python"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for s in freeze infer boxmap score; do "$PY" -u "$D/$s.py"; done
