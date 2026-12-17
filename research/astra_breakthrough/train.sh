#!/bin/bash
# TX only, via the existing authorized GPU queue. No enqueue or auto-start.
set -eu
cd "$(dirname "$0")"
root=/home/luqie/projects/mmd
ec=$root/runs/research/ecdet_x_migration_20261209
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
exec "$root/.r45-envs/ltdetr/bin/python" -Bu train_formal.py \
  --source-root "$ec/source-guarded-04/ecdetseg" \
  --source-patch-receipt "$ec/source-guarded-04/prepare_source_receipt.json" \
  --config "$ec/config-overlay-03/ecdet/ecdet_x_tx_1024_mmd_formal.yml" \
  --pretrained-checkpoint "$ec/ecdet_x_o3652coco.pth" \
  --repo-root "$root" --amp-dtype bfloat16 "$@"
