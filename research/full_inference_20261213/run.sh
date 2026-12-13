#!/usr/bin/env bash
set -eu
umask 077
cd /home/luqie/projects/mmd
run="$PWD/runs/production/full-inference-20261213a"
base="$PWD/runs/production/train2000-20261212"
p="$run/source"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
arm="$1"
[ ! -e "$run/$arm" ] || exit 73
trap 'rc=$?; echo "$rc" > "$run/$arm.exit_code"; date -Is > "$run/$arm.ended"' EXIT
date -Is > "$run/$arm.started"
exec >"$run/$arm.stdout" 2>"$run/$arm.stderr"
case "$arm" in
ECDetFull)
    ec="$PWD/runs/research/ecdet_x_migration_20261209"
    .r45-envs/ltdetr/bin/python -B "$p/ecdet_full.py" --root "$PWD" --source-root "$ec/source-guarded-04/ecdetseg" --scripts "$ec/formal-scripts-07" --config "$base/deploy-47cbc0e/train2000.yml" --checkpoint "$base/ecdet-x-full50-20261212a/final.pth" --test-root "$PWD/datasets/Test1000" --out "$run/$arm"
    ;;
C4Full)
    export PYTHONPATH="$base/deploy-c4-624dd2e:$base/deploy-c4-624dd2e/deps:$PWD"
    flock -n "$PWD/runs/ops/mmd-next-stage-20261209.gpu.lock" .r45-envs/ltdetr/bin/python -B "$p/c4_full.py"
    ;;
RFFull)
    export PYTHONPATH="$PWD"
    flock -n "$PWD/runs/ops/mmd-next-stage-20261209.gpu.lock" .r45-envs/rfdetr-lowenc/bin/python -B "$p/rf_full.py"
    ;;
*) exit 64;;
esac
