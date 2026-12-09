#!/usr/bin/env bash
set +e

GRAD_PROJECT=/home/luqie/projects/mmd
GRAD_BASE=${GRAD_PROJECT}/runs/research/activation_expression_20261209
GRAD_OUT=${GRAD_BASE}/native-loss-grad-attempt01
GRAD_PYTHON=${GRAD_PROJECT}/.r45-envs/ltdetr/bin/python
GRAD_SCRIPT=${GRAD_BASE}/native_loss_gradient_tx.py
GRAD_STDOUT=${GRAD_BASE}/tx-native-loss-01.stdout.log
GRAD_STDERR=${GRAD_BASE}/tx-native-loss-01.stderr.log
GRAD_EXIT=${GRAD_BASE}/tx-native-loss-01.exit_code.txt

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONPATH=${GRAD_PROJECT}
export MMD_ACTIVATION_OUTPUT_DIR=${GRAD_OUT}

"${GRAD_PYTHON}" -u "${GRAD_SCRIPT}" >"${GRAD_STDOUT}" 2>"${GRAD_STDERR}"
gradient_rc=$?
printf '%s\n' "${gradient_rc}" >"${GRAD_EXIT}"
exit "${gradient_rc}"
