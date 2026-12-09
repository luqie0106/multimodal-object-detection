#!/usr/bin/env bash
set +e

ACTIVATION_PROJECT=/home/luqie/projects/mmd
ACTIVATION_BASE=${ACTIVATION_PROJECT}/runs/research/activation_expression_20261209
ACTIVATION_OUT=${ACTIVATION_BASE}/profile-attempt03
ACTIVATION_PYTHON=${ACTIVATION_PROJECT}/.r45-envs/ltdetr/bin/python
ACTIVATION_SCRIPT=${ACTIVATION_BASE}/profile_final60.py
ACTIVATION_STDOUT=${ACTIVATION_BASE}/tx-profile-03.stdout.log
ACTIVATION_STDERR=${ACTIVATION_BASE}/tx-profile-03.stderr.log
ACTIVATION_EXIT=${ACTIVATION_BASE}/tx-profile-03.exit_code.txt

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONPATH=${ACTIVATION_PROJECT}
export MMD_ACTIVATION_OUTPUT_DIR=${ACTIVATION_OUT}

"${ACTIVATION_PYTHON}" -u "${ACTIVATION_SCRIPT}" >"${ACTIVATION_STDOUT}" 2>"${ACTIVATION_STDERR}"
activation_rc=$?
printf '%s\n' "${activation_rc}" >"${ACTIVATION_EXIT}"
exit "${activation_rc}"
