#!/usr/bin/env bash
set +e

FIXTURE_PROJECT=/home/luqie/projects/mmd
FIXTURE_BASE=${FIXTURE_PROJECT}/runs/research/activation_expression_20261209
FIXTURE_PYTHON=${FIXTURE_PROJECT}/.r45-envs/ltdetr/bin/python
FIXTURE_SCRIPT=${FIXTURE_BASE}/torch_cpu_fixture.py
FIXTURE_STDOUT=${FIXTURE_BASE}/tx-micro-01.stdout.log
FIXTURE_STDERR=${FIXTURE_BASE}/tx-micro-01.stderr.log
FIXTURE_EXIT=${FIXTURE_BASE}/tx-micro-01.exit_code.txt

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONPATH=${FIXTURE_PROJECT}

"${FIXTURE_PYTHON}" -u "${FIXTURE_SCRIPT}" >"${FIXTURE_STDOUT}" 2>"${FIXTURE_STDERR}"
fixture_rc=$?
printf '%s\n' "${fixture_rc}" >"${FIXTURE_EXIT}"
exit "${fixture_rc}"
