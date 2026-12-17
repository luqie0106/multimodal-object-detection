#!/usr/bin/env bash
# Standalone child command inside parent Stage2 service; no own lock or scheduling.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
cd "$src/../../.."/..
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
case "$1" in
  dense) python3 -Bu "$src/primary.py" F_A
         .r45-envs/ltdetr/bin/python -Bu "$src/primary.py" DENSE ;;
  rf)    python3 -Bu "$src/primary.py" RF0
         .r45-envs/rfdetr-lowenc/bin/python -Bu "$src/primary.py" RF1 ;;
  deim)  python3 -Bu "$src/primary.py" D_A ;;
  *)     echo "usage: $0 {dense|rf|deim}" >&2; exit 2 ;;
esac

