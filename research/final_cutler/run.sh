#!/bin/bash
set -euo pipefail
D="$HOME/.local/share/mmd-q-ssd-20261221/dot-cutler-final-1222"
P="$HOME/miniconda3/envs/fusion/bin/python"
cd "$D"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
if [ "${1:-}" ];then "$P" -c 'import ctypes,select,sys,os; fd=ctypes.CDLL(None,use_errno=True).pidfd_open(int(sys.argv[1]),0); q=select.poll();q.register(fd,select.POLLIN) if fd>=0 else None;q.poll() if fd>=0 else None' "$1";fi
test -s blind-native-4.json
"$P" -u cut_native.py 96
"$P" -u classify.py
"$P" -u score.py
