set -euo pipefail
umask 077
d="$(realpath "$(dirname "$0")")"
cd "$d"; sha256sum -c "$1.source"; cd ../../..
source runs/research/kiro-sam-n/src-n2/n2-env.sh
source runs/research/kiro-sam-n/src-n1/env.sh
d="$(realpath "$(dirname "$0")")"
export PYTHONPATH="$SAMG1:$PWD" CUDA_VISIBLE_DEVICES="" BLIS_NUM_THREADS=1 OMP_THREAD_LIMIT=1 NUMBA_NUM_THREADS=1 NUMBA_CACHE_DIR="$d/jit" PYTHONDONTWRITEBYTECODE=1
exec /usr/bin/time -v -o "$d/$1.time" "$CPU_PY" -uB "$d/$1.py"
