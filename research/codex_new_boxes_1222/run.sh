#!/bin/bash
# Run as a low-priority TX user service from the project root.
set -euo pipefail
umask 077
src="$(dirname "$(realpath "$0")")"
D="$(dirname "$src")"
P="$HOME/miniconda3/envs/fusion/bin/python"
test "$(findmnt -T "$D" -no SOURCE)" = '/dev/nvme0n1p3[/MMD-Astra-Q-20261221]'
test -d "$D/tmp"
export TMPDIR="$D/tmp" NUMBA_CACHE_DIR="$D/tmp" CUDA_VISIBLE_DEVICES=''
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
run_cpu() {
    echo "$(date -Iseconds)" "$@"
    "$P" -Bu "$src/$1.py" "${@:2}"
}
case "$1" in
    direct)
        run_cpu direct fit 0 1
        run_cpu direct fit 1 5
        run_cpu direct export
        run_cpu direct review
        ;;    transfer)
        run_cpu transfer fit 0 1
        run_cpu transfer fit 1 5
        run_cpu transfer export
        run_cpu transfer review
        ;;    split)
        run_cpu split_vote fit 0 1
        run_cpu split_vote fit 1 12
        run_cpu split_vote export
        run_cpu split_vote review
        ;;    vote-review)
        test -f "$D/out/vote/sealed.json"
        run_cpu readback vote
        run_cpu box_score vote single
        run_cpu audit vote
        ;;
    regions)
        run_cpu region prepare wait
        run_cpu region fit 0 1
        run_cpu region fit 1 5
        run_cpu region export
        run_cpu readback regions
        ;;
    landing)
        run_cpu landing fit 0 1
        run_cpu landing fit 1 10
        run_cpu landing export
        run_cpu landing score
        ;;
    pool)
        test -f "$D/out/$2/readback.json"
        run_cpu box_score "$2" pool
        run_cpu audit "$2" pooled
        ;;
    *) exit 2 ;;
esac
echo "$(date -Iseconds)" COMPLETE
