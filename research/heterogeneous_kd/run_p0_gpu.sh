#!/usr/bin/env bash
set -uo pipefail
ROOT=/home/luqie/projects/mmd
CODE=${1:?}; OUT=${2:?}; COVERAGE=${3:?}
PY=$ROOT/.r45-envs/ltdetr/bin/python
CACHE=$ROOT/runs/ops/heterogeneous-kd-20261210/full-cache-c4e3791
mkdir "$OUT" || exit 2
cd "$CODE" || exit 2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
finish() { rc=$?; printf '%s\n' "$rc" > "$OUT/exit_code.txt"; exit "$rc"; }
trap finish EXIT
stage() { name=$1; shift; printf '%s\n' "$name" > "$OUT/stage.txt"; date -u +%FT%TZ > "$OUT/$name.start.txt"; "$@" > "$OUT/$name.stdout.log" 2> "$OUT/$name.stderr.log"; rc=$?; printf '%s\n' "$rc" > "$OUT/$name.exit_code.txt"; date -u +%FT%TZ > "$OUT/$name.end.txt"; return "$rc"; }
sha256sum -c SHA256SUMS > "$OUT/source_verification.log" 2>&1 || exit 3
COMMON=(--root "$ROOT" --run "$OUT/native" --mode admission --arm kd --device cuda --epochs 2 --max-batches-per-epoch 4 --max-wall-seconds 150 --max-gpu-seconds 100 --cache "$CACHE/C4" --cache "$CACHE/ECDet" --coverage-receipt "$COVERAGE" --skip-export)
stage fresh /usr/bin/timeout --signal=TERM --kill-after=10 180 "$PY" -B -m research.heterogeneous_kd.train "${COMMON[@]}" --stop-after-epoch 1 --verify-gradient-rejection
rc=$?
if [[ "$rc" != 75 ]]; then [[ "$rc" != 0 ]] && exit "$rc"; exit 4; fi
stage resume /usr/bin/timeout --signal=TERM --kill-after=10 180 "$PY" -B -m research.heterogeneous_kd.train "${COMMON[@]}" --resume || exit $?
stage export /usr/bin/timeout --signal=TERM --kill-after=10 120 "$PY" -B -m research.heterogeneous_kd.post_export --root "$ROOT" --run "$OUT/native" --out "$OUT/export4" --device cuda --limit 4 || exit $?
printf 'complete\n' > "$OUT/stage.txt"
