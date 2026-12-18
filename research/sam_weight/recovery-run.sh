#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/projects/mmd"
work=runs/research/sam-weight-20261218a/retry-01
unit=mmd-sam-weight-h600-r1-20261218a.service
guard=runs/ops/cpu-sidecar-guard-20261217a
test "$(cat "$work/freeze")" = 'b54e94ce992424c1163aa2e16d73c61180544694'
exec 8>"$guard/replay-heavy.lock"
/usr/bin/flock -w 900 8 || { echo WAIT_REPLAY_LOCK_TIMEOUT; exit 75; }
queued=0
for _ in $(seq 1 25); do
  if /usr/bin/python3 -Bu "$guard/control.py" reserve "$unit" 7 7 2048 0; then queued=1; break; fi
  sleep 4
done
test "$queued" -eq 1 || { echo GUARD_UNAVAILABLE; exit 75; }
ulimit -t 280
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    /usr/bin/timeout -k 8s 400s /usr/bin/ionice -c3 /usr/bin/taskset -c 7 \
    /usr/bin/time -v -o "$work/time.txt" \
    "$PWD/runs/ops/r45-production-20261207/prodenv/bin/python" -Bu "$work/replay.py" "$work/result.json"

