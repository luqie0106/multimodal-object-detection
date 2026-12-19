#!/bin/bash
set -euo pipefail
umask 077
cd "$HOME/projects/mmd"
O="$PWD/runs/ops/training-queue/h2x-e10-15h-only-20261219a"
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
unset MMD_GPU_LOCK_FD MMD_QUEUE_RUN_TOKEN
if [[ -z "${INVOCATION_ID:-}" ]]; then echo "No true timer service invocation" >&2; exit 2; fi
grep -Eq '/mmd-h2x-e10-15h-gate-20261219a\.service$' /proc/self/cgroup || { echo "Not the real approved timer service cgroup" >&2; exit 2; }
(
  flock -n 3
  mkdir "$O/timer-triggered"  # no repeat after ANY real invocation; isolated only
  date -u +'%FT%TZ' > "$O/timer-triggered/utc.txt"
  printf '%s\n' "$INVOCATION_ID" > "$O/timer-triggered/invocation.txt"
  # exact ready and independent sampler reviewed before binding,
  # real time/cgroups/gpu/manual/fence/priority rechecked at activation.
  /usr/bin/python3 -Bu "$O/enroll.py" activate > "$O/timer-triggered/activation.json"
) 3>"$O/timer-local.lock"
