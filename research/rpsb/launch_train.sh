#!/usr/bin/env bash
set -uo pipefail
# RPSB / RGB-only formal training on Tianxuan. Env: RUN (dir name under runs/ops/rpsb-train-20261208), ARM (rpsb|rgb),
# EPOCHS, EXTRA (e.g. "--resume --smoke-images 64 --stop-after 1"). Logs separate; exit code persisted (75 = paused).
repo=/home/luqie/projects/mmd
run="$repo/runs/ops/rpsb-train-20261208/${RUN:?RUN required}"
mkdir -p "$run/logs"
# Gate: the RGB-only formal arm may start only after the RPSB arm's export + score + archive completed (post_train.sh writes
# post-rpsb/current/complete). On a failed post step post_train.sh keeps the scene and blocks, so this waits instead of skipping.
if [[ ${ARM} == rgb && ${RUN} == rgb-60 ]]; then
  gate="$repo/runs/ops/rpsb-train-20261208/post-rpsb/current/complete"
  until [[ -e $gate ]]; do echo "waiting for RPSB post-processing: $gate" >> "$run/logs/gate.log"; sleep 60; done
fi
date -Is >> "$run/logs/started.txt"
git -C "$repo" rev-parse HEAD >> "$run/logs/repository_commit.txt"
cd "$repo" || exit 72
set +e
nice -n 5 env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$repo" \
  "$repo/.r45-envs/ltdetr/bin/python" -B -u research/rpsb_train.py --root "$repo" --run "$run" --arm "${ARM:?ARM required}" \
  --epochs "${EPOCHS:-60}" ${EXTRA:-} >> "$run/logs/stdout.log" 2>> "$run/logs/stderr.log"
code=$?
echo "$code" > "$run/logs/exit_code.txt"
date -Is >> "$run/logs/ended.txt"
exit "$code"
