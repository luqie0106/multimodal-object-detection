#!/usr/bin/env bash
set -uo pipefail
# Post-training chain for one arm: export (fixed Final60 EMA, H600) -> score -> archive.
# Called by formal_chain.sh as `ARM=<rpsb|rgb> bash post_train.sh`. It NEVER returns non-zero on a failed stage: it keeps the
# attempt directory, writes FAILED-attempt-NN.json, and blocks until $pb/retry exists (then retries in a new attempt dir).
# So the chain cannot start the next training arm until export, scoring and archiving all succeeded.
repo=/home/luqie/projects/mmd
B=${POST_BASE:-$repo/runs/ops/rpsb-train-20261208}
arm=${ARM:?ARM required}
if [[ $arm == rpsb ]]; then default_run=$B/rpsb-60; else default_run=$B/rgb-60; fi
run=${TRAIN_RUN:-$default_run}
pb=$B/post-$arm
py=$repo/.r45-envs/ltdetr/bin/python
mkdir -p "$pb"
cd "$repo" || exit 72

stage() {  # name, then command; logs separate, exit code persisted
  local name=$1; shift
  "$@" > "$a/$name.stdout.log" 2> "$a/$name.stderr.log"
  local c=$?
  echo "$c" > "$a/$name.exit_code.txt"
  return $c
}

n=0
while true; do
  n=$((n+1)); a=$pb/attempt-$(printf %02d $n)
  [[ -e $a ]] && continue
  mkdir -p "$a"; date -Is > "$a/started.txt"; git -C "$repo" rev-parse HEAD > "$a/repository_commit.txt"
  sha256sum research/rpsb_post_export.py research/rpsb_post_score.py research/rpsb_train.py > "$a/source_sha256.txt"
  failed=""
  stage export nice -n 5 env CUDA_VISIBLE_DEVICES="${POST_CUDA-0}" OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$repo" \
        "$py" -B -u research/rpsb_post_export.py --root "$repo" --arm "$arm" --run "$run" --out "$a/export" ${EXPORT_EXTRA:-} || failed=export
  if [[ -z $failed ]]; then
    rp=""; [[ $arm == rgb && -e $B/post-rpsb/current/export ]] && rp="--rpsb-exports $B/post-rpsb/current/export"
    stage score nice -n 10 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$repo" \
          "$py" -B -u research/rpsb_post_score.py --root "$repo" --arm "$arm" --exports "$a/export" $rp --out "$a/score/score.json" ${SCORE_EXTRA:-} || failed=score
  fi
  if [[ -z $failed ]]; then
    stage archive bash -c "
      set -e; mkdir -p $a/archive
      cp $a/score/score.json $a/archive/score.json
      for m in $a/export/*/; do b=\$(basename \$m); [ -f \$m/report.json ] && cp \$m/report.json $a/archive/export-\$b-report.json; done
      cp $run/complete.json $run/recipe.json $a/archive/
      (cd $a && sha256sum export/*/candidates.json.gz score/score.json $run/final-ema.pth $run/complete.json) > $a/archive/SHA256SUMS
      ln -sfn $a $pb/current" || failed=archive
  fi
  if [[ -z $failed ]]; then
    date -Is > "$a/ended.txt"; echo 0 > "$a/exit_code.txt"; echo complete > "$a/complete"
    echo "post $arm complete: $a"; exit 0
  fi
  code=$(cat "$a/$failed.exit_code.txt" 2>/dev/null)
  date -Is > "$a/ended.txt"; echo "$code" > "$a/exit_code.txt"
  python3 - "$a" "$failed" "$code" "$pb/FAILED-attempt-$(printf %02d $n).json" <<'PY'
import json, sys, time
a, stage, code, dest = sys.argv[1:5]
try:
    tail = open(f"{a}/{stage}.stderr.log", errors="replace").read()[-3000:]
except OSError:
    tail = ""
json.dump({"attempt_dir": a, "failed_stage": stage, "exit_code": code, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "stderr_tail": tail, "state": "scene preserved; blocked until <post dir>/retry exists; next training arm NOT started"},
          open(dest, "w"), indent=1)
PY
  echo "post $arm FAILED at $failed (exit $code); waiting for $pb/retry" >&2
  while [[ ! -e $pb/retry ]]; do sleep 30; done
  rm -f "$pb/retry"
done
