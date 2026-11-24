#!/usr/bin/env bash
# Launch or resume one Route 2 training run in the background, with logs, exit code and provenance.
# Usage:
#   tools/teammate/run_train.sh start <rgb|rgbdt> <run-name> [extra train_bt.py args ...]
#   tools/teammate/run_train.sh resume <run-name>
# Env overrides: PYTHON, EPOCHS (60), IMGSZ (1024), BATCH (4), WEIGHTS, DATASET, MODALITY (resume)
set -eu
cd "$(dirname "$0")/../.." || exit 1

PYTHON="${PYTHON:-python}"
EPOCHS="${EPOCHS:-60}"
IMGSZ="${IMGSZ:-1024}"
BATCH="${BATCH:-4}"
WEIGHTS="${WEIGHTS:-weights/pretrained/yolo11s.pt}"
WEIGHTS_URL="${WEIGHTS_URL:-https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt}"
DATASET="${DATASET:-datasets/Train2000}"
RUNS="runs/rgbdt"

mode="${1:-}"; shift || true

write_meta() {
  local run_dir="$1"
  {
    echo '{'
    printf ' "phase": "%s",\n' "$mode"
    printf ' "started_local": "%s",\n' "$(date -Is)"
    printf ' "git_branch": "%s",\n' "$(git rev-parse --abbrev-ref HEAD)"
    printf ' "git_commit": "%s",\n' "$(git rev-parse HEAD)"
    printf ' "seed": 0,\n'
    printf ' "epochs": %s, "imgsz": %s, "batch": %s,\n' "$EPOCHS" "$IMGSZ" "$BATCH"
    printf ' "weights": "%s",\n' "$WEIGHTS"
    printf ' "weights_sha256": "%s",\n' "$(sha256sum "$WEIGHTS" | cut -d' ' -f1)"
    printf ' "dataset": "%s"\n' "$DATASET"
    echo '}'
  } > "$run_dir/run_meta.json"
}

launch() {
  local run_dir="$1" script="$2"
  chmod +x "$script"
  nohup bash "$script" > "$run_dir/stdout.log" 2> "$run_dir/stderr.log" &
  echo $! > "$run_dir/launcher.pid"
  echo "pid=$(cat "$run_dir/launcher.pid")"
  echo "stdout=$run_dir/stdout.log"
  echo "stderr=$run_dir/stderr.log"
  echo "launcher=$script"
  echo "meta=$run_dir/run_meta.json"
}

case "$mode" in
  start)
    modality="${1:?modality required: rgb|rgbdt}"; shift
    name="${1:?run name required}"; shift
    run_dir="$RUNS/$name"
    [ -e "$run_dir/args.yaml" ] && { echo "run already exists: $run_dir" >&2; exit 1; }
    mkdir -p "$run_dir"
    write_meta "$run_dir"
    script="$run_dir/launch.sh"
    {
      echo '#!/usr/bin/env bash'
      echo 'cd "$(dirname "$0")/../../.." || exit 1'
      printf '%q -B -u train_bt.py --weights %q --weights-url %q --modality %q --name %q --dataset %q --epochs %q --imgsz %q --batch %q' \
        "$PYTHON" "$WEIGHTS" "$WEIGHTS_URL" "$modality" "$name" "$DATASET" "$EPOCHS" "$IMGSZ" "$BATCH"
      printf ' %q' "$@"
      echo
      echo 'code=$?'
      echo 'echo "$code" > "'"$run_dir"'/exit_code.txt"'
      echo 'exit "$code"'
    } > "$script"
    launch "$run_dir" "$script"
    ;;
  resume)
    name="${1:?run name required}"
    run_dir="$RUNS/$name"
    last="$run_dir/weights/last.pt"
    [ -f "$last" ] || { echo "no checkpoint to resume: $last" >&2; exit 1; }
    write_meta "$run_dir"
    script="$run_dir/resume.sh"
    {
      echo '#!/usr/bin/env bash'
      echo 'cd "$(dirname "$0")/../../.." || exit 1'
      # train_bt.py --resume is a flag: it reloads <run>/weights/last.pt, checks epochs/imgsz/batch against it and needs --stop-file.
      printf '%q -B -u train_bt.py --weights %q --weights-url %q --modality %q --name %q --dataset %q --epochs %q --imgsz %q --batch %q --resume --stop-file %q' \
        "$PYTHON" "$WEIGHTS" "$WEIGHTS_URL" "${MODALITY:-rgbdt}" "$name" "$DATASET" "$EPOCHS" "$IMGSZ" "$BATCH" "$run_dir/stop"
      echo
      echo 'code=$?'
      echo 'echo "$code" > "'"$run_dir"'/exit_code.txt"'
      echo 'exit "$code"'
    } > "$script"
    launch "$run_dir" "$script"
    ;;
  *)
    sed -n '2,7p' "$0"; exit 2 ;;
esac
