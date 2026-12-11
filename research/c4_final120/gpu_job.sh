#!/usr/bin/env bash
set -euo pipefail

mode=$1
job=$(realpath "$2")
base=/root/autodl-tmp
assets=$base/r39-assets
run=$job/train
py=$base/dfine_work/venv/bin/python
logs=$job/logs
mkdir -p "$logs"
trap 'code=$?; printf "%s\n" "$code" > "$logs/$mode.exit"' EXIT

cd "$job/source"
export PYTHONDONTWRITEBYTECODE=1
exec 9>"$base/.mmd-gpu.lock"
flock -n 9
common=(--final120 --src "$assets/DEIM"
    --archive "$assets/DEIM-09d35d53d39ee3145a1e61e3a989b28b9468d1dd.zip"
    --weights "$assets/deim_dfine_hgnetv2_x_obj2coco_24e.pth"
    --images "$base/mmd/datasets/Train2000/visible"
    --train-ann "$base/dfine_work/coco/train.json"
    --val-ann "$base/dfine_work/coco/val.json"
    --run "$run" --batch-size 2 --accumulate 8 --workers 4 --threads 2)

stage() {
    local name=$1 code=0
    shift
    "$@" >"$logs/$name.stdout.log" 2>"$logs/$name.stderr.log" || code=$?
    printf '%s\n' "$code" >"$logs/$name.exit"
    return "$code"
}

case "$mode" in
    admission)
        code=0
        stage fit-e101 "$py" r39_c4.py fit "${common[@]}" --device cuda:0 \
            --checkpoint "$base/r39-runs/c4-rgb1024/epoch100.pth" --stop-after-epoch 101 || code=$?
        if [ "$code" -ne 75 ]; then
            printf 'Expected checkpoint-boundary exit 75, got %s\n' "$code" >&2
            exit 1
        fi
        stage restore-e101 "$py" r39_c4.py fit "${common[@]}" --device cuda:0 --resume --check-resume
        stage export-e101 "$py" r39_c4.py collect "${common[@]}" --device cuda:0 \
            --preview --output "$job/admission-H600"
        ;;
    formal)
        stage fit-e120 "$py" r39_c4.py fit "${common[@]}" --device cuda:0 --resume
        stage export-e120 "$py" r39_c4.py collect "${common[@]}" --device cuda:0 \
            --resume --checkpoint "$run/epoch120.pth" --output "$job/Final120-H600"
        stage native-e120 "$py" r39_c4.py native_score --final120 --output "$job/Final120-H600"
        ;;
    *)
        printf 'Expected admission or formal, got %s\n' "$mode" >&2
        exit 2
        ;;
esac