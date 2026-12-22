#!/bin/bash
set -euo pipefail
d="$HOME/.local/share/mmd-q-ssd-20261221/truncation-1222/solo/v4"
job="$HOME/.local/share/mmd-q-ssd-20261221/truncation-1222/solo/formal-v4"
py="$HOME/miniconda3/envs/fusion/bin/python"
cd "$HOME/projects/mmd"
test -n "${MMD_QUEUE_RUN_TOKEN:-}"
test -n "${INVOCATION_ID:-}"
grep -q mmd-training-queue.service /proc/self/cgroup
test -e "/proc/self/fd/${MMD_GPU_LOCK_FD:?no R5 GPU lease}"
test "$(stat -Lc '%d:%i' "/proc/self/fd/$MMD_GPU_LOCK_FD")" = "$(stat -Lc '%d:%i' runs/ops/mmd-next-stage-20261209.gpu.lock)"
findmnt -T "$d" -n -o SOURCE | grep -q '/dev/nvme0n1p3'
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$job"
case "$1" in
train)
 if [[ -s "$job/train/training-complete.json" ]]; then test -s "$job/train/step-0700.json"; exit 0; fi
 load=()
 for n in 0700 0600 0500 0400 0300 0200 0100 0032; do
  if [[ -s "$job/train/step-$n.json" ]]; then load=(--load "$job/train/step-$n.pt"); break; fi
 done
 exec "$py" -Bu "$d/r5_formal.py" train --device cuda --out "$job/train" "${load[@]}" ;;
export)
 test -s "$job/train/training-complete.json" && test -s "$job/train/step-0700.json"
 if [[ -s "$job/out/export-complete.json" ]]; then exit 0; fi
 "$py" -Bu "$d/solo.py" export --device cuda --load "$job/train/step-0700.pt" --out "$job/out"
 "$py" -c 'import json,sys,hashlib;from pathlib import Path;p=Path(sys.argv[1]);q=Path(sys.argv[2]);d=json.loads(p.read_text());assert d["images"]==600 and sum(1 for _ in p.parent.glob("*.json.gz"))==600; f=q.open("x");json.dump(dict(outcome="SOLO_E1_TRIPLET_BLIND_EXPORT_COMPLETE",images=600,receipt_sha256=hashlib.sha256(p.read_bytes()).hexdigest()),f);f.close()' "$job/out/export-complete.json" "$job/r5-complete.json" ;;
*) exit 64 ;;
esac
