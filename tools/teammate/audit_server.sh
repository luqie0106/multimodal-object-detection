#!/usr/bin/env bash
# Read-only server audit for Route 2. Prints an inventory; changes nothing.
set -u
cd "$(dirname "$0")/../.." || exit 1

echo "===== host ====="
hostname; date -Is; uname -sr

echo "===== gpu ====="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi -L
  nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu --format=csv,noheader
  echo "-- running compute apps --"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
else
  echo "MISSING nvidia-smi"
fi
command -v nvcc >/dev/null 2>&1 && nvcc --version | tail -2 || echo "no nvcc"

echo "===== cpu / memory / disk ====="
nproc
free -g | head -3
df -h . | tail -1

echo "===== python / torch ====="
command -v python && python -V
python - <<'PY'
try:
    import torch
    print("torch", torch.__version__, "| cuda", torch.version.cuda,
          "| available", torch.cuda.is_available(), "| devices", torch.cuda.device_count())
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print("gpu", p.name, round(p.total_memory / 2**30, 1), "GiB | sm", f"{p.major}.{p.minor}")
except Exception as exc:
    print("torch import failed:", exc)
PY
python -m pip show ultralytics 2>/dev/null | head -3 || echo "ultralytics not installed (expected until setup)"

echo "===== repo ====="
git rev-parse --abbrev-ref HEAD 2>/dev/null || echo "not a git repo"
git rev-parse HEAD 2>/dev/null
git status --porcelain 2>/dev/null | head -10

echo "===== data ====="
for d in datasets datasets/Train2000 datasets/Test1000 weights weights/pretrained .e02-split; do
  if [ -e "$d" ]; then echo "present $d"; else echo "MISSING $d"; fi
done
if [ -d datasets/Train2000 ]; then
  for m in visible infrared depth labels; do
    printf 'Train2000/%s: ' "$m"
    [ -d "datasets/Train2000/$m" ] && ls -1 "datasets/Train2000/$m" | wc -l || echo MISSING
  done
fi
[ -d datasets/Test1000/visible ] && printf 'Test1000/visible: ' && ls -1 datasets/Test1000/visible | wc -l

echo "===== weights ====="
for f in weights/pretrained/*.pt; do [ -e "$f" ] && sha256sum "$f"; done

echo "===== fixed split ====="
[ -d .e02-split ] && sha256sum .e02-split/multimodal_70_30.yaml .e02-split/multimodal_train_70.txt .e02-split/multimodal_val_30.txt

echo "===== other jobs ====="
ps -eo pid,etime,pcpu,pmem,args --sort=-pcpu | grep -E 'python|yolo' | grep -v grep | head -20

echo "===== done ====="
