#!/usr/bin/env bash
set -euo pipefail
cd /home/luqie/projects/mmd
out=runs/ops/ecdet-closeout-fusion-20261210
python3 -c 'import json; assert json.load(open("runs/ops/ecdet-closeout-fusion-20261210/closeout.json"))["status"]=="verified"'
mkdir -p "$out/source"
cp /tmp/ecdet_fusion_20261210.py "$out/source/run.py"
cat > "$out/source/job.sh" <<'JOB'
#!/usr/bin/env bash
set +e
cd /home/luqie/projects/mmd
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
runs/ops/r45-production-20261207/prodenv/bin/python -B runs/ops/ecdet-closeout-fusion-20261210/source/run.py --root /home/luqie/projects/mmd --out /home/luqie/projects/mmd/runs/ops/ecdet-closeout-fusion-20261210/results --workers 2 >runs/ops/ecdet-closeout-fusion-20261210/stdout.log 2>runs/ops/ecdet-closeout-fusion-20261210/stderr.log
code=$?
printf '%s\n' "$code" >runs/ops/ecdet-closeout-fusion-20261210/exit_code.txt
exit "$code"
JOB
systemd-run --user --unit=mmd-ecdet-fusion-20261210 --property=Nice=19 --property=MemoryMax=8G --property=MemorySwapMax=0 /bin/bash /home/luqie/projects/mmd/"$out/source/job.sh"
