#!/bin/bash
set -euo pipefail
umask 077
cd "$HOME/projects/mmd"
mode="${1:?araw or wonly}"; d="${2:?independent run directory}"; tag="${3:?exact ready SHA}"
case "$mode" in
 araw) u=mmd-araw-cross-local-20261219a.service; cpu=480; wall=720;;
 wonly) u=mmd-wonly-final-lineage-20261219a.service; cpu=1500; wall=2100;;
 *) exit 64;;
esac
p="$PWD/runs/ops/r45-production-20261207/prodenv/bin/python"
g="$PWD/runs/ops/cpu-sidecar-guard-20261217a"
test -x "$p" && test -d "$d/source" && test ! -e "$d/result" && test ! -e "$d/reservation.json"
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
unset MMD_GPU_LOCK_FD MMD_QUEUE_RUN_TOKEN
systemctl --user is-active --quiet mmd-cpu-sidecar-guard-20261217a.service
core=$(/usr/bin/python3 -Bu - "$mode" "$d" "$tag" "$u" "$cpu" "$wall" <<'PY'
import fcntl,hashlib,json,subprocess,sys
from pathlib import Path
m,x,y,u,c,w=sys.argv[1:];d=Path(x);p=d/'ready.json'; r=json.loads(p.read_bytes())
assert hashlib.sha256(p.read_bytes()).hexdigest()==y and r['study']==m and r['unit']==u and r['core'] in (5,6)
assert r['caps']==dict(cpu_s=int(c),wall_s=int(w),ram_bytes=4<<30,swap_bytes=0,gpu_s=0,disk_bytes=256<<20)
for f,h in r['files'].items():assert hashlib.sha256((d/'source'/f).read_bytes()).hexdigest()==h
sign=json.loads((d/'independent-review.json').read_text())
assert sign['outcome']=='INDEPENDENT_RANK_ARCHIVE_CPU_COLD_PASS' and sign['ready_sha256']==y and sign['study']==m
import sys
sys.path.insert(0,str(d/'source'))
from queue_gate import read_and_require
read_and_require(Path('runs/ops/training-queue/state.json'))
for name in ('runs/ops/mmd-next-stage-20261209.gpu.lock','runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock'):
 with open(name,'r+b') as f:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=5).strip()
print(r['core'])
PY
)
/usr/bin/python3 -Bu "$g/control.py" reserve "$u" 1 "$core" 4096 0 > "$d/reservation.json"
/usr/bin/python3 -Bu "$d/source/queue_gate.py" "$PWD/runs/ops/training-queue/state.json"
systemd-run --user --unit="${u%.service}" --working-directory="$PWD" \
 -pType=exec -pNice=19 -pIOSchedulingClass=idle -pUMask=0077 -pMemoryAccounting=yes \
 -pMemoryMax=4G -pMemorySwapMax=0 -p"AllowedCPUs=$core" -p"CPUAffinity=$core" -pCPUQuota=100% -pOOMPolicy=kill \
 -p"RuntimeMaxSec=$((wall-3))s" -pTimeoutStopSec=3s -pKillMode=control-group -pRestart=no -pTasksMax=24 \
 -pLimitFSIZE=268435456 -p"LimitCPU=$cpu" -p"StandardOutput=append:$d/stdout.log" -p"StandardError=append:$d/stderr.log" \
 --setenv=CUDA_VISIBLE_DEVICES= --setenv=PYTHONDONTWRITEBYTECODE=1 --setenv=OMP_NUM_THREADS=1 \
 --setenv=MKL_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 --setenv=NUMBA_NUM_THREADS=1 --setenv="NUMBA_CACHE_DIR=$d/numba-cache" \
 /usr/bin/taskset -c "$core" "$p" -Bu "$d/source/run_archive.py" "$mode" "$d" "$tag"
