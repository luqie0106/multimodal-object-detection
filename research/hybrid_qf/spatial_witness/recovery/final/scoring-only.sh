#!/usr/bin/env bash
set -euo pipefail
J="$(realpath "$1")"
cd "$HOME/projects/mmd"
G="$PWD/runs/ops/cpu-sidecar-guard-20261217a"
PY="$PWD/runs/ops/r45-production-20261207/prodenv/bin/python"
[[ "${CUDA_VISIBLE_DEVICES-unset}" == "" && ! -e "$J/report.json" && ! -e "$J/scoring-only.started" ]]
exec 9<>"$G/replay-heavy.lock"
flock -n 9
date -u +'%FT%TZ' > "$J/scoring-only.started"
start="$(cut -f1 -d' ' /proc/uptime)"
record() {
 local rc="$?" rel cg
 rel="$(awk -F: '$1=="0"{print $3}' /proc/self/cgroup)"
 cg="/sys/fs/cgroup$rel"
 /usr/bin/python3 - "$rc" "$J" "$cg" "$start" <<'PY'
import hashlib,json,sys,time
from pathlib import Path
rc=int(sys.argv[1]);j=Path(sys.argv[2]);cg=Path(sys.argv[3])
prior=json.loads((j/'cpu-tail.complete.json').read_text())['aggregate']
cpu=int(dict((s.split() for s in (cg/'cpu.stat').read_text().splitlines()))['usage_usec'])/1e6
wall=float(Path('/proc/uptime').read_text().split()[0])-float(sys.argv[4])
report=j/'report.json'
disk=sum(p.stat().st_size for p in j.rglob('*') if p.is_file() and not p.is_symlink()) + 45177
actual=dict(cpu_s=prior['cpu_s']+cpu,wall_s=prior['wall_s']+wall,gpu_s=prior['gpu_s'],disk_bytes=disk)
if actual['cpu_s']>720 or actual['wall_s']>1200 or disk>180<<20 or int((cg/'memory.swap.peak').read_text()):
    rc=2
out=dict(outcome='COMPLETE' if rc==0 and report.is_file() else 'ENGINEERING_STOP',exit_code=rc,wall_s=wall,cpu_core_s=cpu,gpu_added_s=0,
         memory_peak=int((cg/'memory.peak').read_text()),swap_peak=int((cg/'memory.swap.peak').read_text()),
         aggregate=actual,report_sha=hashlib.sha256(report.read_bytes()).hexdigest() if rc==0 and report.is_file() else None,
         preserves_original_complete=True,no_h600=True,no_test=True,no_production=True,finished=time.time())
p=j/'scoring-only.complete.json';t=j/'scoring-only.complete.part'
with t.open('x') as f:json.dump(out,f,indent=2);f.write('\n')
assert not p.exists()
t.rename(p)
PY
 return "$rc"
}
trap record EXIT
ulimit -t 578
ulimit -f 524288
export PYTHONPATH="$PWD/runs/research/ap-preservation-a-20261216a"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$PY" -Bu "$J/scoring-only.py" "$J"
