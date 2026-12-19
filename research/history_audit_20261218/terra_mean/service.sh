#!/usr/bin/env bash
set -euo pipefail
D=$1
cg="/sys/fs/cgroup$(sed -n 's/^0:://p' /proc/self/cgroup)"
if [[ -e "$D/terminal.json" || -e "$D/result" || -e "$D/claimed" ]]; then exit 76; fi
(set -o noclobber; printf '%s\n' "${INVOCATION_ID:?}" > "$D/claimed")
exec 9>"$HOME/projects/mmd/runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock"
r=0
start=$(date +%s)
if flock -n 9; then
    "$HOME/projects/mmd/.r45-envs/ltdetr/bin/python" -Bu "$D/run.py" "$D/result" || r=$?
else
    r=75
fi
/usr/bin/python3 -Bu - "$D" "$r" "$cg" "$start" <<'PY'
import hashlib,json,os,sys,time
from pathlib import Path
D,raw,cg,t=sys.argv[1:];D=Path(D);cg=Path(cg);rc=int(raw)
result=D/'result/complete.json'
read=lambda p:(cg/p).read_text().strip()
usage=int(dict(x.split() for x in read('cpu.stat').splitlines())['usage_usec'])/1e6+8.
wall=time.time()-int(t)+8.;mem=int(read('memory.peak'))
swap=int(read('memory.swap.peak') if (cg/'memory.swap.peak').exists() else read('memory.swap.current'))
size=sum(max(p.stat().st_size,512*p.stat().st_blocks) for p in D.rglob('*') if p.is_file())
try: actual=json.loads(result.read_bytes()).get('status')=='COMPLETE'
except (OSError,ValueError,AttributeError):actual=False
out='COMPLETE' if rc==0 and actual else 'ENGINEERING_STOP'
if usage>600 or wall>720 or mem>(3<<30) or swap>0 or size>int(.15*(1<<30)):
 out='RESOURCE_STOP';rc=70
if rc==0 and out!='COMPLETE':rc=70
a=dict(outcome=out,exit_code=rc,approval='Sentinel_9ebaa5b415c0819195703a5d05da11b8',
       source=json.loads((D/'deployment.json').read_text())['source'],invocation_id=os.environ.get('INVOCATION_ID'),
       cpu_core_s=usage,wall_s=wall,memory_peak_bytes=mem,swap_peak_bytes=swap,gpu_s=0,disk_bytes=size,
       result_sha256=hashlib.sha256(result.read_bytes()).hexdigest() if result.is_file() else None)
p=D/'terminal.tmp'
with p.open('x') as f:json.dump(a,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
os.link(p,D/'terminal.json');p.unlink()
fd=os.open(D,os.O_RDONLY|os.O_DIRECTORY)
try:os.fsync(fd)
finally:os.close(fd)
print(json.dumps(a),flush=True)
raise SystemExit(rc)
PY
