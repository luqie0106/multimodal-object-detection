#!/usr/bin/env bash
set -euo pipefail
D=$1
arm=$2
cg="/sys/fs/cgroup$(sed -n 's/^0:://p' /proc/self/cgroup)"
if [[ -f "$D/terminal.json" || -e "$D/result" || -f "$D/claimed" ]]; then exit 76; fi
(set -o noclobber; printf '%s\n' "${INVOCATION_ID:?}" > "$D/claimed")
exec 9>"$HOME/projects/mmd/runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock"
rc=0
start=$(/bin/date +%s)
if /usr/bin/flock -n 9; then
    /usr/bin/taskset -c 6 "$HOME/projects/mmd/.r45-envs/ltdetr/bin/python" -Bu "$D/run.py" "$arm" "$D/result" || rc=$?
else
    rc=75
fi
/usr/bin/python3 -Bu - "$D" "$rc" "$cg" "$start" "$arm" <<'PY'
import hashlib,json,os,sys,time
from pathlib import Path
D,rc,cg,start,arm=sys.argv[1:];D=Path(D);cg=Path(cg);rc=int(rc)
f=D/'result/complete.json'
read=lambda p:(cg/p).read_text().strip()
cpu={str(a):int(b) for a,b in [v.split() for v in read('cpu.stat').splitlines()]}
table={'r20':240,'r16':360}
usage=cpu['usage_usec']/1e6
elapsed=time.time()-int(start)
mem=int(read('memory.peak'));swapp=read('memory.swap.peak') if (cg/'memory.swap.peak').exists() else read('memory.swap.current')
term=dict(exit_code=rc,outcome='COMPLETE' if rc==0 and f.is_file() else 'ENGINEERING_STOP',
 gpu_s=0,invocation_id=os.environ.get('INVOCATION_ID'),cpu_core_s=usage,elapsed_wall_s=elapsed,
 memory_peak_bytes=mem,swap_peak_bytes=int(swapp),result_sha256=hashlib.sha256(f.read_bytes()).hexdigest() if f.is_file() else None,
 cgroup_events=read('memory.events'),limits={'cpu_s':table[arm],'memory_bytes':3758096384,'swap_bytes':0})
if usage>table[arm] or mem>term['limits']['memory_bytes'] or int(swapp)>0:term['outcome']='RESOURCE_STOP'
q=D/'terminal.tmp'
with q.open('x') as o:
 json.dump(term,o,indent=2);o.flush();os.fsync(o.fileno())
q.rename(D/'terminal.json')
print(json.dumps(term),flush=True)
PY
exit "$rc"
