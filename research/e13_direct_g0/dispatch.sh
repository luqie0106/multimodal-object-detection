#!/usr/bin/env bash
# Sole TX operator only after signed independent review, real upstream COMPLETE and a protected CPU tail window.
set -euo pipefail
umask 077
root="$HOME/projects/mmd"
b="$root/runs/research/e13-direct-g0-20261219a"
g="$root/runs/ops/cpu-sidecar-guard-20261217a"
u=mmd-e13-direct-g0-20261219a.service
cd "$root"
test ! -e "$b/result" && test ! -e "$b/reservation.json"
test -s "$b/independent-review.json" && test -s "$b/sole-window.json"
(cd "$b/source" && sha256sum --strict --quiet -c WORKLOAD_SHA256SUMS)
systemctl --user is-active --quiet mmd-cpu-sidecar-guard-20261217a.service
/usr/bin/python3 - "$b" "$g" "$u" <<'PY'
from pathlib import Path
import fcntl,hashlib,json,os,sys,time
b,g,u=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
p=b/'permit.json'
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
rd=lambda p:json.loads(p.read_text())
review=rd(b/'independent-review.json');w=rd(b/'sole-window.json')
now=time.time()
scope='E13_PREREGISTERED_SAME_SEAT_G0_DIRECT_IOU_NO_PREFIX'
approval='Sentinel_2ac20d4c2b608191915b960787eb6693'
assert (review['outcome']=='INDEPENDENT_PASS_E13_G0_CONTROL' and review['scope']==scope and review['approval']==approval
    and review['source_sha256']==sha(b/'source/direct.py') and review['dispatcher_sha256']==sha(b/'source/dispatch.sh'))
assert w['scope']==scope and w['unit']==u and w['approved_existing_priority_clearance'] is True
assert w['not_before_epoch_s']<=now<=w['latest_start_epoch_s'] and w['hard_clear_epoch_s']-now>=502
q=rd(Path('runs/ops/training-queue/state.json'))
assert q['paused'] and not q.get('release_fence') and not any(x['status']=='running' for x in q['tasks'])
old=Path('runs/research/e13-fixed-list-20261219a/result')
done=rd(old/'terminal.json');report=old/'report.json';seal=old/'label-free-seal.json'
assert done['outcome']=='COMPLETE' and done['report_sha256']==sha(report)
assert rd(report)['seal_sha256']==sha(seal) and rd(report)['outcome']=='COMPLETE_E1_E3'
assert all('G' in x['arms'] for x in rd(report)['pool'].values())
with (g/'replay-heavy.lock').open('r+b') as f:
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
z=dict(unit=u,scope=scope,approval=approval,out=str(b/'result'),source_sha256=review['source_sha256'],
       old_terminal_sha256=sha(old/'terminal.json'),old_report_sha256=sha(report),old_seal_sha256=sha(seal),
       limits=dict(cpu_s=300,wall_s=480,ram=4<<30,disk=192<<20,swap=0,gpu=0))
if p.exists():
    assert rd(p)==z,'already sealed, changed original input'
else:
    with p.open('x') as f:
        f.write(json.dumps(z,sort_keys=True)+'\n');f.flush();os.fsync(f.fileno())
PY
apps=$(timeout 6s nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
test -z "$apps" || test "$apps" = 'No running processes found'
proof=$(timeout 12s /usr/bin/python3 "$g/control.py" reserve "$u" 4 6 4096 0)
( set -o noclobber; printf '%s\n' "$proof" > "$b/reservation.json" )
/usr/bin/python3 - "$b/sole-window.json" <<'PY_CHECK'
import json,sys,time
p=json.load(open(sys.argv[1]));t=time.time()
assert t<=p['latest_start_epoch_s'] and p['hard_clear_epoch_s']-t>=488,'CPU window expired prior to systemd'
PY_CHECK
systemd-run --user --unit="${u%.service}" --working-directory="$root" \
  -pType=exec -pNice=19 -pIOSchedulingClass=idle -pUMask=0077 -pKillMode=control-group \
  -pMemoryHigh=3G -pMemoryMax=4G -pMemorySwapMax=0 -pMemoryAccounting=yes \
  -pCPUAccounting=yes -pCPUQuota=100% -pAllowedCPUs=6 -pCPUAffinity=6 -pRuntimeMaxSec=480 \
  -pLimitCPU=300 -pLimitFSIZE=192937984 -pTimeoutStopSec=5 -pOOMPolicy=kill -pRestart=no \
  -p"StandardOutput=append:$b/run.log" -p"StandardError=append:$b/run.log" \
  --setenv=CUDA_VISIBLE_DEVICES= --setenv=OMP_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 \
  --setenv=OPENBLAS_NUM_THREADS=1 --setenv=NUMEXPR_NUM_THREADS=1 --setenv=NUMBA_NUM_THREADS=1 \
  --setenv=PYTHONDONTWRITEBYTECODE=1 --setenv=PYTHONNOUSERSITE=1 \
  /usr/bin/taskset -c 6 "$root/runs/ops/r45-production-20261207/prodenv/bin/python" -Bu \
  "$b/source/direct.py" --permit "$b/permit.json" --out "$b/result"
