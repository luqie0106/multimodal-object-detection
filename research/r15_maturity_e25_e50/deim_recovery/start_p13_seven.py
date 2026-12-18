"""Bounded native one-core sidecar; never edits the GPU FIFO."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

R=Path.home()/'projects/mmd'
D=Path(__file__).resolve().parent
UNIT='mmd-r15-deim-p13-seven-20261218a.service'
GUARD=R/'runs/ops/cpu-sidecar-guard-20261217a'
MEM=R/'runs/ops/recovery-memory-v1-20261218a/admission.py'
G=1<<30
OWNER='Sentinel_e683a8d943d48191bb9b651c7ffb5c6f'
CPU=840
WALL=1080


def rd(p):return json.loads(Path(p).read_bytes())
def h(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def call(*x):return subprocess.run(x,check=True,capture_output=True,text=True,timeout=12).stdout
def psi(f):
    return {r.split()[0]:float(r.split()[1].split('=')[1]) for r in Path('/proc/pressure',f).read_text().splitlines()}
def props(unit,*k):return dict(l.split('=',1) for l in call('systemctl','--user','show',unit,*['-p'+z for z in k]).splitlines() if '=' in l)
def own_units():
    rows=call('systemctl','--user','list-units','--type=service','--state=running,activating','--no-legend','--plain')
    return [v.split()[0] for v in rows.splitlines() if v.split()]
def atom(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
def run(mode,pin):
    m=D/'deployment.json'
    x=rd(m)
    if h(m)!=pin or x['owner']!=OWNER or x['scope']!='ONLY_ONE_P13E2_SEVEN_FROZEN_ARMS':
        raise ValueError('requires pinned exact scope')
    for n,q in x['source'].items():
        if h(D/n)!=q:raise ValueError('changed source: '+n)
    if any((D/n).exists() for n in ('output','release.json','launch.json','service.log')):
        raise ValueError('scorer already dispatched; no retries')
    sp=importlib.util.spec_from_file_location('reuse_host_resource_guard',MEM)
    w=importlib.util.module_from_spec(sp);sp.loader.exec_module(w)
    s=w.snapshot()
    memory_tail=0;active=[]
    units=own_units()
    for unit in units:
        # Do not count the always-running scheduler daemon itself as a second
        # training child. Its resident cost is already in MemAvailable, and
        # actual live systemd training units are reserved individually below.
        if unit=='mmd-training-queue.service':continue
        if unit.startswith('mmd-') and any(s in unit for s in ('-fit.','-train','-formal','phase','medoid','realhs','production')):
            d=props(unit,'MemoryCurrent','MemoryMax','MemorySwapCurrent','MainPID')
            if not d.get('MemoryCurrent','').isdigit() or not d.get('MemoryMax','').isdigit() or not d.get('MemorySwapCurrent','').isdigit():
                raise ValueError('Cannot bound an actual live task memory tail: '+unit)
            a,b,wc=(int(d[k]) for k in ('MemoryCurrent','MemoryMax','MemorySwapCurrent'))
            t=max(0,b-a);active.append(dict(unit=unit,current=a,cap=b,tail=t,swap_current=wc))
            memory_tail+=t
    state=rd(R/'runs/ops/training-queue/state.json')
    running_production=[t['spec']['id'] for t in state['tasks'] if t['status']=='running'
                        and ('/runs/production/' in t['spec']['directory'] or any(k in t['spec']['id'].lower() for k in ('realhs','medoid','production')))]
    cpu,io=psi('cpu'),psi('io')
    tail=s['sidecar_memory_tail']+memory_tail; avail=s['available']-tail-4*G
    why=[]
    if cpu['some']>=4 or io['full']>=1 or s['some']>=1 or s['full']>=.2:
        why.append('existing PSI admission, no competing game/training')
    if avail<3*G:why.append('after all active reservation tails, host floor <3 GiB')
    if running_production:why.append('active separately approved production has priority')
    if shutil.disk_usage(D).free<600_000_000:why.append('no safe independent output space')
    if 'mmd-wbf-stage2-p2-reference-20261218a.service' in units or any(k in n for n in units for k in ('r15-deim-p13-seven','mature','owlvp','ovlp')):
        why.append('another coordinated heavy CPU study is active')
    z=dict(allowed=not why,pressure_cpu=cpu,pressure_io=io,host_memory=s,known_active_gpu_tails=active,
           projected_available_bytes=avail,running_production=running_production,stop=why,limit=4*G)
    print(json.dumps(z),flush=True)
    if mode=='plan':return int(bool(why))
    if why:raise ValueError('do not start against active protection: '+str(why))
    lk=GUARD/'replay-heavy.lock'
    call('/usr/bin/flock','-n',str(lk),'/usr/bin/true')
    r=json.loads(call('/usr/bin/python3','-Bu',str(GUARD/'control.py'),'reserve',UNIT,'4','6','4096','0'))
    k=R/'runs/research/r15-maturity-deim-import-recovery-20261218a/complete.json'
    rel=dict(action='single_p13_maturity_replay_no_production',source_sha256=h(D/'p13_seven_formal.py'),
       input_terminal=h(k),owner_authorization=OWNER,cpu_limit_s=CPU,wall_limit_s=WALL,deployment_sha256=pin,
       service_cgroup_path=f'/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/app.slice/{UNIT}')
    atom(D/'release.json',rel)
    c=['systemd-run','--user','--unit='+UNIT.removesuffix('.service'),'--working-directory='+str(R)]
    for p in ('CPUQuota=100%','CPUAffinity=6','MemoryMax=4G','MemorySwapMax=0','RuntimeMaxSec=1080',
         'LimitCPU=840','Nice=19','IOSchedulingClass=idle','KillMode=control-group','TimeoutStopSec=4',
         'UMask=0077','StandardOutput=append:'+str(D/'service.log'),'StandardError=append:'+str(D/'service.log')):c+=['-p',p]
    c+=['/usr/bin/env','CUDA_VISIBLE_DEVICES=','OPENBLAS_NUM_THREADS=1','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1',
        'NUMEXPR_NUM_THREADS=1','PYTHONDONTWRITEBYTECODE=1','PYTHONNOUSERSITE=1','/usr/bin/flock','-n',str(lk),
        str(R/'runs/ops/r45-production-20261207/prodenv/bin/python'),'-Bu',str(D/'p13_seven_formal.py'),
        '--release',str(D/'release.json'),'--out',str(D/'output')]
    p=subprocess.run(c,check=True,capture_output=True,text=True)
    atom(D/'launch.json',dict(admission=z,reservation=r,launch=p.stderr.strip(),unit=UNIT,scope=x['scope'],
         launch_time=time.time(),source_sha=pin,new_GPU=0))
    print(p.stderr.strip() or p.stdout)
    return 0

if __name__=='__main__':
    if len(sys.argv)!=3 or sys.argv[1] not in ('plan','start'):raise SystemExit('plan/start exact local signed SHA')
    raise SystemExit(run(*sys.argv[1:]))
