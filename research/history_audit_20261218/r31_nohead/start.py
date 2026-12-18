"""Register one existing-systemd CPU sidecar only after higher-priority terminal receipts."""
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

D=Path(__file__).resolve().parent
ROOT=Path.home()/'projects/mmd'
G=1<<30
GUARD=ROOT/'runs/ops/cpu-sidecar-guard-20261217a'
UNIT='mmd-r31-cross-nohead-lb-dual-20261218a.service'
APPROVAL='Sentinel_d0059f40ef7881918bb4da784e37b97f'
CORE=6
MEM=3*G
DISK=int(.20*G)
# Formal 12/15 includes the one synthetic test and all phase/child accounting.
CPU=715
WALL=895


def command(*args,timeout=5):
    return sp.run(args,capture_output=True,text=True,check=True,timeout=timeout).stdout


def read(p):return json.loads(Path(p).read_text())


def sh(p):return sha256(Path(p).read_bytes()).hexdigest()


def exclusive(p,data):
    with p.open('x') as f:json.dump(data,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())


def guard_ready(plan):
    q=read(plan)
    assert q['approval']==APPROVAL
    assert {'OWL','P2E2','R18','Terra','R47'}<=set(q['after'])
    for k,x in q['after'].items():
        p=ROOT/x['terminal']
        assert sh(p)==x['sha256'] and x['verified_terminal_and_release'],k
        u=command('systemctl','--user','show','-p','MainPID','-p','ActiveState',x['unit'])
        u=dict(z.split('=',1) for z in u.splitlines())
        assert u['MainPID']=='0' and u['ActiveState'] not in ('activating','active','deactivating'),(k,u)
    return q


def dispatch(digest,plan):
    assert os.geteuid()!=0 and D==ROOT/'runs/research/r31-cross-nohead-lb-dual-20261218a'
    assert not any((D/f).exists() for f in ('launch.json','terminal.json','claimed','result','service.log'))
    z=read(D/'deployment.json')
    assert sh(D/'deployment.json')==digest and z['approval']==APPROVAL and z['caps']==dict(cpu=720,wall=900,mem=MEM,disk=DISK,gpu=0)
    assert all(sh(D/f)==h for f,h in z['source_files'].items())
    ready=guard_ready(plan)
    with (GUARD/'replay-heavy.lock').open('r+b') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(f,fcntl.LOCK_UN)
    assert command('loginctl','show-user',str(os.getuid()),'-p','Linger','--value').strip()=='yes'
    assert command('systemctl','--user','is-active','mmd-cpu-sidecar-guard-20261217a.service').strip()=='active'
    # Original resource arbiter retains CPU/memory/I/O pressure gates, host reserve, and reservation exclusivity.
    # Don't charge other stages' budgets or borrow any old B-specific PSI exception.
    s=read(GUARD/'state.json')
    for x in ready['after'].values():
        assert x['unit'] not in s['units'],'higher priority reservation not released'
    observe=[]
    b='mmd-astra-codetr-b50-e20-fit.service'
    for _ in range(3):
        q=command('/usr/bin/python3',str(GUARD/'control.py'),'snapshot')
        h=json.loads(q)
        assert h['memory_psi']['some']<1 and h['io_psi']['full']<1 and h['cpu_psi']['some']<4
        bd=command('systemctl','--user','show',b,'-p','ActiveState','-p','ControlGroup','-p','MemoryMax')
        bp=dict(x.split('=',1) for x in bd.splitlines())
        held=0
        if bp['ActiveState']=='active':
            bc=Path('/sys/fs/cgroup')/bp['ControlGroup'].lstrip('/')
            held=max(0,int(bp['MemoryMax'])-int((bc/'memory.current').read_text()))
        tail=sum(max(0,s['units'][u]['memory_ceiling']-p.get('memory',0))
                 for u,p in h['jobs'].items() if u in s['units'])
        assert h['available']-held-tail-MEM>=3*G,'protected memory tail'
        observe.append(dict(at=h['at'],available=h['available'],b_tail=held,peer_tail=tail,
                       psi=[h['cpu_psi']['some'],h['memory_psi']['some'],h['io_psi']['full']]))
        time.sleep(.55)
    res=json.loads(command('/usr/bin/python3',str(GUARD/'control.py'),'reserve',UNIT,'4',str(CORE),'3072','0'))
    exclusive(D/'host-admission.json',dict(observations=observe,reservation=res,predecessors=ready['after']))
    args=['systemd-run','--user','--unit='+UNIT.removesuffix('.service'),'--working-directory='+str(ROOT)]
    for p in ('CPUQuota=100%',f'CPUAffinity={CORE}',f'AllowedCPUs={CORE}',
              'MemoryMax=3G','MemorySwapMax=0',f'RuntimeMaxSec={WALL}',f'LimitCPU={CPU}',
              'Nice=19','IOSchedulingClass=idle','UMask=0077','TasksMax=12','KillMode=control-group',
              'TimeoutStopSec=2s','Restart=no',f'LimitFSIZE={DISK}',
              'StandardOutput=append:'+str(D/'service.log'),'StandardError=append:'+str(D/'service.log')):
        args+=['-p',p]
    args+=['/usr/bin/env','CUDA_VISIBLE_DEVICES=',f'MMD_R31_CORE={CORE}','PYTHONDONTWRITEBYTECODE=1',
           'PYTHONNOUSERSITE=1','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','MKL_NUM_THREADS=1','NUMBA_NUM_THREADS=1',
           'NUMBA_CACHE_DIR='+str(D/'cache'),'/usr/bin/bash',str(D/'service.sh'),str(D)]
    out=command(*args,timeout=15)
    q=dict(outcome='SYSTEMD_ACCEPTED',unit=UNIT,approval=APPROVAL,source=z['source'],manifest_sha=digest,
           caps=z['caps'],started=time.time(),systemd=out,reservation=res)
    exclusive(D/'launch.json',q)
    print(json.dumps(q))


if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('immutable deployment SHA plus signed terminal fence')
    dispatch(sys.argv[1],Path(sys.argv[2]))
