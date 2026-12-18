"""One production-independent FIFO item; only native family ports and hold-out bank export."""
import fcntl
import json
from hashlib import sha256
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import monotonic, time

D=Path(__file__).resolve().parent
R=Path.home()/'projects/mmd'
PLAN=D/'plan.json'
GPU=R/'runs/ops/mmd-next-stage-20261209.gpu.lock'
MEM=R/'runs/ops/recovery-memory-v1-20261218a'
Q=R/'runs/ops/training-queue/state.json'
IDENT='r15-maturity-deim-import-recovery-20261218a'
UNIT='mmd-'+IDENT
P1=R/'runs/research/clean1400-base-s0-20261218a/terminal.json'
P2=R/'runs/research/wbf-stage2-p2-reference-20261218a/complete.json'
P1_UNIT='mmd-clean1400-base-s0-20261218a.service'
P2_UNIT='mmd-wbf-stage2-p2-reference-20261218a.service'
OLD_SHARED=R/'runs/research/astra-codino-prep-20261217a/v5-fused-msda'
def verify_predecessors(s,old):
    if digest(P1)!=s['P1_sha256'] or read(P1)['outcome']!='THREE_LOCKED_BASES_SCORED':
        raise RuntimeError('P1 actual terminal mismatch')
    if digest(P2)!=s['P2_sha256'] or read(P2)['state']!='COMPLETE_APPROVED_P2_ONLY':
        raise RuntimeError('P2 corrected formal score required')
    side=R/'runs/ops/cpu-sidecar-guard-20261217a'
    with (side/'reserve.lock').open('r') as fd:
        fcntl.flock(fd,fcntl.LOCK_SH)
        g=read(side/'state.json')['units']
        for n in (P1_UNIT,P2_UNIT):
            o=old.call('systemctl','--user','show',n,'-p','ActiveState','-p','ControlGroup','-p','MainPID','-p','ControlPID',ok=False)
            st=dict(x.split('=',1) for x in o.stdout.splitlines() if '=' in x)
            if not old.drained(st,[st.get('ControlGroup')]) or st.get('MainPID')!='0' or st.get('ControlPID')!='0':
                raise RuntimeError('CPU predecessor still active')
            # Exact existing expiry rule; unlike reserve() we issue no fake registration
            # and do not edit the legacy JSON. hostcheck independently requires zero tails.
            if n in g and time()-g[n]['reserved_at']<120:
                raise RuntimeError('CPU predecessor effective reservation still active')

def digest(s): return sha256(s.read_bytes()).hexdigest()
def read(s):return json.loads(s.read_text())
def emit(p,d):
    with p.open('x') as f: json.dump(d,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def hostcheck(d):
    sys.path.insert(0,str(MEM))
    from admission import G, plan, snapshot
    s=snapshot()
    if s['sidecar_memory_tail']!=0:
        raise RuntimeError('CPU-sidecar memory tails still present; release waits')
    e=plan(s,memory_limit=d['limits']['ram_bytes'],minimum_memory=6*G,swap_limit=0,requested_swap=0)
    if not e or e['swap_max']!=0: raise RuntimeError('host memory/pressure or no-swap admission')
    return s,e
def service(deadline):
    p=read(PLAN)
    os.umask(0o077)
    taken={}
    def total_disk():
        former=R/'runs/research/r15-maturity-e25-e50-20261218a'
        return sum(x.stat().st_size for a in (D,former) for x in a.rglob('*') if x.is_file())
    assert total_disk()<.30*(1<<30)
    for family in ('deim',):
        entry={}
        taken[family]=entry
        for epoch in (100,25,50):
            if monotonic()>deadline-12:break
            d=D/('exports/'+family+f'-e{epoch}'+('-witness' if epoch==100 else ''))
            cmd=[str(R/p[family]['python']),'-Bu',str(D/'export.py'),family,'--epoch',str(epoch),
                 '--out',str(d),'--deadline',str(deadline)]
            q=subprocess.run(cmd,timeout=max(1,deadline-monotonic()-3))
            entry[str(epoch)]=dict(child_return=q.returncode,receipt_sha256=digest(d/'terminal.json') if (d/'terminal.json').is_file() else None)
            if q.returncode!=0 or not entry[str(epoch)]['receipt_sha256']:break
            if total_disk()>.30*(1<<30):
                raise OSError('output budget crossed')
    success=sum(1 for f in taken.values() for e,r in f.items() if e!='100' and r['child_return']==0)
    u=resource.getrusage(resource.RUSAGE_SELF);c=resource.getrusage(resource.RUSAGE_CHILDREN)
    emit(D/'service.json',dict(status=('SEALED_DEIM_TWO' if success==2 else 'SEALED_PARTIAL' if success else 'ENGINEERING_STOP'),
            sealed_endpoints=success,stages=taken,cpu_s=u.ru_utime+u.ru_stime+c.ru_utime+c.ru_stime,
            gpu_no_training=True,no_test1000=True,disk_bytes_both_attempts=total_disk()))
    return 0 if success==2 else 77
def dispatch(expected):
    t0=monotonic(); p=read(PLAN); ds=D/'deployment.json'; z=read(ds)
    if digest(ds)!=expected or p['id']!=IDENT or p['approval']!=z['approval'] or z['execution_order']!=p['execution_order']:
        raise ValueError('mismatched frozen owner deployment')
    for s,h in z['staged_sha256'].items(): assert digest(D/s)==h
    prior=R/'runs/research/r15-maturity-e25-e50-20261218a/complete.json'
    assert digest(prior)==p['charged_attempt_1']['original_completion_sha256']
    assert read(prior)['status']=='ENGINEERING_STOP' and read(prior)['verified_gpu_release'] is True
    assert read(D/'cpu-preflight.json')['outcome']=='PASS_REAL_PINNED_IMPORT_CLOSURE_CPU_ONLY'
    sys.path.insert(0,str(OLD_SHARED))
    import isolate_a as old # existing checked immutable lease/drain helper, no torch import here
    verify_predecessors(z,old)
    me,=[t for t in read(Q)['tasks'] if t['spec']['id']==IDENT]
    assert me['status']=='running' and me['spec']['gpu'] is True and me['spec']['authorized'] is True
    fd=int(os.environ['MMD_GPU_LOCK_FD'])
    a,b=os.fstat(fd),GPU.stat(); assert (a.st_dev,a.st_ino)==(b.st_dev,b.st_ino)
    independent=os.open(GPU,os.O_RDONLY)
    try:
        try: fcntl.flock(independent,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: pass
        else: raise RuntimeError('canonical GPU lock not held')
    finally: os.close(independent)
    first_driver=old.gpu_snapshot()
    if first_driver['compute_apps']:raise RuntimeError('existing GPU work present; no preemption')
    begin=float(me['started']); remaining=p['limits']['gpu_s']-(time()-begin)
    if remaining<690:raise TimeoutError('too little original GPU balance at launch')
    free=os.statvfs(D); assert free.f_bavail*free.f_frsize>=2*2**30
    sys.path.insert(0,str(MEM))
    from admission import one_recovery_lease,property_args
    with one_recovery_lease():
        s,e=hostcheck(p)
        # Same cgroup as all exports; quota bounds CPU below 20 core-min within <=14 wall GPU min.
        pri=[*property_args(e),'RuntimeMaxSec='+str(int(remaining-5)),
           'CPUQuota=100%','CPUAccounting=yes','IOAccounting=yes','Nice=19','IOSchedulingClass=idle',
           'TasksMax=64','TimeoutStopSec=3s','KillMode=control-group','UMask=0077']
        emit(D/'admission.json',dict(host=s,envelope=e,props=pri,scope=p['scope']))
        (D/'exports').mkdir(mode=0o700,exist_ok=False)
        end=monotonic()+remaining-8
        cmd=['systemd-run','--user','--unit='+UNIT,'--working-directory='+str(R),
             '--wait','--quiet','--pipe','--collect']
        for s in pri: cmd+=['-p',s]
        for env in ['CUDA_VISIBLE_DEVICES=0','HF_HUB_OFFLINE=1','TRANSFORMERS_OFFLINE=1','PYTHONNOUSERSITE=1',
                    'PYTHONDONTWRITEBYTECODE=1','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',
                    'MKL_NUM_THREADS=1','NUMEXPR_NUM_THREADS=1']:
            cmd+=['--setenv='+env]
        cmd+=['/usr/bin/python3','-Bu',str(D/'dispatch.py'),'service',str(end)]
        with (D/'service.log').open('x') as f:
            try: q=subprocess.run(cmd,timeout=int(remaining-1),stdout=f,stderr=subprocess.STDOUT)
            except subprocess.TimeoutExpired:
                subprocess.run(['systemctl','--user','stop',UNIT+'.service'],timeout=5,check=False)
                raise
    usable=None; state={}
    end=min(monotonic()+6,monotonic()+max(0.,p['limits']['gpu_s']-(time()-begin)-.5))
    import time as clock
    while monotonic()<end:
        state=old.unitstat(UNIT+'.service')
        if old.drained(state,[state.get('ControlGroup')]):
            seen=old.gpu_snapshot()
            if old.healthy_again(first_driver,seen):
                usable=seen;break
        clock.sleep(.25)
    if not old.drained(state,[state.get('ControlGroup')]):
        old.call('systemctl','--user','kill','--kill-whom=all','--signal=SIGKILL',UNIT+'.service',ok=False)
        old.retain_until_empty(lambda:old.unitstat(UNIT+'.service'),[state.get('ControlGroup')])
    real=read(D/'service.json') if (D/'service.json').exists() else {}
    good=usable is not None and q.returncode==0 and real.get('status')=='SEALED_DEIM_TWO' and time()-begin<=p['limits']['gpu_s']
    emit(D/'complete.json',dict(status=real.get('status','ENGINEERING_STOP'),child_exit=q.returncode,
         successful=good,verified_gpu_release=usable is not None,driver_after=usable,unit_state=state,
         actual_lock_s=time()-begin,scope=p['scope'],wall_s=monotonic()-t0,
         service_sha256=digest(D/'service.json') if (D/'service.json').exists() else None,score_started=False))
    # Report true endpoint status; permit independent jobs after a verified actual drain.
    return 0 if usable is not None and (D/'service.json').exists() else 77
if __name__=='__main__':
    if sys.argv[1]=='service':
        sys.exit(service(float(sys.argv[2])))
    try: sys.exit(dispatch(sys.argv[2]))
    except Exception as e:
        if not (D/'complete.json').exists():emit(D/'complete.json',dict(status='ENGINEERING_STOP',error=repr(e),score_started=False))
        raise
