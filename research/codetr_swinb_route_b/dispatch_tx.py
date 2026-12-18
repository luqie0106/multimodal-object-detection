"""Route B one-shot owner conditional dispatch on the existing TX FIFO only."""
from pathlib import Path
import fcntl
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time

GIB=1<<30
ROOT=Path.home()/'projects/mmd'
HERE=Path(__file__).resolve().parent
RUN=HERE.parent
ID='astra-codetr-swinb-frozen-20261218a'
AUTH='Sentinel_f6f84dffc7088191a5074f0ba501a7d0'
A=ROOT/'runs/research/astra-codino-msda-route-a-20261218a'
PAR=A/'result/parity-verified.json'
KERNEL=ROOT/'runs/research/astra-codino-prep-20261217a/v5-fused-msda'
KERNEL_FILES={
    'msda-sm120.cubin':'ddeacd131db7b57e373e2766c27a033b3a1929ed27c84fae2ddb283e6b4508f7',
    'fused_msda.py':'527013035daaca4c965daf705291d61c79826c061ebe525275aa80efa1368a40',
    'native-build.json':'c539ddb8480b6ee318d71b7c8a9a21e7997cd4dc10b6bd019bdbba95a05e7be0'}
MEMORY_POLICY=ROOT/'runs/ops/recovery-memory-v1-20261218a/admission.py'
POLICY_SHA='8eb2ff11951dd32dc4b09abfd09b5bae6a08848889b02f65f8711ec4a9d34042'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
Q=ROOT/'runs/ops/training-queue'
OUT=RUN/'result'
STAGED=RUN/'STAGED.json'
CPU=RUN/'cpu-readiness.json'
RELEASE=RUN/'owner-release.json'
UNIT='mmd-'+ID+'.service'
PY=ROOT/'.r45-envs/ltdetr/bin/python'
TERM=OUT/'complete.json'
MAX_RAM=9*GIB
HARD_GPU=360
WORK=320
MAX_CPU=540
MAX_WALL=540


def read(x):return json.loads(x.read_bytes())
def sha(x):
    h=hashlib.sha256()
    with x.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def new(p, obj):
    with p.open('x') as f:
        json.dump(obj,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    d=os.open(p.parent,os.O_RDONLY)
    try:os.fsync(d)
    finally:os.close(d)


def call(*a,timeout=4,ok=True):
    p=subprocess.run(a,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=timeout)
    if ok and p.returncode:
        raise RuntimeError(f'{a[0]} rc={p.returncode}: '+p.stderr[-420:])
    return p


def parity(expected):
    if len(expected)!=64 or not PAR.is_file() or sha(PAR)!=expected:
        raise ValueError('HOLD: lacks the authentic A parity SHA256 witness')
    x=read(PAR)
    # Freeze exact upstream fields rather than interpret a vague textual PASS.
    if (x.get('outcome')!='PASS_TRUE_CUDA_PARITY' or x.get('case_count')!=4
        or x.get('scope')!='PARITY_ONLY_B_MAY_QUEUE_BEHIND_THIS_TASK'):
        raise ValueError('HOLD: A has not passed its complete true CUDA parity gate')
    if x.get('approval')!=AUTH:
        raise ValueError('HOLD: A parity is not the owner-approved run')
    if x.get('capability')!=[12,0] or not x.get('systemd_invocation'):
        raise ValueError('HOLD: missing A Blackwell systemd CUDA witness')
    if x.get('kernel_sha256') != KERNEL_FILES['msda-sm120.cubin']:
        raise ValueError('HOLD: A proved a different cubin')
    cases=x['cases']
    if len(cases)!=4 or any(len(z['measurements'])!=4 or {m['quantity'] for m in z['measurements']}!={'output','value','sampling_xy','attention'} for z in cases):
        raise ValueError('HOLD: A proof omits output or one of three gradients')
    q=x['fused_dispatch']
    if q.get('fused_forward')!=4 or q.get('fused_backward')!=4 or q.get('cpu_reference',0):
        raise ValueError('HOLD: A did not demonstrate fused-only execution')
    term=A/'result/complete.json'
    if term.is_file():
        done=read(term)
        if ((done.get('service_receipt') or {}).get('parity_sha256')!=expected or
                not done.get('independent_task_may_continue')):
            raise ValueError('HOLD: A terminal receipt does not bind the artifact or safe release')
    for k,v in KERNEL_FILES.items():
        if sha(KERNEL/k)!=v:raise ValueError(f'HOLD: shared A kernel dependency drift {k}')
    return x


def staged(staged_sha):
    if sha(STAGED)!=staged_sha:raise ValueError('changed B source/execution seal')
    obj=read(STAGED)
    if obj['authorization']!=AUTH or obj['job']!=ID:
        raise ValueError('wrong scoped B source seal')
    for p,v in obj['code'].items():
        if sha(HERE/p)!=v:raise ValueError('changed B code '+p)
    if sha(CPU)!=obj['cpu_sha256']:raise ValueError('changed B CPU readiness')
    c=read(CPU)
    if c['outcome']!='CPU_ONLY_READY' or c['optimizer_updates']!=0 or c['cuda_or_mps']:
        raise ValueError('not legal B CPU readiness')
    if sha(MEMORY_POLICY)!=POLICY_SHA:raise ValueError('shared host policy changed')
    return obj,c


def authorize():
    a=read(RELEASE)
    if (a.get('owner')!=AUTH or a.get('job')!=ID or
        a.get('scope')!='native-1024 two optimizer updates freeze-backbone only'):
        raise ValueError('no scoped B owner approval')
    staged(a['staged_sha256'])
    parity(a['parity_sha256'])
    if a['kernel_sha256']!=KERNEL_FILES or Path(a['kernel_directory'])!=KERNEL:
        raise ValueError('A/B kernel identity differs')
    return a


def start_ticks(pid):return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[-1].split()[19]


def worker_lease():
    if os.environ.get('INVOCATION_ID','')=='' or os.environ.get('MMD_ROUTE_B_OWNER')!=AUTH:
        raise ValueError('not the one scoped systemd service')
    pid=int(os.environ['MMD_ROUTE_B_DISPATCH_PID']);fd=int(os.environ['MMD_ROUTE_B_DISPATCH_FD'])
    if start_ticks(pid)!=os.environ['MMD_ROUTE_B_DISPATCH_TICKS'] or not os.path.samefile(f'/proc/{pid}/fd/{fd}',LOCK):
        raise ValueError('invalid inherited FIFO/shared-GPU lease')
    with LOCK.open('a+') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        raise ValueError('dispatcher does not own an exclusive lease')


def control():
    x=call('systemctl','--user','show',UNIT,'-p','ActiveState','-p','SubState','-p','ControlGroup',
           '-p','Result','-p','ExecMainCode','-p','ExecMainStatus','-p','CPUUsageNSec','-p','MemoryPeak','-p','MemorySwapPeak',ok=False)
    s=dict(v.split('=',1) for v in x.stdout.splitlines() if '=' in v)
    if not s:raise RuntimeError('systemd state not available')
    return s


def gpu():
    c=call('nvidia-smi','--query-gpu=uuid,memory.used','--format=csv,noheader,nounits').stdout.strip().splitlines()
    if len(c)!=1:raise RuntimeError('expected single TX card')
    u,m=c[0].split(',')
    a=call('nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits').stdout.strip().splitlines()
    return dict(uuid=u.strip(),used_MiB=int(m),active=list(z for z in a if z.strip() and 'No running processes' not in z))


def active(cgroups):
    for g in cgroups:
        p=Path('/sys/fs/cgroup')/g.lstrip('/')/'cgroup.events'
        try:
            if dict(a.split() for a in p.read_text().splitlines()).get('populated')!='0':return True
        except FileNotFoundError:pass
    return False


def do_dispatch():
    t0=time.monotonic()
    fd=int(os.environ['MMD_GPU_LOCK_FD'])
    if not os.path.samefile(f'/proc/self/fd/{fd}',LOCK):
        raise ValueError('Route B may run only as original FIFO GPU stage')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    OUT.mkdir()  # one execution only, no resume or overwrite
    gate=None; proc=None; pre=None; after=None; err=None; st={}; groups=set(); guards=[]; plan=None
    work_rc=None
    def stat():
        x=control()
        if x.get('ControlGroup'):groups.add(x['ControlGroup'])
        return x
    try:
        gate=authorize()
        preset=importlib.util.spec_from_file_location('route_b_shared_guard',MEMORY_POLICY)
        policy=importlib.util.module_from_spec(preset);preset.loader.exec_module(policy)
        ready=read(CPU)
        staging_cpu=float(ready['seconds']['cpu'])
        if staging_cpu+WORK+10 >= MAX_CPU:
            raise TimeoutError('CPU readiness leaves insufficient hard cap for isolated admission')
        with policy.one_recovery_lease():
            pre=gpu()
            if pre['active'] or stat()['ActiveState'] not in ('inactive','failed'):
                raise RuntimeError('GPU not safely released by preceding work')
            plan=policy.await_low_pressure(receipt=guards.append,timeout=14,
                memory_limit=MAX_RAM,swap_limit=GIB,minimum_memory=5*GIB,requested_swap=GIB,
                check=lambda:None)
            remain=int(t0+WORK-time.monotonic())
            if remain<60:raise TimeoutError('no safe remaining window')
            props=['CPUQuota=100%','CPUAccounting=yes','MemoryAccounting=yes','Nice=10','IOWeight=25','TimeoutStopSec=4',
                   'KillMode=control-group','OOMPolicy=kill','Restart=no','SendSIGKILL=yes',
                   'UMask=0077','WorkingDirectory='+str(HERE),'RuntimeMaxSec='+str(remain)]
            props += policy.property_args(plan)
            env=dict(MMD_ROUTE_B_OWNER=AUTH,MMD_ROUTE_B_DISPATCH_PID=str(os.getpid()),
               MMD_ROUTE_B_DISPATCH_FD=str(fd),MMD_ROUTE_B_DISPATCH_TICKS=start_ticks(os.getpid()),
               MMD_ROUTE_B_DEADLINE=str(t0+WORK),CUDA_VISIBLE_DEVICES='0',OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONNOUSERSITE='1',
               PYTHONPATH=str(RUN/'tx-pure'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
            cmd=['systemd-run','--user','--wait','--pipe','--service-type=exec','--unit='+UNIT.removesuffix('.service')]
            for x in props:cmd+=['-p',x]
            for n,v in env.items():cmd+=['--setenv='+n+'='+v]
            cmd += [str(PY),'-Bu',str(HERE/'tx_probe.py'),'gpu',str(RUN/'upstream'),
                    str(RUN/'input'/'official.pth'),str(OUT)]
            rt=policy.RuntimeGuard(guards.append,interval=5)
            proc=subprocess.Popen(cmd)
            while True:
                left=t0+WORK-time.monotonic()
                if left<=0:raise TimeoutError('single B GPU admission timed out')
                try:work_rc=proc.wait(timeout=min(4,left));break
                except subprocess.TimeoutExpired:
                    st=stat()
                    rt.check()
    except Exception as e:
        err=repr(e)
    finally:
        try:
            st=stat()
            if proc is not None and (proc.poll() is None or active(groups)):
                call('systemctl','--user','kill','--kill-whom=all','--signal=SIGKILL',UNIT,ok=False)
                try:proc.wait(timeout=5)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
            if pre is not None:
                until=min(t0+HARD_GPU-3,time.monotonic()+16)
                while time.monotonic()<until:
                    st=stat()
                    if not active(groups) and st['ActiveState'] in ('inactive','failed'):
                        app=gpu()
                        if not app['active'] and app['uuid']==pre['uuid'] and app['used_MiB']<=pre['used_MiB']+160:
                            after=app;break
                    time.sleep(.6)
        except Exception as e:
            err=err or repr(e)
    q=OUT/'probe.json'
    elapsed=time.monotonic()-t0
    cpu_ns=st.get('CPUUsageNSec','')
    cpu_service=int(cpu_ns)/1e9 if cpu_ns.isdigit() else None
    if cpu_service is None and q.is_file():
        cpu_service=read(q).get('cpu_accounting_end',{}).get('cpu_usage_s')
    success=(err is None and work_rc==0 and q.is_file() and read(q)['outcome']=='ADMITTED_NOT_LONG_TRAIN'
             and elapsed<=HARD_GPU and after is not None and cpu_service is not None
             and cpu_service+float(read(CPU)['seconds']['cpu'])<=MAX_CPU)
    safe=(pre is None and proc is None) or after is not None
    kind='ADMITTED_NOT_LONG_TRAIN' if success else 'ENGINEERING_FAILURE'
    new(TERM,dict(outcome=kind,scope='GPU_ADMISSION_ONLY',owner=AUTH,exit_code=0 if success else 1,
        gpu_lock_seconds=elapsed,wall_seconds=elapsed,service_cpu_seconds=cpu_service,error=err,
        service_returncode=work_rc,unit=UNIT,unit_terminal=st,plan=plan,resource_samples=guards,
        parity_sha256=gate['parity_sha256'] if gate else None,probe_sha256=sha(q) if q.is_file() else None,
        independent_task_may_continue=safe,cleanup_gpu=after,h600_read=False,test1000_read=False))
    # Never release original shared GPU descriptor while an exceptional
    # uninterruptible CUDA process remains. No retry, reset or more GPU work.
    while not safe:
        st=stat()
        if not active(groups) and st['ActiveState'] in ('inactive','failed'):break
        time.sleep(5)
    return 0 if safe else 1


def release(staged_sha,verified_parity):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise ValueError('release verifier is CPU only')
    staged(staged_sha);parity(verified_parity)
    q=read(Q/'state.json')
    aid=A.name
    if not any(t['spec']['id']==aid and t['status'] in ('running','done') for t in q['tasks']):
        raise ValueError('A not the preceding real authority in the original FIFO')
    new(RELEASE,dict(owner=AUTH,job=ID,scope='native-1024 two optimizer updates freeze-backbone only',
                   staged_sha256=staged_sha,parity_sha256=verified_parity,
                   kernel_sha256=KERNEL_FILES,kernel_directory=str(KERNEL)))
    spec=dict(id=ID,authorized=True,authorization=AUTH,cwd=str(HERE),gpu=True,
              directory=str(RUN/'fifo'),terminal_receipt='result/complete.json',
              stages=[dict(name='two-update-admission',argv=[str(PY),'-Bu',str(HERE/'dispatch_tx.py'),'dispatch'])])
    new(RUN/'queue.release.json',spec)
    # PREPARE ONLY: caller makes one explicit existing-q add after verifying
    # read-back. Nothing generates queue.release.json prior to actual parity.


if __name__=='__main__':
    if sys.argv[1:]==['dispatch']:sys.exit(do_dispatch())
    if len(sys.argv)==4 and sys.argv[1]=='release':release(*sys.argv[2:]);sys.exit(0)
    raise SystemExit('use dispatch as the original FIFO stage, or release STAGED_SHA ACTUAL_A_PARITY_SHA')
