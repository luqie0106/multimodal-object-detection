"""Native FIFO envelope for a single approved H2-X admission. This does not enqueue."""
from __future__ import annotations
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time

ROOT=Path.home()/'projects/mmd'
RUN='astra-h2x-gpu-admit-20261219a'
OUT=ROOT/'runs/research'/RUN
SRC=OUT/'source'
UNIT='mmd-'+RUN+'.service'
Q=ROOT/'runs/ops/training-queue/state.json'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
HOST=ROOT/'runs/ops/recovery-memory-v1-20261218a/admission.py'
PY=ROOT/'.r45-envs/ltdetr/bin/python'
PREP=ROOT/'runs/research/astra-h2detr-prep-20261217a'
PARENT=ROOT/'runs/research/astra-h2detr-x-prep-20261219a/h2detr_x.pth'
CPU=ROOT/'runs/research/astra-h2detr-x-prep-20261219a/cpu-real-train1400.json'
CPU_SHA='156b03bea2ffe671e1c3b39ff29c24848f9cdcdcdf20cd9372a87feb61c3c9cd'
PARENT_SHA='131805924e34e666f7262be01dd7b433e58540f00996fe2e7a3d222d7b7f9777'
TRAIN_SHA='c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694'
AUTH='Sentinel_6538151e5ff08191b90974ecf67cb332'
G=1<<30
LIMIT=dict(gpu_seconds=480,memory_bytes=8*G,swap_bytes=0,new_disk_bytes=3*G,
           cpu_quota='200%',gpu_updates=52,external_gpu_retry=False,test1000=False,h600=False)


def must(ok, what):
    if not ok:raise RuntimeError(what)


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(1<<20),b''):h.update(x)
    return h.hexdigest()


def read(p):return json.loads(p.read_text())


def fsync_dir(p):
    fd=os.open(p,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def publish(p,z):
    tmp=p.with_name(p.name+'.tmp')
    with tmp.open('x') as f:
        f.write(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n')
        f.flush();os.fsync(f.fileno())
    os.link(tmp,p);fsync_dir(p.parent);tmp.unlink()


def cmd(*args,timeout=6):
    return sp.check_output(args,text=True,timeout=timeout).strip()


def module(p,n):
    s=importlib.util.spec_from_file_location(n,p)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


def cg(pid='self'):
    return Path('/sys/fs/cgroup') / next(x[3:].lstrip('/') for x in Path(f'/proc/{pid}/cgroup').read_text().splitlines() if x.startswith('0::'))


def resources(c):
    cpu=dict(p.split() for p in (c/'cpu.stat').read_text().splitlines())
    st={k:int((c/k).read_text()) for k in ('memory.current','memory.peak','memory.swap.current')}
    st.update(cpu_s=int(cpu['usage_usec'])/1e6,
              psi={q:(c/f'{q}.pressure').read_text() for q in ('cpu','memory','io')})
    return st


def size():
    # Source and receipts are small; count actual in-flight and complete payloads.
    seen={}
    for p in OUT.rglob('*'):
        if p.is_symlink() or not p.is_file():continue
        try:s=p.stat()
        except FileNotFoundError:continue
        seen[(s.st_dev,s.st_ino)]=s.st_size
    return sum(seen.values())


def spec(tag):
    return dict(id=RUN,directory=str(OUT/'fifo'),cwd=str(ROOT),gpu=True,authorized=True,
                authorization=AUTH,terminal_receipt=str(OUT/'gpu-terminal.json'),
                stages=[dict(name='h2_x_admission_single_budget',
                         argv=['/usr/bin/python3','-Bu',str(SRC/'admit_runtime.py'),'gpu',tag])],
                env=dict(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'))


def checked(tag):
    ready=OUT/'ready.json'
    must(sha(ready)==tag and Path(__file__).resolve().parent==SRC,'ready/source mismatch')
    z=read(ready)
    must(z['approval']==AUTH and z['limits']==LIMIT and z['cpu_receipt_sha256']==CPU_SHA,'approval/cap mismatch')
    for n,h in z['files'].items():must(Path(n).name==n and sha(SRC/n)==h,'unexpected source bytes: '+n)
    must(sha(CPU)==CPU_SHA and PARENT.stat().st_size==215074240,'true CPU receipt/official weight missing')
    old=read(CPU)
    must(old['status']=='PASS' and old['optimizer_steps']==1 and not old['torch_cuda_initialized']
        and old['model']['source_parent_sha256']==PARENT_SHA,'prior real CPU admission not matched')
    return z


def check_live(tag):
    token=os.environ['MMD_QUEUE_RUN_TOKEN']
    q=read(Q)
    f=q.get('release_fence') or {}
    items=[i for i in q['tasks'] if i['spec']['id']==RUN and i['status']=='running'
           and i.get('run_token')==token]
    must(len(items)==1 and f.get('id')==RUN and f.get('token')==token
         and items[0]['spec']==spec(tag),'no live native FIFO row + release fence')
    # The worker records the child PID just after Popen.
    for _ in range(8):
        row=items[0]
        if row.get('pid') and row['pid']==f.get('pgid'):return row
        time.sleep(.15);q=read(Q);f=q.get('release_fence') or {}
        items=[i for i in q['tasks'] if i['spec']['id']==RUN and i.get('run_token')==token and i['status']=='running']
        must(len(items)==1 and f.get('id')==RUN and f.get('token')==token,'FIFO changed while binding')
    raise RuntimeError('FIFO child PID not bound')


def deadline():return float(os.environ['H2X_DEADLINE'])


def child_gate(tag, *,gpu):
    row=check_live(tag)
    c=cg()
    parent=Path(f"/proc/{row['pid']}/fd/{int(os.environ['H2X_LOCK_FD'])}")
    must(c.name==UNIT and os.path.samestat(parent.stat(),LOCK.stat()),'not inside protected GPU service')
    must(int((c/'memory.max').read_text())<=LIMIT['memory_bytes']
         and int((c/'memory.swap.max').read_text())==0,'memory/swap protection missing')
    must(os.getenv('CUDA_VISIBLE_DEVICES')==('0' if gpu else ''),'CUDA visibility wrong for this process')
    must(time.monotonic()+2<deadline(),'no cumulative GPU time remaining')
    return c


def driv():
    mb=cmd('nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits',timeout=4)
    apps=cmd('nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits',timeout=4)
    return bool(not apps and len(mb.splitlines())==1 and int(mb.strip())<=512),mb,apps


def status():
    raw=cmd('systemctl','--user','show',UNIT,'-pActiveState','-pMainPID','-pControlPID','-pControlGroup',
            '-pCPUUsageNSec','-pExecMainStatus','-pResult')
    return dict(x.split('=',1) for x in raw.splitlines() if '=' in x)


def drained(s):
    control=s.get('ControlGroup')
    events=Path('/sys/fs/cgroup')/control.lstrip('/')/'cgroup.events' if control else None
    return (s.get('ActiveState') in ('inactive','failed') and s.get('MainPID')==s.get('ControlPID')=='0'
            and (events is None or not events.exists() or 'populated 0' in events.read_text().splitlines()))


def independent(tag):
    z=read(OUT/'independent-review.json')
    ready=read(OUT/'ready.json')
    must(z['outcome']=='INDEPENDENT_PASS_H2X_BOUNDED_PRECHECK' and z['ready_sha256']==tag
         and z['source_commit']==ready['source_commit'] and
         z['fifo_spec_sha256']==sha(OUT/'fifo-spec.json'),'missing independently reviewed release')


def dispatch(tag):
    start=time.monotonic();lag=0.;err=None;ret=None;safe=False;dc={}
    try:
        must(os.getenv('CUDA_VISIBLE_DEVICES')=='','outer entry must be CUDA hidden')
        row=check_live(tag);lag=max(0.,time.time()-row['started'])
        fd=int(os.environ['MMD_GPU_LOCK_FD'])
        must(os.path.samestat(os.fstat(fd),LOCK.stat()),'parent did not inherit the native GPU lock')
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stop=start+LIMIT['gpu_seconds']-lag-20
        checked(tag);independent(tag)
        must(driv()[0] and shutil.disk_usage(OUT).free>=LIMIT['new_disk_bytes'],'GPU occupied or <3GiB safe disk')
        guard=module(HOST,'h2x_host_guard')
        with guard.one_recovery_lease():
            reserve=guard.await_low_pressure(check=lambda:must(time.monotonic()+120<stop,'insufficient lock budget'),
               receipt=lambda x:print('HOST',x,flush=True),timeout=15,memory_limit=8*G,
               minimum_memory=8*G,minimum_available=10*G,swap_limit=0,requested_swap=0)
            left=int(stop-time.monotonic())
            env=dict(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',
                     HF_HUB_OFFLINE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                     MMD_QUEUE_RUN_TOKEN=row['run_token'],H2X_DEADLINE=str(stop),H2X_LOCK_FD=str(fd),
                     H2X_PAUSE=os.environ['MMD_PAUSE_FILE'])
            prop=['Type=exec','Nice=19','IOSchedulingClass=idle','UMask=0077','CPUAccounting=yes',
                  'CPUQuota=200%','CPUAffinity=2 3','KillMode=control-group','TimeoutStopSec=4s',
                  'OOMPolicy=kill','Restart=no','TasksMax=32','LimitFSIZE=1610612736',
                  'RuntimeMaxSec='+str(left),*guard.property_args(reserve)]
            args=['systemd-run','--user','--wait','--pipe','--unit='+UNIT.removesuffix('.service'),
                '--working-directory='+str(ROOT),*['-p'+p for p in prop],
                *['--setenv='+k+'='+v for k,v in env.items()],str(PY),'-Bu',str(SRC/'admit_runtime.py'),'service',tag]
            ret=sp.run(args,timeout=left+5).returncode
    except Exception as e:
        err=repr(e)
    finally:
        ss={}
        try:
            ss=status()
            if not drained(ss):
                sp.run(['systemctl','--user','stop',UNIT],check=False,timeout=6)
                ss=status()
            free,used,apps=driv();safe=drained(ss) and free
            dc=dict(used_mib=used,compute_apps=apps)
        except Exception as e:
            err=(err or '')+' release '+repr(e)
        used_s=lag+time.monotonic()-start
        ok=ret==0 and safe and (OUT/'admission-done.json').is_file() and used_s<=LIMIT['gpu_seconds']
        files={}
        for q in ('fresh-done.json','cold-done.json','independent-step-000048.json',
                  'independent-step-000052.json','admission-done.json','step-000024.json',
                  'step-000048.json','step-000052.json'):
            f=OUT/q
            if f.is_file():files[q]=sha(f)
        publish(OUT/'gpu-terminal.json',dict(outcome='COMPLETE' if ok else 'ENGINEERING_STOP',
                exit_code=0 if ok else 1,reported_gpu_lock_s=used_s,declared_limit=LIMIT,service_exit=ret,
                verified_gpu_release=safe,driver_after=dc,service=ss,error=err,sealed=files,
                h600_read=False,test1000_read=False))
    return 0 if ok else (1 if safe else 77)


def service(tag):
    c=child_gate(tag,gpu=False)
    checked(tag)
    guard=module(HOST,'h2x_host_guard')
    log=(OUT/'resource.jsonl').open('x',buffering=1)
    def event(z):log.write(json.dumps(z,allow_nan=False)+'\n')
    g=guard.RuntimeGuard(event)
    def do(phase, *argv):
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'0' if phase in ('fresh','cold') else ''}
        t=time.monotonic()
        with (OUT/f'{phase}-{"-".join(argv) or "run"}.log').open('x') as stdout:
            p=sp.Popen([sys.executable,'-Bu',str(SRC/'admit_step.py'),phase,*argv,tag],
                       env=env,stdout=stdout,stderr=sp.STDOUT)
            try:
                while p.poll() is None:
                    g.check()
                    must(time.monotonic()+4<deadline(),'shared cumulative deadline')
                    must(not Path(os.environ['H2X_PAUSE']).exists(),'user pause requested')
                    must(size()<=LIMIT['new_disk_bytes'],'disk envelope')
                    time.sleep(1.0)
                must(p.returncode==0,f'{phase} child exit {p.returncode} (see phase log)')
            finally:
                if p.poll() is None:
                    p.terminate()
                    try:p.wait(timeout=3)
                    except sp.TimeoutExpired:p.kill();p.wait(timeout=1)
                event(dict(stage=phase,args=argv,pid=p.pid,exit=p.returncode,wall_s=time.monotonic()-t,
                           cgroup=resources(c),used_disk_bytes=size()))
    try:
        do('fresh')
        must(driv()[0],'first CUDA process not released for independent CPU checkpoint read')
        do('verify','48')
        must(time.monotonic()+25<deadline(),'not enough budget for a real cold process; preserve 48-step state')
        do('cold')
        must(driv()[0],'cold CUDA process not released for final independent reader')
        do('verify','52')
        a=read(OUT/'fresh-done.json');b=read(OUT/'cold-done.json')
        must(a['pid']!=b['pid'] and (a['last_step'],b['first_step'],b['last_step'])==(48,49,52)
             and b['rng_roundtrip'] and b['cold_restore'],'wrong actual cold resume')
        publish(OUT/'admission-done.json',dict(status='PASSED_REAL_GPU_ADMISSION',updates=52,
              first_process=a,second_process=b,resources=resources(c),used_disk_bytes=size()))
    finally:
        log.flush();os.fsync(log.fileno());log.close()


def precheck(tag):
    must(os.getenv('CUDA_VISIBLE_DEVICES')=='','precheck requires CUDA visibility hidden')
    from preflight import verified_fit
    r=checked(tag)
    fit=verified_fit(PREP,PARENT)
    must(sha(PARENT)==PARENT_SHA and sha(fit.TRAIN)==TRAIN_SHA and not (OUT/'gpu-terminal.json').exists(),
         'raw source/data mismatch or existing attempt')
    m=module(SRC/'admit_step.py','h2x_step_cold_probe')
    must((m.FIRST,m.COLD,m.sampler(None,48)['batch_in_epoch'])==(48,4,48),'scope or deterministic cursor mismatch')
    must(m.lr_scale(0)==.005 and m.lr_scale(199)==1. and m.lr_scale(35000)==.2,'schedule failed')
    must(read(OUT/'fifo-spec.json')==spec(tag),'effective native spec mismatch')
    publish(OUT/'cuda-hidden-precheck.json',dict(status='PASS_ACTUAL_CUDA_HIDDEN_CLI',ready_sha256=tag,
        cpu_receipt_sha256=CPU_SHA,source_commit=r['source_commit'],spec_sha256=sha(OUT/'fifo-spec.json'),
        native_cli=str(SRC/'admit_runtime.py'),state_updates_planned=52,weights_and_data_verified=True,
        imported_runtime_and_step=True,gpu_initialized=False,prior_cpu_validation_reused=True))


if __name__=='__main__':
    a=sys.argv[1:]
    if len(a)!=2:raise SystemExit('expected mode and ready SHA')
    mode,tag=a
    if mode=='spec':print(json.dumps(spec(tag),indent=2,sort_keys=True))
    elif mode=='precheck':precheck(tag)
    elif mode=='gpu':raise SystemExit(dispatch(tag))
    elif mode=='service':service(tag)
    else:raise SystemExit('no such mode')
