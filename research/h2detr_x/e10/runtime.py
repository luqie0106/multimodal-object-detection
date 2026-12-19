"""Native FIFO-only H2-X E10 training, with separately bounded export."""
from __future__ import annotations
from datetime import datetime
import fcntl
import hashlib
import importlib.util
import json
import os
import re
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time
from zoneinfo import ZoneInfo

ROOT=Path.home()/'projects/mmd'
RUN='astra-h2x-step52-e10-20261219a'
OUT=ROOT/'runs/research'/RUN
SRC=OUT/'source'
ART=OUT/'checkpoints'
TRAIN_UNIT='mmd-'+RUN+'-train.service'
EXPORT_UNIT='mmd-'+RUN+'-export.service'
ADM=ROOT/'runs/research/astra-h2x-gpu-admit-20261219a'
INIT=ADM/'step-000052.ckpt'
INIT_SHA='77afd4047c9dce5322f5c7bb9b198ceb59e89d686bd8f2276d0dd7819cde15a3'
INIT_BYTES=857406040
ADM_TERM='99d47f435e2ac556dbe89fec34c98e712aa3f2c6e13cf093b1665798adc3d76f'
ADM_READER='9ae43e30d8ec346e168f061e34091dae08201093b9a2451905142e038827f9f1'
ADM_READY='c4f680989f71e360621e99d9473d30cc1ad3775795341160c56b9423c23f7f81'
ADM_STEP_SHA='3246b0180f195b4437bb436743ecd72269fae246843df198c93c504c7863e589'
PREP=ROOT/'runs/research/astra-h2detr-prep-20261217a'
PARENT=ROOT/'runs/research/astra-h2detr-x-prep-20261219a/h2detr_x.pth'
TRAIN_SHA='c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694'
Q=ROOT/'runs/ops/training-queue/state.json'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
HOST=ROOT/'runs/ops/recovery-memory-v1-20261218a/admission.py'
PY=ROOT/'.r45-envs/ltdetr/bin/python'
AUTH='Sentinel_13eff4a5551c8191adfb26ca25ec96ef'
G=1<<30
LIMIT=dict(gpu_seconds=4800, memory_bytes=8*G, swap_bytes=0,
           new_disk_bytes=3*G, target_optimizer_steps=7000)
BJ=ZoneInfo('Asia/Shanghai')
WINDOW={k:datetime(2026,12,19,h,tzinfo=BJ).timestamp()
        for k,h in (('start',15),('prefer',21),('stop',22))}


def must(x,s):
    if not x:raise RuntimeError(s)


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def read(p):return json.loads(p.read_text())


def fsync_dir(p):
    fd=os.open(p,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def publish(p,z):
    t=p.with_name(p.name+'.tmp')
    with t.open('x') as f:
        f.write(json.dumps(z,sort_keys=True,indent=2,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
    os.link(t,p);fsync_dir(p.parent);t.unlink()


def dead():return float(os.environ['H2X_DEADLINE'])


def remaining():return dead()-time.monotonic()


def preferred_remaining():return WINDOW['prefer']-time.time()


def cmd(*argv,timeout=6):return sp.check_output(argv,text=True,timeout=timeout).strip()


def module(p,n):
    s=importlib.util.spec_from_file_location(n,p)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


def cg():
    return Path('/sys/fs/cgroup')/next(x[3:].lstrip('/') for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))


def mem(c):
    fields=('memory.current','memory.peak','memory.swap.current')
    res={k:int((c/k).read_text()) for k in fields}
    cpu=dict(x.split() for x in (c/'cpu.stat').read_text().splitlines())
    res.update(cpu_s=int(cpu['usage_usec'])/1e6,
               psi={k:(c/f'{k}.pressure').read_text() for k in ('cpu','memory','io')})
    return res


def disk():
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
        complete_outcomes=['BOUNDARY_HOLD'],
        stages=[dict(name='h2x_step52_to_e10_and_separate_h600',
                 argv=['/usr/bin/python3','-Bu',str(SRC/'runtime.py'),'gpu',tag])],
        env=dict(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'))


def ready(tag):
    p=OUT/'ready.json'
    must(sha(p)==tag and Path(__file__).resolve().parent==SRC,'staged ready identity')
    z=read(p)
    must(z['approval']==AUTH and z['limits']==LIMIT and z['window_beijing']==WINDOW
         and z['initial_sha256']==INIT_SHA and z['absolute_target']==7000,'wrong frozen scope')
    for n,h in z['files'].items():must(Path(n).name==n and sha(SRC/n)==h,'wrong deployed source '+n)
    for n,h in z['pins'].items():
        p=ROOT/n
        must(not Path(n).is_absolute() and p.is_file() and sha(p)==h,'wrong parents or validated dependency '+n)
    must(INIT.stat().st_size==INIT_BYTES and sha(ADM/'gpu-terminal.json')==ADM_TERM
         and sha(ADM/'independent-step-000052.json')==ADM_READER and sha(ADM/'ready.json')==ADM_READY
         and sha(ADM/'source/admit_step.py')==ADM_STEP_SHA,'original real step52 seals differ')
    p=OUT/'cpu-restore.json';must(sha(p)==z['cpu_restore_sha256'],'real CPU-restore receipt not bound')
    a=read(p)
    must(a['checkpoint_sha256']==INIT_SHA and a['optimizer_steps']==52 and a['model_loaded']
         and a['optimizer_loaded'] and a['rng_restored_cpu'] and not a['cuda_initialized'],'wrong real CPU restore')
    return z


def live(tag):
    t=os.getenv('MMD_QUEUE_RUN_TOKEN')
    for _ in range(10):
        q=read(Q);f=q.get('release_fence') or {}
        x=[v for v in q['tasks'] if t and v.get('run_token')==t and v['status']=='running'
              and v['spec']['id']==RUN]
        must(len(x)==1 and f.get('id')==RUN and f.get('token')==t and x[0]['spec']==spec(tag),'not authorized native FIFO row')
        if x[0].get('pid') and x[0]['pid']==f.get('pgid'):return x[0]
        time.sleep(.15)
    raise RuntimeError('native lock parent PID not durable')


def child_gate(tag,mode):
    row=live(tag)
    c=cg()
    unit={'train':TRAIN_UNIT,'export':EXPORT_UNIT}[mode]
    must(c.name==unit and os.getenv('CUDA_VISIBLE_DEVICES') in ('','0'),'not exact task service')
    f=Path(f"/proc/{row['pid']}/fd/{int(os.environ['H2X_LOCK_FD'])}")
    must(os.path.samestat(f.stat(),LOCK.stat()) and int((c/'memory.max').read_text())<=8*G
         and int((c/'memory.swap.max').read_text())==0 and remaining()>2,'task lock/resources differ')
    return c


def drv():
    d=cmd('nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits',timeout=4)
    a=cmd('nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits',timeout=4)
    return not a and len(d.splitlines())==1 and int(d)<=512, d,a


def status(unit):
    t=cmd('systemctl','--user','show',unit,'-pActiveState','-pMainPID','-pControlPID',
          '-pControlGroup','-pExecMainStatus','-pResult','-pCPUUsageNSec')
    return dict(x.split('=',1) for x in t.splitlines() if '=' in x)


def drained(d):
    cg=d.get('ControlGroup')
    e=Path('/sys/fs/cgroup')/cg.lstrip('/')/'cgroup.events' if cg else None
    return (d.get('ActiveState') in ('inactive','failed') and d.get('MainPID')==d.get('ControlPID')=='0'
            and (e is None or not e.exists() or 'populated 0' in e.read_text().splitlines()))


def stop_and_check(unit):
    a=status(unit)
    if not drained(a):
        sp.run(['systemctl','--user','stop',unit],check=False,timeout=6);a=status(unit)
    return a


def evidence():
    """Discover only already independently verified writes; no SHA of 818MiB while draining."""
    result=[]
    for p in sorted(ART.glob('epoch-*.ckpt')):
        g=re.fullmatch(r'epoch-(\d{2})\.ckpt',p.name)
        if not g:continue
        ep=int(g[1]);v=ART/f'epoch-{ep:02d}.reader.json'
        if not v.is_file():continue
        e=read(v)
        if (e['status']!='PASS' or e['optimizer_steps']!=700*ep or
                p.stat().st_size!=e['bytes'] or e['cuda_initialized']):continue
        # This commit does not depend on the optional epoch timing report.
        j=dict(epoch=ep,optimizer_steps=700*ep,checkpoint=p.name,bytes=e['bytes'],
               sha256=e['checkpoint_sha256'],readback_sha256=sha(v))
        result.append(j)
    return result


def dispatch(tag):
    t0=time.monotonic(); lag=0.; safe=False;base=None; err=[]; rc={}; stats={}; drive={}; found=[]
    stage_stop=t0
    try:
        must(os.getenv('CUDA_VISIBLE_DEVICES')=='','outer supervisor must be CUDA hidden')
        row=live(tag);lag=max(0,time.time()-row['started'])
        fd=int(os.environ['MMD_GPU_LOCK_FD'])
        must(os.path.samestat(os.fstat(fd),LOCK.stat()),'original GPU lock missing')
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        wall=time.time()
        must(WINDOW['start']<=wall<WINDOW['prefer'],'outside the approved new-work window')
        stage_stop=t0+min(LIMIT['gpu_seconds']-lag,WINDOW['stop']-wall)-24
        r=ready(tag)
        self_review=read(OUT/'independent-review.json')
        must(self_review['outcome']=='INDEPENDENT_PASS_H2X_E10_PRECHECK' and self_review['ready_sha256']==tag
             and self_review['source_commit']==r['source_commit'] and
             self_review['fifo_spec_sha256']==sha(OUT/'fifo-spec.json'),'independent precheck not attached')
        must(drv()[0] and shutil.disk_usage(OUT).free>=LIMIT['new_disk_bytes'],'device not idle or storage shortage')
        guard=module(HOST,'h2_e10_host_guard')
        def launch(phase,unit):
            must(time.monotonic()+30<stage_stop,'insufficient hard time left for '+phase)
            p=guard.await_low_pressure(
                check=lambda:must(time.monotonic()+22<stage_stop,'insufficient native lock budget'),
                receipt=lambda x:print(phase,'HOST',x,flush=True),timeout=15,minimum_available=10*G,
                memory_limit=8*G,minimum_memory=8*G,swap_limit=0,requested_swap=0)
            active=int(stage_stop-time.monotonic())
            e=dict(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',
                   HF_HUB_OFFLINE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                   MMD_QUEUE_RUN_TOKEN=row['run_token'],H2X_DEADLINE=str(stage_stop),H2X_LOCK_FD=str(fd),
                   H2X_PAUSE=os.environ['MMD_PAUSE_FILE'])
            opts=['Type=exec','Nice=19','IOSchedulingClass=idle','UMask=0077','CPUAccounting=yes',
                   'CPUQuota=200%','CPUAffinity=2 3','KillMode=control-group','TimeoutStopSec=4s',
                   'OOMPolicy=kill','Restart=no','TasksMax=32','LimitFSIZE=1610612736',
                   'RuntimeMaxSec='+str(active),*guard.property_args(p)]
            argv=['systemd-run','--user','--wait','--pipe','--unit='+unit.removesuffix('.service'),
                  '--working-directory='+str(ROOT),*['-p'+o for o in opts],
                  *['--setenv='+k+'='+v for k,v in e.items()],str(PY),'-Bu',str(SRC/'runtime.py'),'service',phase,tag]
            rc[phase]=sp.run(argv,timeout=active+5).returncode
            must(drained(stop_and_check(unit)) and drv()[0],phase+' resources did not release')
        with guard.one_recovery_lease():
            ART.mkdir(mode=0o700)
            launch('train',TRAIN_UNIT)
            found=evidence()
            e10=bool(found and found[-1]['optimizer_steps']==7000)
            # Reporting is not a premise for preserving/using an already verified E10.
            if e10 and not Path(os.environ['MMD_PAUSE_FILE']).is_file():
                try:launch('export',EXPORT_UNIT)
                except Exception as e:err.append('export '+repr(e))
    except Exception as e:err.append(repr(e))
    finally:
        try:
            stats={n:stop_and_check(u) for n,u in (('train',TRAIN_UNIT),('export',EXPORT_UNIT))}
            free,used,apps=drv()
            safe=all(drained(v) for v in stats.values()) and free
            drive=dict(memory_used_mib=used,compute_apps=apps)
        except Exception as e:err.append('release '+repr(e))
        used=lag+time.monotonic()-t0
        try:found=evidence()
        except Exception as e:err.append('checkpoint index '+repr(e))
        latest=found[-1] if found else None
        tr=read(OUT/'train-done.json') if (OUT/'train-done.json').is_file() else {}
        ex=read(OUT/'h600'/'native.receipt.json') if (OUT/'h600'/'native.receipt.json').is_file() else {}
        normal=safe and used<=4800 and time.time()<WINDOW['stop']
        done=bool(normal and latest and latest['optimizer_steps']==7000 and ex.get('images')==600
                  and ex.get('endpoint_sha256')==latest['sha256'] and rc.get('export')==0)
        hold=bool(normal and tr.get('status')=='BOUNDARY_HOLD' and rc.get('train')==0)
        label='COMPLETE' if done else 'BOUNDARY_HOLD' if hold else 'ENGINEERING_STOP'
        publish(OUT/'gpu-terminal.json',dict(outcome=label,exit_code=0 if done or hold else 1,
            gpu_lock_seconds=used,verified_gpu_release=safe,init_sha256=INIT_SHA,latest=latest,
            train_terminal=tr,export_terminal=ex,services=stats,driver=drive,returncodes=rc,errors=err,
            h600_scoring_started=False,test1000_read=False))
    return 0 if done or hold else 1 if safe else 77


def service(mode,tag):
    c=child_gate(tag,mode)
    ready(tag)
    guard=module(HOST,'h2_e10_inner_guard')
    touch=(OUT/f'{mode}-resource.jsonl').open('x',buffering=1)
    def log(x):touch.write(json.dumps(x,allow_nan=False)+'\n')
    g=guard.RuntimeGuard(log)
    fn={'train':'continuation.py','export':'export_h600.py'}[mode]
    with (OUT/f'{mode}.log').open('x') as f:
        p=sp.Popen([sys.executable,'-Bu',str(SRC/fn),mode,tag],
                 env={**os.environ,'CUDA_VISIBLE_DEVICES':'0'},stdout=f,stderr=sp.STDOUT)
        try:
            n=0
            while p.poll() is None:
                g.check()
                must(remaining()>3 and disk()<=LIMIT['new_disk_bytes'],'hard time or disk limit')
                if mode=='export':must(not Path(os.environ['H2X_PAUSE']).is_file(),'export paused; preserve completed chunks')
                if n%5==0:log(dict(t=time.monotonic(),resource=mem(c),disk_bytes=disk()))
                n+=1;time.sleep(2)
            return p.returncode
        finally:
            if p.poll() is None:
                p.terminate()
                try:p.wait(timeout=3)
                except sp.TimeoutExpired:p.kill();p.wait(timeout=1)
            log(dict(final_exit=p.returncode,final_resource=mem(c),disk_bytes=disk()))
            touch.flush();os.fsync(touch.fileno());touch.close()


def precheck(tag):
    must(os.getenv('CUDA_VISIBLE_DEVICES')=='','real precheck must hide CUDA')
    z=ready(tag)
    A=module(SRC/'continuation.py','frozen_continuation_precheck')
    H=module(SRC/'export_h600.py','frozen_h600_export_precheck')
    must(read(OUT/'fifo-spec.json')==spec(tag) and A.A.sampler(None,52)['batch_in_epoch']==52
        and A.A.lr_scale(52)==.265 and A.A.COSINE_TARGET==35000 and H.MANIFEST_SHA==H.M.VAL_SHA,
        'mismatched exact CLI or parent scheduler/manifest')
    publish(OUT/'cuda-hidden-precheck.json',dict(status='PASS_GPU_HIDDEN_REAL_CLI',source_commit=z['source_commit'],
        ready_sha256=tag,fifo_spec_sha256=sha(OUT/'fifo-spec.json'),cpu_restore_sha256=z['cpu_restore_sha256'],
        original_warmup=200,original_cosine_target=35000,real_first_step=53,end_step=7000,gpu_used=False))


if __name__=='__main__':
    a=sys.argv[1:]
    if a[0]=='gpu':raise SystemExit(dispatch(a[1]))
    elif a[0]=='spec':print(json.dumps(spec(a[1]),sort_keys=True,indent=2))
    elif a[0]=='service':raise SystemExit(service(a[1],a[2]))
    elif a[0]=='precheck':precheck(a[1])
    else:raise SystemExit('unknown entry')
