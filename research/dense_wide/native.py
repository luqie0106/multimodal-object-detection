"""One sealed W job after true B/hold, no queue writes or generic resume."""
from __future__ import annotations
import fcntl, importlib.util, json, math, os, re, shutil, subprocess as sp, sys, time
from pathlib import Path

from geometry import exact, sha
from rolling import publish, attempt_stem, ENDS

ROOT=Path.home()/'projects/mmd'
OLD_TASK='astra-dense1400-wide-960x1728-7569-20261219a'
OLD_HOLD=OLD_TASK+'-owner-hold'
TASK=OLD_TASK+'-import-r1'
OUT=ROOT/'runs/research'/TASK
SRC=OUT/'source'
RESULT=OUT/'result'
Q=ROOT/'runs/ops/training-queue/state.json'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
CPU_GUARD=ROOT/'runs/ops/cpu-sidecar-guard-20261217a'
HOST=ROOT/'runs/ops/recovery-memory-v1-20261218a/admission.py'
HOST_SHA='8eb2ff11951dd32dc4b09abfd09b5bae6a08848889b02f65f8711ec4a9d34042'
PY=ROOT/'.r45-envs/ltdetr/bin/python'
OLD_APPROVAL='Sentinel_348afa3cefbc8191807b5ae7365966a8'
B='astra-codetr-b50-e20-hold-day-20261219a-r1'
B_HOLD='owner-day-approved-postgpu-hold-2-20261219a'
FOLLOW=ROOT/'runs/ops/training-queue/day-approved-follow-20261219a-driver-quota-r2/follow.py'
FOLLOW_SHA='f7afbdc14516ab4328a0c10ea38b44f3957bf926d89ebbf66f9f83ce1f78fd28'
CPU_UNIT='mmd-'+TASK+'-qualify.service'
UNIT={k:'mmd-'+TASK+'-'+k+'.service' for k in ('fit','export')}
FILES=('native.py','fit.py','geometry.py','rolling.py','export.py','contract.json')
GPU_S=3900
PARENT_GPU_S=11.809052327393147
REMAINING_GPU_S=GPU_S-PARENT_GPU_S
OLD=ROOT/'runs/research'/OLD_TASK
COLD=ROOT/'runs/research/astra-dense1400-wide-linux-leaf-09a5cb2-cold'
OLD_READY='ea46e9cf0995b08085c7266f75c18e7512a9d40872e731de9e1b9b688aacca22'
OLD_CPU='062e6b7ff76290f717b2be95f4e9fccf85e4ad91437c9af8939928e96cdf3d74'
OLD_TERM='c6d4d60ff96bdce62ec500ee95b7440cbf6a3e4ec19d569d41065e9ca978b92b'
HOLD_TERM='9c002cc1535f2deb21789b190506add603959ed422b0056010c684f7fd46576b'
Q208_SHA='bf7d4d58a6a8edc381af2cf9a6e803aa3c6d47ccff1e6bcdfab95ed54eb93ed7'
LEAVES={'fit':'e228af9d5ff6eaf8d376ac4bca60593a23e87ba5cb46d84b583f1fc3f5899338',
        'export':'d81a00c3f4428673ba1cfe3347f2392cbe817868329659dda5348fc0906ebda2'}
DRAIN=28
ABS_STOP=1797688800
G=1<<30
CPU_MAX=2560<<20
EXPECTED=dict(gpu_seconds=GPU_S,hard_stop_utc=ABS_STOP,steps=7569,cuda_reserved_bytes=int(6.8*G),
              host_cap_bytes=9*G,new_disk_bytes=2*G,swap_bytes=0)

def must(x,msg):
    if not x:raise RuntimeError(msg)
def read(p):return json.loads(p.read_bytes())
def cmd(*a,time_s=5):return sp.check_output(a,text=True,timeout=time_s).strip()
def bind(p,digest):
    must(re.fullmatch(r'[0-9a-f]{64}',digest) and sha(p)==digest,'evidence digest changed '+str(p.name))
    return read(p)

def row(q,id):
    choices=[x for x in q['tasks'] if x['spec']['id']==id]
    must(len(choices)==1,'wrong exact prior/native task '+id)
    return choices[0]

FOLLOW_NATIVE=None
def native_comparator():
    global FOLLOW_NATIVE
    if FOLLOW_NATIVE is None:
        exact(FOLLOW,FOLLOW_SHA)
        s=importlib.util.spec_from_file_location('w_original_native_follow_proof',FOLLOW)
        f=importlib.util.module_from_spec(s);s.loader.exec_module(f)
        # Native follow imports its verified queue.py as "queue". Torch's CPU
        # entry needs Python's actual stdlib module, not the live queue module.
        old_path=sys.path[:]; old_stdlib=sys.modules.pop('queue',None)
        try:n=f.native()
        finally:
            sys.path[:]=old_path
            sys.modules.pop('queue',None)
            if old_stdlib is not None:sys.modules['queue']=old_stdlib
        FOLLOW_NATIVE=(f,n)
    return FOLLOW_NATIVE

def actual_b(q):
    """Latest owner contract: true clean B/native manual hold, no B fitness/AP gate."""
    b=row(q,B); h=row(q,B_HOLD)
    must(q['pause_policy']['system'] is None,'native system hold has not resolved')
    f,n=native_comparator()
    b_proof=f.terminal(n,b)
    h_proof=f.terminal(n,h,hold=True)
    hp=Path(h['spec']['terminal_receipt'])
    ht=bind(hp,h_proof['formal_terminal']['sha256'])
    must(ht['outcome']=='COMPLETE' and ht['reason']=='SCOPED_OWNER_BARRIER_ONLY' and ht['preceding']==B
         and ht['preceding_formal_terminal']==b_proof['formal_terminal']
         and ht['preceding_task_outcome']==b_proof['outcome'],'wrong exact B hold ancestry')
    return dict(b=b_proof,hold=h_proof)


def idle(q):
    return (q['paused'] is True and q['pause_policy']['manual'] is True and q['pause_policy']['system'] is None
            and not q.get('release_fence') and not any(x['status']=='running' for x in q['tasks']))

def cgroup():
    return Path('/sys/fs/cgroup')/next(x[3:].lstrip('/') for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))

def sha_files():return {k:sha(SRC/k) for k in FILES}
def enough_wall(now=None):
    return ABS_STOP-(time.time() if now is None else now)>=REMAINING_GPU_S+DRAIN
def host():
    exact(HOST,HOST_SHA)
    m=importlib.util.spec_from_file_location('w_native_existing_host_guard',HOST)
    a=importlib.util.module_from_spec(m);m.loader.exec_module(a);return a
def resource(c):
    p=lambda name:int((c/name).read_text())
    cpu=dict(x.split() for x in (c/'cpu.stat').read_text().splitlines())
    return dict(cpu_s=int(cpu['usage_usec'])/1e6,memory_peak=p('memory.peak'),swap=p('memory.swap.current'))

def prior_w(q):
    f,n=native_comparator()
    x,h=row(q,OLD_TASK),row(q,OLD_HOLD)
    must(len(q['tasks']) in (208,210) and q['tasks'][206:208]==[x,h]
         and x['status']=='failed' and x['task_outcome']=='ENGINEERING_FAILURE','wrong original W native outcome')
    xp=f.terminal(n,x); hp=f.terminal(n,h,hold=True)
    must(xp['formal_terminal']['sha256']==OLD_TERM and hp['formal_terminal']['sha256']==HOLD_TERM,
         'wrong original terminal/hold bytes')
    t=bind(OLD/'gpu-terminal.json',OLD_TERM)
    z=bind(Path(hp['formal_terminal']['path']),HOLD_TERM)
    must(t['verified_gpu_release'] is True and t['gpu_lock_seconds']==PARENT_GPU_S
         and t['outcome']=='ENGINEERING_OR_BUDGET_STOP' and t['fit']=={'terminal_sha256':None}
         and t['export']=={} and t['returncodes']=={'fit':1}
         and z['preceding']==OLD_TASK and z['preceding_formal_terminal']==xp['formal_terminal']
         and z['preceding_task_outcome']=='ENGINEERING_FAILURE','bad cumulative debit/release or hold ancestry')
    must((OLD/'result').is_dir() and not any((OLD/'result').iterdir())
         and sha(OLD/'fit.log')=='ba9fb6557871ab53c29210706313a67763a1778bfd862135c3ede5ede70d61c2'
         and 'AttributeError: module \'importlib\' has no attribute \'util\'' in (OLD/'fit.log').read_text(),
         'original execution not proven before first update')
    return dict(w=xp,hold=hp)

def approval(digest):
    a=bind(OUT/'approval.json',digest)
    must(set(a)=={'authorization','scope','task_id','queue208_sha256','prior_gpu_lock_s'}
         and re.fullmatch(r'Sentinel_[0-9a-f]{32}',a['authorization'])
         and a['authorization']!=OLD_APPROVAL and a['scope']=='ONE_W_IMPORT_RETRY'
         and a['task_id']==TASK and a['queue208_sha256']==Q208_SHA
         and a['prior_gpu_lock_s']==PARENT_GPU_S,'missing exact separately approved retry')
    return a

def assets(q):
    old=bind(OLD/'ready.json',OLD_READY)
    c=bind(OLD/'whole-image-cpu-preflight.json',OLD_CPU)
    must(old['authorization']==OLD_APPROVAL and old['whole_image_cpu_preflight_sha256']==OLD_CPU
         and old['scope']==EXPECTED and old['b_release']==actual_b(q)
         and c['outcome']=='W_TRUE_WHOLE_MODEL_CPU_IMAGE_PASS' and c['gpu_used'] is False
         and c['source']==old['source'],'wrong original W parent')
    for stage,h in LEAVES.items():
        d=bind(COLD/f'{stage}.linux.jsonl',h)
        must(d['outcome']=='W_TRUE_CUDA_HIDDEN_CHILD_IMPORT_PASS' and d['stage']==stage
             and d['cuda_initialized'] is False and d['weights_or_images_read'] is False,'wrong actual leaf cold receipt')
    return prior_w(q)

def plan(commit,auth_sha):
    must(Path(__file__).resolve().parent==SRC and os.getenv('CUDA_VISIBLE_DEVICES')==''
         and re.fullmatch(r'[0-9a-f]{40}',commit),'wrong deployed snapshot')
    q=bind(Q,Q208_SHA);must(idle(q) and enough_wall(),'requires exact manual safe Q208 and sufficient wall')
    a=approval(auth_sha); old=assets(q)
    publish(OUT/'ready.json',dict(outcome='W_TRUE_CPU_READY_ONLY',commit=commit,source=sha_files(),
      prior_w=old,old_ready_sha256=OLD_READY,parent_budget_s=PARENT_GPU_S,scope=EXPECTED,
      whole_image_cpu_preflight_sha256=OLD_CPU,authorization=a['authorization'],approval_sha256=auth_sha))

def ready(tag):
    must(Path(__file__).resolve().parent==SRC,'incorrect source deployment')
    y=bind(OUT/'ready.json',tag)
    a=approval(y['approval_sha256'])
    must(y['scope']==EXPECTED and y['authorization']==a['authorization'] and y['source']==sha_files()
         and y['prior_w']==assets(read(Q)) and y['old_ready_sha256']==OLD_READY
         and y['parent_budget_s']==PARENT_GPU_S and y['whole_image_cpu_preflight_sha256']==OLD_CPU,
         'wrong frozen W retry/authority/parent')
    return y

def spec(tag):
    y=bind(OUT/'ready.json',tag)
    a=approval(y['approval_sha256'])
    return dict(id=TASK,directory=str(OUT/'fifo'),cwd=str(ROOT),gpu=True,authorized=True,
        authorization=a['authorization'],after=[OLD_HOLD],terminal_receipt=str(OUT/'gpu-terminal.json'),
        complete_outcomes=['BOUNDARY_HOLD','W_FIT_SEALED_EXPORT_DEPENDENCY_BLOCKED'],
        stages=[dict(name='wide_dense1400_fit_and_detached_h600_export',
          argv=['/usr/bin/python3','-Bu',str(SRC/'native.py'),'gpu',tag])],
        env=dict(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'))

def signed_spec(tag):
    ready(tag); q=bind(Q,Q208_SHA)
    must(idle(q) and enough_wall(),'stale or nonexclusive W dispatch window')
    publish(OUT/'fifo-spec.json',spec(tag))

def driver():
    mem=cmd('nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits',time_s=5)
    apps=cmd('nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits',time_s=5)
    return dict(idle=not apps and len(mem.splitlines())==1 and int(mem)<=172,used_mib=mem,compute_apps=apps)

def status(unit):
    s=cmd('systemctl','--user','show',unit,'-pLoadState','-pActiveState','-pMainPID','-pControlPID',
          '-pControlGroup','-pExecMainStatus','-pResult','-pCPUUsageNSec')
    return dict(x.split('=',1) for x in s.splitlines() if '=' in x)
def drained(d):
    c=d.get('ControlGroup')
    e=Path('/sys/fs/cgroup')/c.lstrip('/')/'cgroup.events' if c else None
    return (d.get('ActiveState') in ('inactive','failed') and d.get('MainPID')==d.get('ControlPID')=='0'
            and (e is None or not e.exists() or 'populated 0' in e.read_text().splitlines()))
def stop(unit):
    d=status(unit)
    if not drained(d):
        sp.run(['systemctl','--user','stop',unit],check=False,timeout=6)
        d=status(unit)
    return d

def genuine_row(tag,dispatcher_pid=None):
    token=os.environ['MMD_QUEUE_RUN_TOKEN'];fd=int(os.environ['MMD_GPU_LOCK_FD'])
    until=time.monotonic()+1.5
    while True:
        q=read(Q);f=q.get('release_fence') or {};r=row(q,TASK)
        must(r['status']=='running' and r['spec']==spec(tag) and r.get('run_token')==f.get('token')==token
             and f.get('id')==TASK and f.get('gpu') is True,'not exact native FIFO lease')
        pid,pgid=r.get('pid'),f.get('pgid')
        if dispatcher_pid is not None and pid is None and pgid is None:
            # Official worker spawns precisely our argv then atomically
            # publishes both IDs. Only the actual dispatcher may bridge this gap.
            left=until-time.monotonic()
            must(left>0,'native worker did not publish its own Popen PID')
            time.sleep(min(.12,left))
            continue
        must(type(pid) is int and pid>0 and pgid==pid and (dispatcher_pid is None or pid==dispatcher_pid),
             'recorded native PID/PGID differs')
        must(os.path.samestat(Path(f"/proc/{pid}/fd/{fd}").stat(),LOCK.stat()),'native GPU lock absent')
        return r


def stage_permit(stage,tag,deadline):
    c=read(SRC/'contract.json')
    publish(OUT/f'{stage}-permit.json',dict(scope=c['scope'],mode=stage,out=str(RESULT),owner_gpu_authorized=True,
        owner_approval=spec(tag)['authorization'],gpu_s=GPU_S,prep_only=False,contract_sha256=sha(SRC/'contract.json'),
        source_files={k:sha(SRC/k) for k in ('fit.py','geometry.py','rolling.py','export.py')},
        batch=1,gpu_vendor='TX_RTX5050_ONLY',task_id=TASK,parent_budget_s=PARENT_GPU_S,wall_deadline_utc_s=ABS_STOP-DRAIN,
        deadline_monotonic=deadline,ready_sha256=tag))

def fit_assets():
    p=RESULT/'fit-terminal.json'
    last=RESULT/'checkpoints/latest.json'
    had_terminal=p.is_file()
    t=read(p) if had_terminal else {}
    if not had_terminal and last.is_file():
        t=dict(outcome='DURABLE_CHECKPOINT_AFTER_ENGINEERING_EXIT',checkpoint=read(last))
    d=t.get('checkpoint')
    if d is not None:
        cp=RESULT/'checkpoints'/d['path']
        must(d['next_update'] in ENDS and d['path']==attempt_stem(d['next_update'],d['attempt'])+'.pth'
            and cp.stat().st_size==d['bytes'] and read(last)==d,'unsealed rolling endpoint')
    return dict(terminal_sha256=sha(p) if had_terminal else None,**t)


def verify_h600(fit):
    h=RESULT/'h600';s=h/'seal.json';p=h/'native_candidates.json.gz';v=read(s)
    must(v['images']==600 and v['outcome']=='COMPLETE_WIDE_NATIVE_H600_BANK' and sha(p)==v['sha256']
         and v['checkpoint_sha256']==fit['checkpoint']['sha256'] and v['terminal_parent_sha256']==fit['terminal_sha256']
         and not v['h600_labels_opened'] and not v['test1000_read'],'no valid complete W export')
    return dict(sha256=sha(s),**{'bank':v})

def service(stage,tag):
    r=genuine_row(tag)
    if stage not in UNIT:raise RuntimeError('wrong child role')
    must(cgroup().name==UNIT[stage] and os.getenv('INVOCATION_ID'),'no exact persistent systemd leaf')
    ready(tag)
    stop_mono=float(os.environ['W_NATIVE_HARD_MONO'])
    must(math.isfinite(stop_mono) and time.monotonic()<stop_mono,'native budget expired')
    permit=OUT/f'{stage}-permit.json'
    a=read(permit)
    must(a['deadline_monotonic']==stop_mono and a['ready_sha256']==tag,'wrong exact child permit')
    guard=host().RuntimeGuard(lambda m:print(m,flush=True))
    script={'fit':'fit.py','export':'export.py'}[stage]
    with (OUT/f'{stage}.log').open('x') as lf:
        with sp.Popen([sys.executable,'-Bu',str(SRC/script),'--permit',str(permit),'--out',str(RESULT)],
               stdout=lf,stderr=sp.STDOUT,env={**os.environ,'CUDA_VISIBLE_DEVICES':'0',
                     'W_NATIVE_PARENT_PID':str(r['pid']),'W_NATIVE_LEAF_UNIT':UNIT[stage]}) as child:
            try:
                while child.poll() is None:
                    guard.check()
                    must(min(stop_mono-time.monotonic(),ABS_STOP-DRAIN-time.time())>3,'W lease expired')
                    if stage=='export':must(not Path(os.environ['MMD_PAUSE_FILE']).is_file(),'owner paused native export')
                    time.sleep(1)
                return child.returncode
            finally:
                if child.poll() is None:
                    child.terminate()
                    try:child.wait(timeout=3)
                    except sp.TimeoutExpired:child.kill();child.wait(timeout=2)

def dispatch(tag):
    began=time.monotonic();lag=0.; safe=False; errors=[]; codes={}; fit={}; ex={}; stats={}; dr={}
    try:
        must(os.getenv('CUDA_VISIBLE_DEVICES')=='' and enough_wall(),'late or nonisolated native launch')
        r=genuine_row(tag,dispatcher_pid=os.getpid())
        fd=int(os.environ['MMD_GPU_LOCK_FD'])
        must(os.path.samestat(os.fstat(fd),LOCK.stat()),'parent inherited lock differs')
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        lag=max(0.,time.time()-r['started'])
        stop_mono=began+min(REMAINING_GPU_S-lag,ABS_STOP-time.time())-DRAIN
        left=lambda:min(stop_mono-time.monotonic(),ABS_STOP-DRAIN-time.time())
        y=ready(tag); fs=OUT/'fifo-spec.json'
        review=read(OUT/'independent-review.json')
        must(review['outcome']=='INDEPENDENT_PASS_W_NATIVE_PRECHECK' and review['source_commit']==y['commit']
            and review['ready_sha256']==tag and review['fifo_spec_sha256']==sha(fs)
            and review['whole_image_cpu_preflight_sha256']==y['whole_image_cpu_preflight_sha256'] and read(fs)==spec(tag),
            'independent seal or exact spec missing')
        must(driver()['idle'] and shutil.disk_usage(OUT).free>=EXPECTED['new_disk_bytes'],
             'driver busy/resources not released or storage short')
        h=host()
        def deadline(s,msg):must(left()>s,msg)
        def start(stage):
            deadline(90 if stage=='fit' else 48,'insufficient whole native phase lease')
            p=h.await_low_pressure(check=lambda:deadline(30,'not enough native time'),
                receipt=lambda x:print(stage,x,flush=True),timeout=15,minimum_available=10*G,
                memory_limit=9*G,minimum_memory=9*G,swap_limit=0,requested_swap=0)
            ttl=int(left())
            deadline(20,'too late after host qualification')
            stage_permit(stage,tag,stop_mono)
            env={k:os.environ[k] for k in ('MMD_QUEUE_RUN_TOKEN','MMD_GPU_LOCK_FD','MMD_PAUSE_FILE')}
            env.update(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',
                HF_HUB_OFFLINE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                W_NATIVE_HARD_MONO=str(stop_mono))
            opt=['Type=exec','Nice=19','IOSchedulingClass=idle','UMask=0077','CPUAccounting=yes','CPUQuota=200%',
                 'CPUAffinity=2 3','KillMode=control-group','TimeoutStopSec=4s','OOMPolicy=kill','Restart=no',
                 'TasksMax=32','RuntimeMaxSec='+str(ttl),*h.property_args(p)]
            argv=['systemd-run','--user','--wait','--pipe','--unit='+UNIT[stage].removesuffix('.service'),
                  '--working-directory='+str(ROOT),*['-p'+o for o in opt],
                  *['--setenv='+k+'='+v for k,v in env.items()],str(PY),'-Bu',str(SRC/'native.py'),'service',stage,tag]
            codes[stage]=sp.run(argv,timeout=ttl+5).returncode
            must(drained(stop(UNIT[stage])) and driver()['idle'],stage+' did not actually release')
        with h.one_recovery_lease():
            RESULT.mkdir(mode=0o700,exist_ok=True)
            must(not any(RESULT.iterdir()),'no automatic replay or reclaim of W result paths')
            start('fit');fit=fit_assets()
            ck=fit.get('checkpoint') or {}
            if fit.get('outcome')=='COMPLETE_FROZEN_WIDE_FIT' and ck.get('next_update')==7569:
                try:
                    if not Path(os.environ['MMD_PAUSE_FILE']).is_file():
                        start('export'); ex=verify_h600(fit)
                except Exception as e:errors.append('export '+repr(e))
    except Exception as e:errors.append(repr(e))
    finally:
        try:
            stats={k:stop(u) for k,u in UNIT.items()}
            dr=driver();safe=all(drained(v) for v in stats.values()) and dr['idle']
        except Exception as e:errors.append('release '+repr(e))
        if not fit:
            try:fit=fit_assets()
            except Exception as e:errors.append('fit status '+repr(e))
        elapsed=lag+time.monotonic()-began
        valid=safe and elapsed+PARENT_GPU_S<=GPU_S and time.time()<ABS_STOP
        def state():
            if not valid:return 'RESOURCES_UNVERIFIED_OR_BUDGET_STOP'
            if ex and codes.get('export')==0:return 'COMPLETE'
            if (fit.get('outcome')=='COMPLETE_FROZEN_WIDE_FIT' and fit.get('checkpoint',{}).get('next_update')==7569):
                return 'W_FIT_SEALED_EXPORT_DEPENDENCY_BLOCKED'
            if fit.get('outcome')=='BOUNDARY_HOLD' and codes.get('fit')==0:return 'BOUNDARY_HOLD'
            return 'ENGINEERING_OR_BUDGET_STOP'
        outcome=state()
        rc=0 if outcome in ('COMPLETE','BOUNDARY_HOLD','W_FIT_SEALED_EXPORT_DEPENDENCY_BLOCKED') else (1 if safe else 77)
        publish(OUT/'gpu-terminal.json',dict(outcome=outcome,exit_code=rc,gpu_lock_seconds=elapsed,gpu_seconds_cap=GPU_S,parent_budget_s=PARENT_GPU_S,cumulative_gpu_lock_seconds=elapsed+PARENT_GPU_S,
                verified_gpu_release=safe,hard_stop_utc=ABS_STOP,fit=fit,export=ex,services=stats,driver=dr,
                returncodes=codes,errors=errors,scoring_started=False,h600_labels_read=False,test1000_read=False))
    return rc

if __name__=='__main__':
    a=sys.argv[1:]
    if a[0]=='plan':plan(a[1],a[2])
    elif a[0]=='bind-spec':signed_spec(a[1])
    elif a[0]=='gpu':raise SystemExit(dispatch(a[1]))
    elif a[0]=='service':raise SystemExit(service(a[1],a[2]))
    else:raise RuntimeError('unknown native CLI')
