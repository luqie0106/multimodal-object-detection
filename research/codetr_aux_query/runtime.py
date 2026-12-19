"""Formal release adapter. It does not enqueue, alter resource policy, or self-retry."""
import argparse
import fcntl
from importlib import util
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import time

from seal_frame import digest,publish
from day_window import WINDOW, GPU_MAX, Deadline, admit, wall_cutoff

ROOT=Path.home()/'projects/mmd'
RUN='codetr-b10-aux-query-20261219a'
OUT=ROOT/'runs/research'/(RUN+'-day-window-r1')
SRC=OUT/'source'
LIVE=ROOT/'runs/ops/training-queue/state.json'
GUARD=ROOT/'runs/ops/cpu-sidecar-guard-20261217a'
HOST=ROOT/'runs/ops/recovery-memory-v1-20261218a/admission.py'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
GPUENV=ROOT/'.r45-envs/ltdetr/bin/python'
CPUENV=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
AUTH='Sentinel_c601fdc7373c8191b6f61ccc970072c4'
GPUUNIT='mmd-'+RUN+'-day-window-r1-gpu.service'
CPUUNIT='mmd-'+RUN+'-day-window-r1-cpu.service'
CAP=dict(gpu_s=GPU_MAX,cpu_s=1500,cpu_wall_s=2100,host_ram_bytes=8<<30,
         reserved_bytes=4<<30,cpu_ram_bytes=5<<30,gpu_disk_bytes=int(.65*(1<<30)),new_disk_bytes=int(1.0*(1<<30)),swap=0)
FILES=('inject.py','seal_frame.py','future_infer.py','pool_contract.py','evaluate_pools.py','bind_mature.py','runtime.py','seal_deploy.py','day_window.py')

def rd(p):return json.loads(Path(p).read_bytes())
def need(ok,reason):
    if not ok:raise RuntimeError(reason)
def chk(path,sha):
    need(path.is_file() and digest(path)==sha,'independent asset digest differs: '+str(path))
    return path
def write(path,x):
    publish(path,lambda f:f.write((json.dumps(x,indent=2,allow_nan=False,default=lambda a:a.tolist())+'\n').encode()))
def ready(tag):
    p=rd(chk(OUT/'ready.json',tag))
    need(p['approval']==AUTH and p['budget']==CAP and p.get('gpu_calendar_window')==WINDOW and set(p['files'])==set(FILES),'approved authority/code/cap mismatch')
    for k,v in p['files'].items():chk(SRC/k,v)
    for k,v in p['dependencies'].items():chk(ROOT/k,v)
    pre=rd(chk(OUT/'cold-preflight.json',p['cold_preflight_sha256']))
    need(pre['authorized_source']==p['source'] and pre['h600_images_only']==600 and
         not any(pre[k] for k in ('actual_gpu','actual_forward','actual_h600_pixels','labels')),
         'only genuine cold preflight receipt accepted')
    return p
def spec(tag):
    return dict(id=RUN,directory=str(OUT/'fifo'),cwd=str(ROOT),gpu=True,authorized=True,authorization=AUTH,
                terminal_receipt=str(OUT/'gpu-terminal.json'),
                stages=[dict(name='one_b_e10_native_and_aux_export',argv=['/usr/bin/python3','-Bu',str(SRC/'runtime.py'),'gpu',tag])],
                env=dict(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'))
def queue_task():
    q=rd(LIVE);f=q.get('release_fence') or {}
    rows=[r for r in q['tasks'] if r['spec']['id']==RUN and r['status']=='running'
          and r['run_token']==os.environ.get('MMD_QUEUE_RUN_TOKEN')]
    need(len(rows)==1 and rows[0]['run_token']==f.get('token') and f.get('id')==RUN,'no actual original native GPU lease')
    return rows[0]
def cgroup():
    cg=next(x.split(':',2)[2].lstrip('/') for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
    return Path('/sys/fs/cgroup')/cg
def cgres(c):
    z=dict(l.split() for l in (c/'cpu.stat').read_text().splitlines())
    return dict(cpu_s=int(z['usage_usec'])/1e6,memory_peak=int((c/'memory.peak').read_text()),swap=int((c/'memory.swap.peak').read_text()))
def props(u):
    s=sp.run(['systemctl','--user','show',u,'-pActiveState','-pMainPID','-pControlPID','-pControlGroup',
              '-pCPUUsageNSec','-pExecMainStatus','-pResult'],text=True,capture_output=True,timeout=7)
    return dict(v.split('=',1) for v in s.stdout.splitlines() if '=' in v)
def drained(s):
    p=s.get('ControlGroup','')
    e=(Path('/sys/fs/cgroup')/p.lstrip('/')/'cgroup.events') if p else None
    return (s.get('ActiveState') in ('inactive','failed') and str(s.get('MainPID'))==str(s.get('ControlPID'))=='0'
            and (e is None or not e.exists() or 'populated 0' in e.read_text().splitlines()))
def apps():
    return sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=6).split()
def disk():
    return sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file() and not p.is_symlink())
def frozen_host():
    z=util.spec_from_file_location('aux_existing_host_guard',HOST)
    m=util.module_from_spec(z);z.loader.exec_module(m);return m
def command(u,env,props0,prog,script,ag,wait=False):
    base=['systemd-run','--user','--unit='+u.removesuffix('.service'),'--working-directory='+str(ROOT)]
    if wait:base+=['--wait','--pipe']
    props0=['Type=exec','Nice=19','IOSchedulingClass=idle','UMask=0077','MemoryAccounting=yes','CPUAccounting=yes',
            'MemorySwapMax=0','KillMode=control-group','TimeoutStopSec=4s','OOMPolicy=kill','Restart=no','TasksMax=32']+props0
    common=dict(PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',NUMBA_NUM_THREADS='1',**env)
    return [*base,*['-p'+x for x in props0],*['--setenv='+k+'='+str(v) for k,v in common.items()],
            str(prog),'-Bu',str(SRC/script),*ag]

def gpu(tag):
    st=time.monotonic()
    z=queue_task()
    prior_lock=max(0.,time.time()-z['started'])
    r=ready(tag)
    review=rd(OUT/'independent-review.json')
    need(review['outcome']=='INDEPENDENT_PASS_B_AUX_QUERY_PRECHECK' and review['source']==r['source']
         and review['ready_sha256']==tag and review['fifo_spec_sha256']==digest(OUT/'fifo-spec.json'),
         'independent exact-release review absent')
    fd=int(os.environ['MMD_GPU_LOCK_FD'])
    need(z['spec']==spec(tag) and os.path.samestat(os.fstat(fd),LOCK.stat()) and not apps()
         and not (OUT/'gpu').exists(),'not fresh actual native approved GPU stage')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    clock=None;rv=None;err=None;child=None
    try:
        clock=Deadline(st+CAP['gpu_s']-prior_lock-8,wall_cutoff(z['started']))
        # Real GPU-stage admission, after the shared FIFO lease but before any
        # child or candidate work. No queued-time-only approval.
        accepted_wall=admit()
        clock.require(120)
        write(OUT/'gpu-wall-admission.json',dict(window=WINDOW,admitted_unix=accepted_wall,
             native_lease_started_unix=z['started'],actual_child_cutoff_unix=clock.wall))
        host=frozen_host()
        with host.one_recovery_lease():
            host.await_low_pressure(check=lambda:clock.require(120),
                receipt=lambda s:print('HOST',s,flush=True),timeout=15,memory_limit=8<<30,
                minimum_memory=8<<30,minimum_available=9<<30,swap_limit=0,requested_swap=0)
            admit();clock.require(120)
            folder=OUT/'gpu';folder.mkdir(mode=0o700)
            permit=dict(scope='ONE_FROZEN_B_E10_AUX_FORWARD_NO_TRAIN_NO_PRODUCTION',out=str(folder),approval=AUTH,
                        task_id=RUN,new_explicit_gpu_authorization=True,unit=GPUUNIT,
                        gpu_s=CAP['gpu_s'],disk_bytes=CAP['gpu_disk_bytes'],
                        host_ram_bytes=CAP['host_ram_bytes'],reserved_bytes=CAP['reserved_bytes'],
                        source_sha256=r['files'],gpu_calendar_window=WINDOW,gpu_task_wall_cutoff=clock.wall)
            path=OUT/'gpu-permit.json';write(path,permit)
            left=int(clock.require(120))
            args=command(GPUUNIT,dict(CUDA_VISIBLE_DEVICES=0,MMD_QUEUE_RUN_TOKEN=z['run_token'],
                    MMD_AUX_PARENT_FD=fd,MMD_AUX_QUERY_CUMULATIVE_DEADLINE=clock.steady),
                    ['CPUAffinity=6','CPUQuota=100%','MemoryMax=8G',f'RuntimeMaxSec={left}','LimitCPU=480','LimitFSIZE=8M'],
                    GPUENV,'future_infer.py',['--project',str(ROOT),'--out',str(folder),'--permit',str(path),
                                            '--permit-sha',digest(path)],wait=True)
            # Poll real wall as well as the relative budget. CLOCK_MONOTONIC
            # alone does not detect a Linux suspend across the hard deadline.
            admit();clock.require(120)
            child=sp.Popen(args)
            while True:
                try:rv=child.wait(timeout=min(1.,clock.require()));break
                except sp.TimeoutExpired:pass
    except BaseException as e:err=repr(e)
    finally:
        g=props(GPUUNIT)
        if child is not None and not drained(g):
            sp.run(['systemctl','--user','stop',GPUUNIT],check=False,timeout=7)
            g=props(GPUUNIT)
        if child is not None:
            try:child.wait(timeout=2)
            except sp.TimeoutExpired:
                child.kill();child.wait(timeout=2)
        safe=(drained(g) or child is None and not g.get('ActiveState')) and not apps()
        elapsed=time.monotonic()-st+prior_lock
        cpu_ns=g.get('CPUUsageNSec','')
        cpu=float(cpu_ns)/1e9 if cpu_ns.isdecimal() else None
        native=OUT/'gpu'/'complete.json'
        b=rd(native) if native.is_file() else {}
        if b.get('state')=='COMPLETE_NATIVE_AND_BOTH_AUX_CANDIDATE_BANKS':
            # A retired transient unit may no longer expose CPUUsageNSec.
            # Preserve the child cgroup reading, plus a bound on final fsync/exit.
            cpu=max(cpu or 0.,b['actual_protected_cpu_s']+4.)
        ok=(rv==0 and safe and b.get('images')==600 and cpu is not None
            and elapsed<=CAP['gpu_s'] and time.time()<=WINDOW['close_unix'] and disk()<CAP['new_disk_bytes'])
        write(OUT/'gpu-terminal.json',dict(outcome='COMPLETE' if ok else 'ENGINEERING_OR_RESOURCE_STOP',
              native_status=rv,error=err,resource=dict(gpu_lock_s=elapsed,gpu_child_cpu_s=cpu,prep_cpu_charged_s=12.,
              active_wall_s=elapsed),safe_release=safe,service=g,gpu_calendar_window=WINDOW,gpu_task_wall_cutoff_unix=None if clock is None else clock.wall,
              gpu_child_spawned=child is not None,gpu_bank_sha256=digest(native) if ok else None,
              no_ap=True,no_training=True,automatic_restart=False))
    return 0 if ok else (1 if safe else 77)

def cpu_admission(tag):
    ready(tag)
    q=rd(LIVE);one=[x for x in q['tasks'] if x['spec']['id']==RUN]
    p=OUT/'gpu-terminal.json';g=rd(p)
    need(len(one)==1 and one[0]['status']=='done' and one[0]['release_proof']['safe']
         and one[0]['formal_terminal']['sha256']==digest(p) and g['safe_release'] and g['outcome']=='COMPLETE',
         'actual native phase not complete or GPU not safely released')
    chk(OUT/'gpu'/'complete.json',g['gpu_bank_sha256'])
    return g

def cpu_start(tag):
    g=cpu_admission(tag)
    need(not (OUT/'CPU_STARTED.json').exists() and not (OUT/'cpu-terminal.json').exists(),'one bounded CPU score attempt only')
    need(sp.check_output(['systemctl','--user','is-active','mmd-cpu-sidecar-guard-20261217a.service'],
                         text=True,timeout=6).strip()=='active','protected CPU watcher unavailable')
    q=rd(LIVE)
    need(not q.get('release_fence') and not any(x['status']=='running' for x in q['tasks']) and not apps(),
         'do not compete with a GPU or earlier task')
    c=CAP['cpu_s']-g['resource']['gpu_child_cpu_s']-g['resource']['prep_cpu_charged_s']
    need(c>90,'terminal cumulative CPU budget exhausted')
    with (GUARD/'replay-heavy.lock').open('r+b') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        r=sp.check_output(['/usr/bin/python3',str(GUARD/'control.py'),'reserve',CPUUNIT,'4','6','5120','0'],text=True,timeout=12)
    args=command(CPUUNIT,dict(CUDA_VISIBLE_DEVICES='',NUMBA_CACHE_DIR=str(OUT/'cpu-numba-cache')),
                 ['CPUAffinity=6','AllowedCPUs=6','CPUQuota=100%','MemoryMax=5G','RuntimeMaxSec=2100',f'LimitCPU={int(c)}',
                  'StandardOutput=append:'+str(OUT/'cpu.log'),'StandardError=append:'+str(OUT/'cpu.log')],
                 CPUENV,'runtime.py',['cpu-inner',tag])
    sp.run(args,check=True,timeout=12)
    write(OUT/'CPU_STARTED.json',dict(unit=CPUUNIT,pinned_ready=tag,guard=json.loads(r)))

def score(tag):
    sys.path.insert(0,str(ROOT))
    from bind_mature import bind,PacketBank
    from evaluate_pools import evaluate_matching,evaluate_native
    g=cpu_admission(tag)
    cg=cgroup();start=time.monotonic()
    need(os.getenv('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))==1 and cg.name==CPUUNIT and
         (cg/'memory.swap.max').read_text().strip()=='0' and int((cg/'memory.max').read_text())==5<<30,
         'exact native CPU cgroup and GPU-hidden proof required')
    close=lambda *_:(_ for _ in ()).throw(TimeoutError('protected CPU stop: existing GPU bank and CPU blocks remain intact'))
    signal.signal(signal.SIGTERM,close);signal.signal(signal.SIGXCPU,close)
    cap=CAP['cpu_s']-g['resource']['gpu_child_cpu_s']-g['resource']['prep_cpu_charged_s']
    error=None;ok=False
    try:
        with (GUARD/'replay-heavy.lock').open('r+b') as fd:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            h=frozen_host().RuntimeGuard(lambda r: print(r,flush=True))
            def guard():
                h.check()
                x=cgres(cg)
                need(not x['swap'] and x['cpu_s']+8<cap and time.monotonic()-start+10<CAP['cpu_wall_s']
                     and disk()<CAP['new_disk_bytes'],'cumulative CPU/wall/disk exceeded')
                q=rd(LIVE)
                need(not any(y['status']=='running' and y['spec'].get('gpu') is True for y in q['tasks']),
                     'yield CPU pressure to active GPU')
            banks=PacketBank(OUT/'gpu')
            for name in ('P13E2','P2E2'):
                guard();core,base,ref=bind(ROOT,name)
                n=OUT/'native.json'
                if not n.exists():
                    write(n,dict(gpu_bank_sha256=g['gpu_bank_sha256'],results=evaluate_native(core,banks,guard)))
                else:need(rd(n)['gpu_bank_sha256']==g['gpu_bank_sha256'],'native baseline seal drift')
                receipt=OUT/(name+'.json')
                if not receipt.exists():
                    r=evaluate_matching(core,base,banks,ref,'EXPLICIT_APPROVAL_FOR_EXACT_FOUR_ARM_CPU_REPLAY',
                                        guard,OUT/('replay-'+name),{'gpu_bank_sha256':g['gpu_bank_sha256'],'pool':name,'ready':tag})
                    write(receipt,dict(gpu_bank_sha256=g['gpu_bank_sha256'],results=r))
                else:need(rd(receipt)['gpu_bank_sha256']==g['gpu_bank_sha256'],'mature replay seal drift')
                del core,base,ref
            guard();ok=True
    except BaseException as e:error=repr(e)
    finally:
        x=cgres(cg)
        write(OUT/'cpu-terminal.json',dict(outcome='COMPLETE' if ok else 'SCORE_STOP_BANK_AND_BLOCKS_PRESERVED',
              resource={**x,'total_cpu_s':x['cpu_s']+g['resource']['gpu_child_cpu_s']+g['resource']['prep_cpu_charged_s'],
                        'wall_s':time.monotonic()-start},error=error,scope='one B E10 native GPU candidate seal; separate mature CPU replay',
              results={a:digest(OUT/a) for a in ('native.json','P13E2.json','P2E2.json') if (OUT/a).exists()},
              gpu_bank_sha256=g['gpu_bank_sha256'],release_no_auto_retry=True,production=False,test1000=False))
    return 0 if ok else 1

def entry():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('spec','gpu','score-start','cpu-inner'))
    p.add_argument('tag')
    t=p.parse_args()
    if t.mode=='spec':ready(t.tag);print(json.dumps(spec(t.tag),indent=1));return 0
    if t.mode=='gpu':return gpu(t.tag)
    if t.mode=='score-start':cpu_start(t.tag);return 0
    return score(t.tag)
if __name__=='__main__':raise SystemExit(entry())
