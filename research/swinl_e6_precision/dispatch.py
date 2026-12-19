"""Original FIFO GPU only, then independently guarded CUDA-hidden CPU score."""
from common import *
import fcntl,resource,signal,subprocess as sp

def call(*argv,timeout=5):return sp.check_output(argv,text=True,timeout=timeout)
def prop(unit):
    r=sp.run(['systemctl','--user','show',unit,*['-p'+x for x in ('ActiveState','SubState','InvocationID',
           'MainPID','ControlPID','ControlGroup','ExecMainStatus','Result')]],text=True,capture_output=True,timeout=4)
    return dict(l.split('=',1) for l in r.stdout.splitlines() if '=' in l)
def drained(s):
    f=Path('/sys/fs/cgroup')/s.get('ControlGroup','').lstrip('/')/'cgroup.events'
    return s.get('ActiveState') in ('inactive','failed') and s.get('MainPID')==s.get('ControlPID')=='0' and (
       not s.get('ControlGroup') or (f.is_file() and 'populated 0' in f.read_text().splitlines()))
def gpu():
    return dict(apps=call('nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits').splitlines(),
       used=[int(x) for x in call('nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits').splitlines()])
def expected(tag):
    return dict(id=RUN_ID,directory=str(OUT/'fifo'),cwd=str(ROOT),gpu=True,authorized=True,authorization=RECOVERY_AUTH,
        terminal_receipt=str(OUT/'complete.json'),stages=[dict(name='one_L_E6_forward_per_H600_image_five_arms',
           argv=['/usr/bin/python3','-Bu',str(D/'dispatch.py'),'gpu',tag])],
        env=dict(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'))
def systemd(unit,python,entry,args,properties,env,blocking):
    a=['systemd-run','--user','--unit='+unit.removesuffix('.service'),'--working-directory='+str(ROOT)]
    if blocking:a+=['--wait','--pipe','--collect']
    p=['Type=exec','Nice=19','IOSchedulingClass=idle','UMask=0077','MemoryAccounting=yes','MemorySwapMax=0',
       'KillMode=control-group','TimeoutStopSec=3s','OOMPolicy=kill','TasksMax=24','Restart=no',*properties]
    e=dict(PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
           OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',NUMBA_NUM_THREADS='1',HF_HUB_OFFLINE='1',**env)
    return [*a,*['-p'+x for x in p],*['--setenv='+k+'='+v for k,v in e.items()],str(python),'-Bu',str(entry),*args]
def do_gpu(tag):
    zr,fence=live_row()
    g0=gpu()
    began=time.monotonic()-(time.time()-zr['started'])
    stop=began+GPU_S
    must=expected(tag)
    req(zr['spec']==must==rd(OUT/'fifo-spec.json') and not g0['apps'] and max(g0['used'])<=172,
        'scope not exact or active device')
    fd=int(os.environ['MMD_GPU_LOCK_FD'])
    req(os.path.samestat(os.fstat(fd),LEASE.stat()),'worker does not hold canonical GPU lease')
    real=None;rc=None;err=None
    try:
        r=ready(tag)
        with (OUT/'claimed').open('x') as f:f.write(tag+'\n')
        guard=module(HOST,'frozen_gpu_host_guard')
        seen=[]
        try:
            with guard.one_recovery_lease():
                def timecheck():req(time.monotonic()+12<stop,'no remaining GPU lease')
                guard.await_low_pressure(check=timecheck,receipt=seen.append,timeout=15,
                    memory_limit=RAM,minimum_memory=RAM,minimum_available=10*G,swap_limit=0,requested_swap=0)
                remaining=stop-time.monotonic()
                req(remaining>270,'old export duration plus stop margin missing')
                props=['MemoryMax=8G','CPUQuota=200%','CPUAffinity=2 3','RuntimeMaxSec='+str(int(remaining-6)),
                       f'LimitFSIZE={DISK}']
                cmd=systemd(GPUUNIT,GPUENV,D/'gpu.py',(tag,str(stop-9)),props,
                            {'CUDA_VISIBLE_DEVICES':'0','MMD_QUEUE_RUN_TOKEN':os.environ['MMD_QUEUE_RUN_TOKEN']},True)
                publish(OUT/'systemd-admission.json',dict(unit=GPUUNIT,pid=os.getpid(),limits=dict(physical_upper=2,
                           gpu_s=GPU_S,ram=RAM,swap=0,reserved=VRAM),host_samples=seen))
                with (OUT/'gpu.log').open('xb') as log:
                    rc=sp.run(cmd,stdout=log,stderr=sp.STDOUT,timeout=remaining-3).returncode
        finally:
            publish(OUT/'host-admission.json',seen)
    except BaseException as x:
        err=repr(x)
    finally:
        check=prop(GPUUNIT)
        if not drained(check):
            sp.run(['systemctl','--user','stop',GPUUNIT],timeout=5,check=False,capture_output=True)
            check=prop(GPUUNIT)
        if drained(check):
            gg=gpu()
            if not gg['apps'] and all(a<=b+160 for a,b in zip(gg['used'],g0['used'],strict=True)):real=gg
        g=time.monotonic()-began;seal=OUT/'export-seal.json'
        good=rc==0 and not err and seal.is_file() and real is not None and g<=GPU_S and size()<DISK
        publish(OUT/'complete.json',dict(outcome='COMPLETE' if good else 'ENGINEERING_STOP',
           exit_code=0 if good else 1,error=err,service_exit=rc,systemd_terminal=check,
           gpu_lock_s=g,old_gpu_lock_s=GPU_DEBIT,cumulative_gpu_lock_s=GPU_DEBIT+g,verified_gpu_release=real is not None,driver=real,scope=RUN_ID,
           export_seal_sha=sha(seal) if good else None,labels_opened_in_GPU=False))
    raise SystemExit((0 if good else 1) if real is not None else 77)

def start_score(tag):
    ready(tag)
    from score import sealed
    seal,_,q=sealed()
    req(q['paused'] is True and q['pause_policy']==dict(manual=True,system=None) and not q.get('release_fence')
       and not any(x['status']=='running' for x in q['tasks']) and not gpu()['apps'],'actual stable manual exclusive post-GPU scope')
    req(not any((OUT/x).exists() for x in ('score-start.json','score-terminal.json','score.log'))
         and drained(prop(SCOREUNIT)), 'scorer previously started')
    req(call('systemctl','--user','is-active','mmd-cpu-sidecar-guard-20261217a.service').strip()=='active',
        'shared CPU guard unavailable')
    with (GUARD/'replay-heavy.lock').open('r+b') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        z=call('/usr/bin/python3','-Bu',str(GUARD/'control.py'),'reserve',SCOREUNIT,'4','6','5120','0',timeout=10)
    p=['MemoryMax=5G','CPUQuota=100%','CPUAffinity=6','AllowedCPUs=6',
       f'RuntimeMaxSec={CPU_WALL}',f'LimitCPU={CPU_S}',f'LimitFSIZE={DISK}',
       'StandardOutput=append:'+str(OUT/'score.log'),'StandardError=append:'+str(OUT/'score.log')]
    cmd=systemd(SCOREUNIT,CPUENV,D/'dispatch.py',('cpu-service',tag),p,
              {'CUDA_VISIBLE_DEVICES':'','NUMBA_CACHE_DIR':str(OUT/'numba-cache')},False)
    text=call(*cmd,timeout=7)
    publish(OUT/'score-start.json',dict(outcome='SYSTEMD_ACCEPTED',unit=SCOREUNIT,reply=text,guard=json.loads(z),
          source_bank_sha=seal['bank_sha256'],CPU_S=CPU_S,CPU_WALL=CPU_WALL,CPU_RAM=CPURAM,swap=0,gpu=0))
    print(text,flush=True)

def cpu_service(tag):
    from score import run
    began=time.monotonic();c=cg();e=None;ok=False
    def stop(*_):raise InterruptedError('native CPU service stopped')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGXCPU,stop)
    try:
        with (GUARD/'replay-heavy.lock').open('r+b') as x:
            fcntl.flock(x,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(tag);ok=(OUT/'score-result.json').is_file()
    except BaseException as z:e=repr(z)
    r=resources(c)
    publish(OUT/'score-terminal.json',dict(outcome='COMPLETE' if ok else 'ENGINEERING_STOP',exit_code=0 if ok else 1,
          actual_invocation=os.environ.get('INVOCATION_ID'),error=e,score_sha=sha(OUT/'score-result.json') if ok else None,
          resources=r,wall_s=time.monotonic()-began,gpu=0,preserve_feature_seal=True))
    raise SystemExit(0 if ok else 1)

if __name__=='__main__':
    m,tag=sys.argv[1:]
    if m=='spec':ready(tag);publish(OUT/'fifo-spec.json',expected(tag))
    else:{'gpu':do_gpu,'score-only':start_score,'cpu-service':cpu_service}[m](tag)
