"""Native FIFO stage; retain original GPU lock through child exit + driver drain; detached CPU only."""
import ast,fcntl,hashlib,importlib.util,json,os,shutil,signal,struct,subprocess as sp,sys,time
from pathlib import Path
import boundary

R=Path.home()/'projects/mmd'
PRIOR=R/'runs/research/clean1400-edge320-20261219a-v3'
OUT=R/'runs/research/clean1400-edge320-20261219a-r1'
PRIORSHA='19e69198a4c727b26d5009107debe9d3d9bbd7b490e656fd938b8cf5aff31d0d'
PRIOR_ID='clean1400-edge320-20261219a'
PREDECESSOR='clean1400-image-presence-20261219a'
D=Path(__file__).resolve().parent
ID='clean1400-edge320-20261219a-r1'
AUTH='Sentinel_9b4f8afe789c81918a5214ba58dc457a'
UNIT='mmd-'+ID+'-gpu.service'
CPUUNIT='mmd-'+ID+'-score.service'
U=R/'runs/ops/training-queue'
REL=U/'deploy-fault-isolation-20261219/release.py'
HOST=R/'runs/ops/recovery-memory-v1-20261218a/admission.py'
GUARD=R/'runs/ops/cpu-sidecar-guard-20261217a'
LOCK=R/'runs/ops/mmd-next-stage-20261209.gpu.lock'
GP=R/'.r45-envs/ltdetr/bin/python'
CP=R/'.sam-envs/g1-411f0f1/venv/bin/python'
CAP=dict(gpu_s=1200,cpu_s=2100,wall_s=2400,ram=5<<30,reserved=4<<30,disk=int(.60*(1<<30)),swap=0)
# The #180 terminal already debits its first 8 sec of preparatory work.
# Another 8 sec is charged here for this cold deployment/handoff, never refunded.
PRIOR_CPU=8.045933
PRIOR_WALL=29.05432860692963
DEBIT_CPU=PRIOR_CPU+8
DEBIT_WALL=PRIOR_WALL+8
L='astra-codino-l-e24-continue-20261218a-order-r1'

def j(p):return json.loads(Path(p).read_bytes())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def save(name,d):
    p=OUT/name;t=p.with_suffix(p.suffix+'.tmp')
    with t.open('x') as f:
        json.dump(d,f,allow_nan=False,separators=(',',':'));f.write('\n');f.flush();os.fsync(f.fileno())
    if p.exists():raise ValueError('attempt to overwrite independent receipt')
    t.rename(p)

def module(name,p):
    a=importlib.util.spec_from_file_location(name,p)
    m=importlib.util.module_from_spec(a)
    sys.path.insert(0,str(Path(p).resolve().parent))
    try:a.loader.exec_module(m)
    finally:sys.path.pop(0)
    return m

def ready():
    if D!=OUT/'source' or Path.cwd()!=R:raise ValueError('wrong isolated source/root')
    z=j(OUT/'ready.json');f=OUT/'freeze.json'
    if (z['approval']!=AUTH or z['limits']!=CAP or z['freeze_sha256']!=sha(f) or
        z['boundary_authority_sha256']!=sha(OUT/'boundary-authority.json')):
        raise ValueError('not the fixed authorized manifest')
    if any(sha(D/k)!=v for k,v in z['files'].items()):raise ValueError('changed source')
    if any(sha(R/k)!=v for k,v in z['support'].items()):raise ValueError('changed mature guard')
    if z['permit_sha256']!=sha(OUT/'permit.json') or j(OUT/'permit.json')['owner_approval']!=AUTH:
        raise ValueError('changed or unapproved exact extraction permit')
    old=PRIOR/'extract-terminal.json'
    if sha(old)!=PRIORSHA or z['prior_attempt_sha256']!=PRIORSHA:
        raise ValueError('changed #180 terminal')
    prior=j(old)
    if (prior['outcome']!='ENGINEERING_STOP' or prior['gpu_lock_s']!=0 or
        prior['feature_sha'] is not None or not prior['verified_gpu_release'] or
        prior['cpu_s']!=PRIOR_CPU or prior['wall_s']!=PRIOR_WALL or
        any((PRIOR/k).exists() for k in ('feature-started','feature.json','strips.npy','strips.partial.npy'))):
        raise ValueError('not the known featureless pre-lock #180 stop')
    if any(sha(OUT/k)!=sha(PRIOR/k) for k in
           ('B.json','H-query.json','freeze.json','permit.json','boundary-authority.json','l-release-admission.json')):
        raise ValueError('changed original plans, source scope or actual E7 lineage')
    return z

def stat_group():
    return Path('/sys/fs/cgroup')/next(l[3:].lstrip('/') for l in Path('/proc/self/cgroup').read_text().splitlines() if l.startswith('0::'))

def cstat(cg):
    return {k:int(x) for k,x in [v.split() for v in (cg/'cpu.stat').read_text().splitlines()]}['usage_usec']/1e6

def pidactive(unit):
    z=sp.run(['systemctl','--user','show',unit,'-p','ActiveState','--value'],text=True,capture_output=True,timeout=4)
    if z.returncode:raise RuntimeError('cannot check systemd lifecycle')
    return z.stdout.strip() in ('active','activating','deactivating')

def unit_args(u,mode,mem,quota,wall,aff=None):
    a=['systemd-run','--user','--unit='+u,'--working-directory='+str(R)]
    if mode=='gpu':a+=['--wait']
    opts=[f'MemoryMax={mem}','MemorySwapMax=0','MemoryAccounting=yes',f'CPUQuota={quota}%',
        'Nice=19','IOSchedulingClass=idle','UMask=0077',f'RuntimeMaxSec={wall}','TimeoutStopSec=4s',
        'KillMode=control-group','OOMPolicy=kill','Restart=no','Type=exec','TasksMax=20',
        'StandardOutput=append:'+str(OUT/(mode+'.log')),'StandardError=append:'+str(OUT/(mode+'.log'))]
    if aff is not None:opts+=['CPUAffinity='+str(aff)]
    return [*a,*['--property='+x for x in opts],'--setenv=CUDA_VISIBLE_DEVICES=','--setenv=PYTHONDONTWRITEBYTECODE=1',
            '/usr/bin/python3','-Bu',str(D/'dispatch.py'),mode]

def feature_valid():
    rec=OUT/'feature.json'
    x=j(rec)
    if x['exit_code'] or x['freeze_sha256']!=sha(OUT/'freeze.json') or x['rows']!=7142:
        raise ValueError('feature receipt does not bind the frozen input rows')
    p=OUT/'strips.npy'
    with p.open('rb') as f:
        if f.read(8)!=b'\x93NUMPY\x01\x00':raise ValueError('wrong NPY stem/version')
        n=struct.unpack('<H',f.read(2))[0]
        h=ast.literal_eval(f.read(n).decode('latin-1'));offset=f.tell()
    if (tuple(h['shape'])!=(7142,4,4608) or h['descr']!='<f2' or h['fortran_order'] or
        p.stat().st_size!=offset+263282688 or len(x['descriptor_sha256'])!=64):
        raise ValueError('wrong immutable feature bank')
    # Exporter binds full bytes on completion; the scoring child hashes once on consumption.

    return sha(rec)

def mk_spec():
    ready()
    s=dict(id=ID,directory=str(OUT/'fifo'),cwd=str(R),gpu=False,authorized=True,
           after=[L],terminal_receipt=str(OUT/'extract-terminal.json'),
           protected_cpu_tail=dict(units=[CPUUNIT],entry=str(D/'dispatch.py'),sha256=sha(D/'dispatch.py'),gpu_lock=str(LOCK)),
           stages=[dict(name='extract_320_then_launch_cpu_tail',argv=['/usr/bin/python3','-Bu',str(D/'dispatch.py'),'dispatch'])],
           env=dict(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'))
    module('new_fifo_validator',U/'deploy-fault-isolation-20261219/queue.py').validate(s)
    save('fifo-spec.json',s)

def enroll_check():
    q=j(U/'state.json')
    active=[a for a in q['tasks'] if a['status']=='running']
    if len(active)!=1 or active[0]['spec']!=j(OUT/'fifo-spec.json') or q['paused']:
        raise ValueError('not dispatched by checked live FIFO')
    if q['release_fence']['id']!=ID or not os.environ.get('MMD_QUEUE_RUN_TOKEN'):
        raise ValueError('no existing FIFO resource fence')
    def prior_row(id):
        found=[x for x in q['tasks'] if x['spec']['id']==id]
        if len(found)!=1:raise ValueError('prior FIFO row not unique')
        return found[0]
    previous=prior_row(PRIOR_ID)
    preceding=prior_row(PREDECESSOR)
    permit=j(OUT/'resume-owner-permit.json')
    if (set(permit)!={'owner_approval','prior_attempt_sha256'} or
        not isinstance(permit['owner_approval'],str) or not permit['owner_approval'].startswith('Sentinel_') or
        permit['owner_approval']==AUTH or permit['prior_attempt_sha256']!=PRIORSHA):
        raise ValueError('missing explicit continuation approval')
    if (previous.get('status')!='failed' or not previous.get('release_proof',{}).get('safe') or
        previous.get('formal_terminal',{}).get('sha256')!=PRIORSHA):
        raise ValueError('missing #180 formal predecessor and release')
    if preceding.get('status') not in ('done','completed','succeeded','failed','interrupted','cancelled','canceled','skipped') or not preceding.get('release_proof',{}).get('safe'):
        raise ValueError('running §3 did not prove actual safe release')
    b=boundary.verify(R,OUT/'boundary-authority.json',OUT/'l-release-admission.json',q)
    save('l-boundary-verified.json',b)

def options():
    return dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONNOUSERSITE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')

def status0():
    return dict(wall=time.monotonic(),cpu=cstat(stat_group()),group=stat_group())

def guard(start,prior_cpu=DEBIT_CPU,prior_wall=DEBIT_WALL):
    if time.monotonic()-start['wall']+prior_wall>=CAP['wall_s']-5 or cstat(start['group'])-start['cpu']+prior_cpu>=CAP['cpu_s']-5:
        raise TimeoutError('hard stage resources')
    n=sum(f.stat().st_size for base in (PRIOR,OUT) for f in base.rglob('*') if f.is_file() and not f.is_symlink())
    if n>=CAP['disk']-(2<<20):raise TimeoutError('disk hard stage cap')
    if (start['group']/'memory.swap.current').read_text().strip()!='0':raise ValueError('swap must stay zero')

def child(py,mode,fd,start,deadline=None,pc=DEBIT_CPU,pw=DEBIT_WALL):
    lease=() if fd is None else (fd,)
    env=options()
    args=[str(py),'-Bu',str(D/'study.py'),mode,str(R),str(OUT)]
    if fd is not None:
        env.update(CUDA_VISIBLE_DEVICES='0',MMD_GPU_LOCK_FD=str(fd),MMD_STAGE_DEADLINE_MONO=str(deadline))
        args+=['--permit',str(OUT/'permit.json')]
    p=None
    try:
        with (OUT/(mode+'-child.log')).open('xb') as f:
            p=sp.Popen(args,env=env,stdout=f,stderr=sp.STDOUT,start_new_session=True,pass_fds=lease)
            while p.poll() is None:
                guard(start,pc,pw)
                if deadline is not None and time.monotonic()>=deadline-3:raise TimeoutError('GPU lock hard cap')
                time.sleep(.3)
            if p.returncode:raise RuntimeError(f'{mode} child exit {p.returncode}')
    finally:
        if p is not None and p.poll() is None:
            os.killpg(p.pid,signal.SIGTERM)
            try:p.wait(.7)
            except sp.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait(2)
        if p is not None:
            try:os.killpg(p.pid,0)
            except ProcessLookupError:pass
            else:raise RuntimeError('study subprocess group still active')

def gpu():
    r=ready();a=status0();begin=None;held=0.;ok=False;err=None;release=False;idle=None
    rel=module('gpu_release_pinned',REL)
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(InterruptedError('service signal')))
    try:
        if int((a['group']/'memory.max').read_text())!=CAP['ram'] or int((a['group']/'memory.swap.max').read_text())!=0:
            raise ValueError('wrong GPU/host cgroup')
        if not shutil.disk_usage(OUT).free>=CAP['disk']+512*(1<<20):raise ValueError('no disk margin')
        host=module('actual_host_guard',HOST);seen=[]
        try:
            host.await_low_pressure(receipt=seen.append,check=lambda:guard(a),timeout=21,
                    memory_limit=CAP['ram'],minimum_memory=CAP['ram'],minimum_available=8*(1<<30),swap_limit=0,requested_swap=0)
        finally:save('host-admission.json',seen)
        with LOCK.open('r+b') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);begin=time.monotonic()
            try:
                starting=rel.gpu_snapshot()
                if starting['compute_apps']:raise ValueError('GPU held by another task')
                drv=sp.check_output(['nvidia-smi','--query-gpu=name,memory.free','--format=csv,noheader,nounits'],text=True,timeout=4).strip()
                if '5050' not in drv or float(drv.rsplit(',',1)[1])*2**20<CAP['reserved']:raise ValueError('wrong GPU/free memory')
                child(GP,'extract',f.fileno(),a,begin+CAP['gpu_s'])
                ok=True
            finally:
                try:
                    for _ in range(4):
                        idle=rel.gpu_snapshot()
                        start=starting if 'starting' in locals() else None
                        if (start is not None and not idle['compute_apps'] and idle['devices_mib'].keys()==start['devices_mib'].keys()
                            and all(v<=start['devices_mib'][k]+160 for k,v in idle['devices_mib'].items())):
                            release=True;break
                        time.sleep(.3)
                finally:held=time.monotonic()-begin
            # Process group and driver checks occur before with-finally releases the canonical flock.
        ok=ok and release and held<=CAP['gpu_s']
        if ok:feature_valid()
    except BaseException as e:err=repr(e);ok=False
    try:
        if begin is None:
            idle=rel.gpu_snapshot()
            release=not idle['compute_apps']
        save('extract-terminal.json',dict(outcome='COMPLETE' if ok else 'ENGINEERING_STOP',
          exit_code=int(not ok),stage='FEATURES_ONLY',verified_gpu_release=release,driver=idle,
          source=r['source'],feature_sha=sha(OUT/'feature.json') if (OUT/'feature.json').is_file() else None,
          cpu_s=cstat(a['group'])-a['cpu']+DEBIT_CPU,
          wall_s=time.monotonic()-a['wall']+DEBIT_WALL,gpu_lock_s=held,
          prior_attempt_sha256=PRIORSHA,prior_cpu_s=PRIOR_CPU,prior_wall_s=PRIOR_WALL,
          ram_peak=int((a['group']/'memory.peak').read_text()),error=err))
    finally:raise SystemExit(int(not ok))

def start_score():
    # After verified GPU release, CPU denial never erases a successful capture.
    g=j(OUT/'extract-terminal.json')
    if g['exit_code'] or not g['verified_gpu_release'] or g['feature_sha']!=feature_valid():
        raise ValueError('GPU result not separately sealed/released')
    if not pidactive('mmd-cpu-sidecar-guard-20261217a.service'):
        raise RuntimeError('original shared watcher is not active; preserve CPU-tail pending')
    command=['/usr/bin/python3','-Bu',str(GUARD/'control.py'),'reserve',CPUUNIT,'4','6','3072','0']
    sp.run(command,check=True,timeout=10,capture_output=True,text=True)
    remaining=int(CAP['wall_s']-g['wall_s']-4)
    if remaining<10:raise TimeoutError('not enough remaining service wall')
    sp.run(unit_args(CPUUNIT,'score',3*(1<<30),100,remaining,6),check=True,timeout=6)

def score():
    r=ready();g=j(OUT/'extract-terminal.json');s=status0()
    if not g['verified_gpu_release'] or g['feature_sha']!=feature_valid():raise ValueError('GPU seal/restoration not proved')
    if int((s['group']/'memory.max').read_text())!=3*(1<<30) or int((s['group']/'memory.swap.max').read_text())!=0 or os.sched_getaffinity(0)!={6}:
        raise ValueError('CPU sidecar missing verified isolation')
    with (GUARD/'replay-heavy.lock').open('r+b') as lf:
        ok=False
        try:
            fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
            child(CP,'score',None,s,pc=g['cpu_s'],pw=g['wall_s'])
            z=j(OUT/'result.json')
            if z['exit_code'] or set(z['scores'])!={'REF','EDGE','PERM'}:raise ValueError('formal score receipt absent')
            ok=True;err=None
        except Exception as x:err=repr(x)
    save('score-terminal.json',dict(outcome='COMPLETE' if ok else 'ENGINEERING_STOP',exit_code=int(not ok),error=err,
        source=r['source'],feature_sha=g['feature_sha'],gpu_lock_s=g['gpu_lock_s'],retry_requires_no_reextract=True,
        cpu_s=cstat(s['group'])-s['cpu']+g['cpu_s'],wall_s=time.monotonic()-s['wall']+g['wall_s'],
        result_sha=sha(OUT/'result.json') if ok else None))
    raise SystemExit(int(not ok))

def dispatch():
    ready();enroll_check()
    (OUT/'claimed').open('x').close()
    a=sp.run(unit_args(UNIT,'gpu',CAP['ram'],200,1300),capture_output=True,text=True,timeout=1305)
    if pidactive(UNIT):raise RuntimeError('GPU service is not truly terminal')
    if not (OUT/'extract-terminal.json').exists():
        save('extract-terminal.json',dict(outcome='ENGINEERING_STOP',exit_code=1,verified_gpu_release=False,error='missing service receipt'))
    g=j(OUT/'extract-terminal.json')
    if a.returncode or g['exit_code'] or not g['verified_gpu_release']:raise SystemExit(1)
    try:start_score()
    except Exception as e:
        save('score-pending.json',dict(outcome='CPU_TAIL_WAITING_RESOURCE_ADMISSION',error=repr(e),feature_sha=g['feature_sha'],
               ready_no_reextract=True))
    # The FIFO terminal belongs only to extraction; detached CPU formal AP has its own terminal.
    raise SystemExit(0)

if __name__=='__main__':
    {'spec':mk_spec,'dispatch':dispatch,'gpu':gpu,'score':score,'score-after-release':start_score}[sys.argv[1]]()
