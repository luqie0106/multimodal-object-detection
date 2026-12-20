"""One existing-FIFO HQA row, separate systemd stages, no self-registration."""
from __future__ import annotations
import fcntl,json,os,shutil,subprocess as sp,sys,time
from pathlib import Path
import contract as K

def cmd(*args,timeout=5):
    return sp.check_output(args,text=True,timeout=timeout).strip()

def unit(arm,role):
    return 'mmd-'+K.ID+'-'+arm.lower()+'-'+role+'.service'

def state(na):
    z=cmd('systemctl','--user','show',na,'-pLoadState','-pActiveState','-pMainPID','-pControlPID',
          '-pControlGroup','-pCPUUsageNSec','-pMemoryPeak','-pInvocationID','-pExecMainStatus')
    return dict(v.split('=',1) for v in z.splitlines() if '=' in v)

def drained(st):
    c=st.get('ControlGroup')
    e=Path('/sys/fs/cgroup')/c.lstrip('/')/'cgroup.events' if c else None
    return (st.get('ActiveState') in ('inactive','failed') and st.get('MainPID')==st.get('ControlPID')=='0'
            and (e is None or not e.exists() or 'populated 0' in e.read_text().splitlines()))

def driver():
    p=cmd('nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits')
    z=cmd('nvidia-smi','--query-gpu=name,memory.used','--format=csv,noheader,nounits')
    K.need(not p and len(z.splitlines())==1 and '5050' in z and int(z.rsplit(',',1)[1])<=172,'physical driver is not released')
    return z

def queue(digest,pid,token,fd,wait=False):
    S=K.spec(digest)
    want=time.monotonic()+1.6
    while True:
        q=K.read(K.QUEUE);f=q.get('release_fence') or {}
        all_running=[r for r in q['tasks'] if r['status']=='running']
        K.need(len(all_running)==1,'not current native sole running row')
        r=all_running[0]
        K.need(r['spec']==S and r.get('run_token')==token==f.get('token') and f.get('id')==K.ID and
               f.get('gpu') is True and r.get('stage')==0 and not r.get('resume'),'native row/fence/approval mismatch')
        rp,pg=r.get('pid'),f.get('pgid')
        if rp is None and pg is None and wait and time.monotonic()<want:
            time.sleep(.08);continue
        K.need(type(rp) is int and rp==pg==pid and pid>0,'mismatched native process group')
        K.need(os.path.samestat(Path(f'/proc/{pid}/fd/{fd}').stat(),K.LOCK.stat()),'native inherited GPU lock differs')
        K.need(os.environ.get('MMD_PAUSE_FILE')==str(Path(S['directory'])/'pause.request'),'wrong owner stop path')
        return r

def cg():
    d=Path('/proc/self/cgroup').read_text()
    return Path('/sys/fs/cgroup')/next(v[3:].lstrip('/') for v in d.splitlines() if v.startswith('0::'))

def bytes_used():
    seen=set();total=0
    for side in ('PLACEBO','HARD','score'):
        for p in (K.RUN/side).rglob('*'):
            if p.is_file():
                st=p.stat();key=(st.st_dev,st.st_ino)
                if key not in seen:
                    total+=st.st_size;seen.add(key)
    return total

def stats(c):
    q={x:int((c/x).read_text()) for x in ('memory.current','memory.peak','memory.swap.current')}
    q['cpu_us']=int(dict(v.split() for v in (c/'cpu.stat').read_text().splitlines())['usage_usec'])
    return q

def inner_identity(arm,role):
    K.fusion()
    K.need(arm==os.getenv('HQA_BRANCH') and role==os.getenv('HQA_STAGE') and (arm,role) in K.ORDER,'service scope mismatch')
    digest=os.environ['HQA_APPROVAL_SHA']
    r=queue(digest,int(os.environ['HQA_PARENT_PID']),os.environ['MMD_QUEUE_RUN_TOKEN'],int(os.environ['HQA_PARENT_FD']))
    c=cg()
    K.need(c.name==unit(arm,role) and os.getenv('INVOCATION_ID') and
           0<int((c/'memory.max').read_text())<=K.LIMIT['host_max'] and (c/'memory.swap.max').read_text().strip()=='0'
           and len(os.sched_getaffinity(0))==1,'missing exact independent cgroup protections')
    return r,c

def leaf_gate(arm,role):
    K.need(os.getenv('CUDA_VISIBLE_DEVICES')=='0','leaf must explicitly own the one accelerator')
    r,c=inner_identity(arm,role)
    t=0.
    def gate():
        nonlocal t
        if time.monotonic()-t<1.:return
        inner_identity(arm,role)
        K.need(stats(c)['memory.swap.current']==0,'actual swap guard')
        t=time.monotonic()  # scientific code distinguishes no next update from sealing a ready boundary
    gate();return gate

def supervisor(arm,role):
    K.need(os.getenv('CUDA_VISIBLE_DEVICES')=='0','native service scope')
    r,c=inner_identity(arm,role)
    a=os.environ['HQA_APPROVAL_SHA'];K.check_review(K.authority(a),a)
    p=K.RUN/arm
    g=K.module(K.pin(K.HOST,K.HOST_SHA),'hqa_existing_memory_guard')
    start=time.monotonic()
    b=stats(c);n=b
    code=125
    reqfile=Path(os.environ['MMD_PAUSE_FILE'])
    stdout=p/f'{role}.log'
    with stdout.open('x',buffering=1) as out:
        emit=lambda z:out.write(json.dumps(z,sort_keys=True,allow_nan=False)+'\n')
        safe=g.RuntimeGuard(emit); child=None
        try:
            child=sp.Popen([str(K.PY),'-Bu',str(K.SOURCE/'child.py'),role,arm],env=os.environ.copy(),
                          stdout=out,stderr=sp.STDOUT)
            while child.poll() is None:
                safe.check();inner_identity(arm,role)
                n=stats(c)
                K.need(n['memory.swap.current']==0 and bytes_used()<K.LIMIT['new_disk'],'actual swap or disk guard')
                K.need(min(float(os.environ['HQA_HARD_MONO'])-time.monotonic(),
                             float(os.environ['HQA_HARD_UTC'])-time.time())>3.,'true native lease elapsed')
                if reqfile.exists():
                    # The child stops at its next safe update/chunk; ask only our service leaf.
                    K.need(float(os.environ['HQA_HARD_MONO'])-time.monotonic()>10.,'paused near lease end')
                time.sleep(.65)
            code=child.returncode
        finally:
            if child is not None and child.poll() is None:
                child.terminate()
                try:child.wait(timeout=2)
                except sp.TimeoutExpired:child.kill();child.wait(timeout=2)
            n=stats(c)
            emit(dict(exit=code,child_exit=child.returncode if child else None,
                      seconds=time.monotonic()-start,total_cpu_s=(n['cpu_us']-b['cpu_us'])/1e6,peak_bytes=n['memory.peak']))
            out.flush();os.fsync(out.fileno())
            K.write(p/f'{role}.resources.json',dict(scope='HQA_ONE_REAL_SERVICE',arm=arm,stage=role,child_code=code,
                usage_cpu_s=(n['cpu_us']-b['cpu_us'])/1e6,remaining_monotonic_s=float(os.environ['HQA_HARD_MONO'])-time.monotonic(),
                wall_s=time.monotonic()-start,peak_bytes=n['memory.peak'],swap=n['memory.swap.current'],
                invocation=os.getenv('INVOCATION_ID')))
    return code

def process(digest):
    K.fusion()
    K.need(os.getenv('CUDA_VISIBLE_DEVICES')=='' and Path(__file__).resolve()==K.SOURCE/'dispatch.py',
           'wrapper must be staged exactly, CUDA hidden')
    began=float(time.monotonic())
    owner=K.authority(digest);review=K.check_review(owner,digest)
    token=os.environ['MMD_QUEUE_RUN_TOKEN'];fd=int(os.environ['MMD_GPU_LOCK_FD'])
    K.need(os.path.samestat(os.fstat(fd),K.LOCK.stat()) and len(token)==32,'genuine inherited lock/token required')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    r=queue(digest,os.getpid(),token,fd,wait=True)
    lag=max(0.,time.time()-r['started'])
    hard_wall=owner['window']['hard_stop_utc']
    limit=min(began+K.LIMIT['gpu_s']-lag,began+K.LIMIT['wall_s']-lag,began+hard_wall-time.time())
    can_do_window=owner['window']['not_before_utc']<=time.time()<=hard_wall and limit-began>1850.
    cpu0=time.process_time()
    e=dict(complete=[],known_cpu=0.,started=time.time(),errors=[])
    fault=None
    gpudriver=None
    last=None
    g=K.module(K.pin(K.HOST,K.HOST_SHA),'hqa_original_host_admission')
    def left():return min(limit-time.monotonic(),hard_wall-time.time())
    def admission():
        queue(digest,os.getpid(),token,fd)
        K.need(left()>40. and not Path(os.environ['MMD_PAUSE_FILE']).exists() and
          e['known_cpu']<K.LIMIT['cpu_s'] and shutil.disk_usage(K.RUN).free>=K.LIMIT['new_disk'],
          'deadline, owner or fresh space admission')
        K.need(bytes_used()<K.LIMIT['new_disk'],'prior stage cap exhausted')
    try:
        K.need(can_do_window,'full signed safe execution window unavailable')
        boundary=K.read(K.QUEUE)
        live=next((x for x in boundary['tasks'] if x.get('run_token')==token and x.get('status')=='running'),None)
        e['ordered_prior_gpu_releases']=K.predecessor_receipts(boundary,live)
        # No reusing an old production/training directory or an existing native unit.
        K.need(not (K.RUN/'gpu-terminal.json').exists() and not (K.RUN/'PLACEBO').exists() and not (K.RUN/'HARD').exists(),
           'single immutable paired attempt only')
        for a in ('PLACEBO','HARD'):(K.RUN/a).mkdir(mode=0o700)
        gpudriver=driver()
        with g.one_recovery_lease():
            for arm,role in K.ORDER:
                last=(arm,role)
                admission()
                na=unit(arm,role)
                before=state(na)
                K.need(drained(before) and before.get('InvocationID','') in ('','0'*32),'stale already invoked service path')
                p=K.RUN/arm
                with (p/f'{role}-dispatch.jsonl').open('x',buffering=1) as log:
                    emit=lambda z:log.write(json.dumps(z,allow_nan=False)+'\n')
                    p0=g.await_low_pressure(check=admission,receipt=emit,timeout=24,minimum_memory=8*K.G,
                                         memory_limit=K.LIMIT['host_max'],minimum_available=10*K.G,swap_limit=0,requested_swap=0)
                    K.need(p0['swap_max']==0,'no swap in any stage')
                    ttl=int(left()-12.)
                    admission()
                    opt=['Type=exec','Nice=19','CPUQuota=100%','CPUAffinity=6','CPUAccounting=yes','TasksMax=30',
                         'IOSchedulingClass=idle','KillMode=control-group','TimeoutStopSec=4s','OOMPolicy=kill',
                         'Restart=no','UMask=0077','RuntimeMaxSec='+str(ttl),*g.property_args(p0)]
                    env=dict(HQA_APPROVAL_SHA=digest,HQA_PARENT_PID=str(os.getpid()),HQA_PARENT_FD=str(fd),HQA_HARD_UTC=str(hard_wall),
                           HQA_HARD_MONO=str(limit-10),HQA_BRANCH=arm,HQA_STAGE=role,
                           MMD_QUEUE_RUN_TOKEN=token,MMD_PAUSE_FILE=os.environ['MMD_PAUSE_FILE'],
                           CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',PYTHONPATH='',
                           OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
                    launch=['systemd-run','--user','--wait','--pipe','--unit='+na.removesuffix('.service'),
                         '--working-directory='+str(K.ROOT),*['-p'+x for x in opt],*['--setenv='+k+'='+v for k,v in env.items()],
                         str(K.PY),'-Bu',str(K.SOURCE/'dispatch.py'),'service',arm,role]
                    try:
                        rc=sp.run(launch,stdout=log,stderr=sp.STDOUT,check=False,timeout=ttl+5).returncode
                    except sp.TimeoutExpired:
                        rc=124
                    st=state(na)
                    if not drained(st):
                        sp.run(['systemctl','--user','stop',na],check=True,timeout=6)
                        st=state(na)
                    K.need(drained(st),'native cgroup retained tasks')
                    gpudriver=driver()
                    rm=p/f'{role}.resources.json'
                    own=K.read(rm) if rm.is_file() else None
                    e['complete'].append(dict(arm=arm,stage=role,child_rc=rc,resources=own,release=st,driver=gpudriver))
                    if own is not None:e['known_cpu']+=own['usage_cpu_s']
                    # Native proof must explicitly distinguish a service failure from a complete fit.
                    K.need(rc==0 and own and own['child_code']==0 and own['swap']==0 and own['invocation'] and
                           own['peak_bytes']<=K.LIMIT['host_max'],'stage did not complete; sealed artifacts preserved')
                    if role=='fit':
                        fit=K.read(p/'fit-seal.json')
                        K.need(fit['outcome']=='HQA_E11_FULL_CHECKPOINT_SEALED' and fit['arm']==arm and fit['updates']==700,
                               'not final verified E11')
                    else:
                        ex=K.read(p/'h600/native.receipt.json')
                        K.need(ex['outcome']=='HQA_H600_TWO_VIEW_COMPLETE_WITHOUT_LABELS' and ex['arm']==arm and
                               ex['images']==600 and ex['raw_sha256']==K.sha(p/'h600/native.json.gz') and
                               ex['endpoint_sha256']==K.read(p/'fit-seal.json')['checkpoint_sha256'],'not matched E11 H600 bank')
        x,y=(K.read(K.RUN/a/'fit-seal.json') for a in ('PLACEBO','HARD'))
        K.need(x['sampler_and_flip_sequence_sha256']==y['sampler_and_flip_sequence_sha256'] and
               x['exposure']['selected_gt']==y['exposure']['selected_gt']==222 and left()>0.,'paired realized order/GT quota differs')
        e.update(fit={a:K.sha(K.RUN/a/'fit-seal.json') for a in ('PLACEBO','HARD')},
                 h600={a:K.sha(K.RUN/a/'h600/native.receipt.json') for a in ('PLACEBO','HARD')},
                 actions={a:K.read(K.RUN/a/'fit-seal.json')['exposure'] for a in ('PLACEBO','HARD')})
    except BaseException as exc:
        fault=repr(exc);e['errors'].append(fault)
    try:
        zz=all(drained(state(unit(a,k))) for a,k in K.ORDER)
        gpudriver=driver()
        K.need(zz,'a managed HQA child did not drain')
        e['verified_gpu_release']=True
    except BaseException as exc:
        e['verified_gpu_release']=False;e['errors'].append('original GPU/cgroup release: '+repr(exc))
    dur=time.monotonic()-began+lag
    e['dispatcher_cpu_s']=time.process_time()-cpu0
    total_cpu=e['known_cpu']+e['dispatcher_cpu_s']
    disk=bytes_used()
    good=(e['verified_gpu_release'] and fault is None and len(e['complete'])==len(K.ORDER)
          and dur<=K.LIMIT['gpu_s'] and total_cpu<=K.LIMIT['cpu_s'] and disk<=K.LIMIT['new_disk'])
    rc=0 if good else (1 if e['verified_gpu_release'] else 77)
    why='COMPLETE' if good else ('ENGINEERING_STOP' if e['verified_gpu_release'] else 'UNVERIFIED_NATIVE_RELEASE')
    K.write(K.RUN/'gpu-terminal.json',dict(**e,outcome=why,exit_code=rc,authorization=owner['authorization'],
        review_spec_sha256=review['fifo_spec_sha256'],start_checkpoint_sha256=K.CK_SHA,pair_sha256=K.PAIR_SHA,
        actual_driver=gpudriver,gpu_lock_seconds=dur,cpu_seconds_complete=all(x['resources'] for x in e['complete']),
        cpu_known_s=total_cpu,disk_unique_bytes=disk,last_stage=last,h600_scoring_started=False,test1000_read=False,
        no_automatic_retry=True,scope='COMPLETE denotes sealed resources/endpoint banks, never AP'))
    return rc

if __name__=='__main__':
    a=sys.argv[1:]
    if len(a)==2 and a[0]=='run':raise SystemExit(process(a[1]))
    if len(a)==3 and a[0]=='service':raise SystemExit(supervisor(*a[1:]))
    raise SystemExit('Only sole-operator signed HQA FIFO/leaf modes')
