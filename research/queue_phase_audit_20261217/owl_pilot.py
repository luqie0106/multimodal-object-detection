"""OWL-only handoff pilot. Same FIFO, same shared lock, untouched experiment scripts."""
from __future__ import annotations

import fcntl, json, os, re, resource, signal, subprocess as sp, sys, time
from pathlib import Path
from phase_contract import (Journal, TERMINAL, atomic, boot_id, file_stamp, manifest_file, mono, require, sha)

ROOT=Path('/home/luqie/projects/mmd')
JOB=ROOT/'runs/research/owlv2-b700-20261217a'
HERE=Path(__file__).resolve().parent
PROD=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
TORCH=ROOT/'.r45-envs/ltdetr/bin/python'
LIBS=ROOT/'runs/ops/deps-transformers-4.55.4-20261217/py'
GPU_LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
ORIG_QUEUE=ROOT/'runs/ops/training-queue/state.json'
GUARD=ROOT/'runs/ops/cpu-sidecar-guard-20261217a/control.py'
GUARD_UNIT='mmd-cpu-sidecar-guard-20261217a.service'
MODEL_UNIT='mmd-owlv2-b700-gpu-pilot.service'
TAIL_UNIT='mmd-owlv2-b700-cpu-tail.service'
APPROVAL='Sentinel_0212c3b7758c8191ae948c1be4439151'
PILOT_AUTH='Sentinel_b2e860b49ba08191954d37e80e7bf7ca'
FROZEN='64330836cff0eb44b44390edb77bb3699c58717d02503865c20c40ff8da2da0a'
CAPS={'gpu_ns':1200*10**9,'cpu_ns':1800*10**9,'wall_ns':1800*10**9,'disk_bytes':1<<30}
GPU_ASSETS={'raw':'native.jsonl.gz','native':'native.json','first32':'admission32.json'}
CPU_ASSETS={'ap':'scores.json','joint':'joint.json.gz','matches':'gt-matches.json.gz'}
SEC=10**9
FINISH_CPU=2*SEC  # admission reserve, not reported as measured CPU
FINISH_WALL=10*SEC
GPU_RAM=6<<30
CPU_RAM=4<<30
J=Journal(JOB,JOB.name,FROZEN,CAPS,GPU_ASSETS,CPU_ASSETS)
THIS=Path(__file__).resolve()
MANIFEST=HERE/'pilot-source.json'
NTHREADS=('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS')

def read(p):return json.loads(p.read_text())
def call(*args,timeout=5):return sp.check_output(args,text=True,timeout=timeout).strip()
def verify_pilot(expected):
    require(expected and sha(MANIFEST)==expected,'pilot SHA mismatch')
    b=read(MANIFEST)
    require(b['approval']==PILOT_AUTH and b['orig_manifest_sha']==FROZEN,'wrong pilot approval')
    require(all(sha(HERE/name)==h for name,h in b['files'].items()),'pilot source drift')

def verify_original():
    import importlib.util
    sys.path.insert(0,str(JOB))
    st=importlib.util.spec_from_file_location('owl_original_launch',JOB/'launch.py')
    m=importlib.util.module_from_spec(st);st.loader.exec_module(m)
    v=m.verify(FROZEN)
    p=read(JOB/'prep.verified.json')
    require(p['status']=='COMPLETE' and p['gpu_s']==0,'original prep not ready')
    return round((p['cpu_s']+v['transfer_accounted_cpu_s'])*SEC)

def unit(name):
    raw=call('systemctl','--user','show',name,'-p','ActiveState','-p','MainPID','-p','Result',
             '-p','ControlGroup','-p','InvocationID','-p','ExecMainStatus')
    return dict(x.split('=',1) for x in raw.splitlines())

def is_active(u):
    return u.get('ActiveState') in ('active','activating','deactivating','reloading')

def group_path(name,props=None):
    p=(props or {}).get('ControlGroup') or f'/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/app.slice/{name}'
    return Path('/sys/fs/cgroup')/p.lstrip('/')

def group_pids(p):
    if not p.exists():return set()
    files={p/'cgroup.procs',*p.rglob('cgroup.procs')}
    return {int(n) for f in files if f.is_file() for n in f.read_text().split()}

def drained(name,props=None):
    d=props or unit(name); p=group_path(name,d)
    return (not is_active(d) and d.get('MainPID')=='0' and not group_pids(p) and
           (not p.exists() or dict(x.split() for x in (p/'cgroup.events').read_text().splitlines()).get('populated')=='0'))

def my_group(name):
    raw=Path('/proc/self/cgroup').read_text().strip().split('::')[-1].lstrip('/')
    d=Path('/sys/fs/cgroup')/raw
    inv=os.environ.get('INVOCATION_ID','')
    require(d.name==name and bool(re.fullmatch('[0-9a-f]{32}',inv)),'wrong systemd cgroup/invocation')
    return d,inv

def cpu_ns(cg):return int(dict(x.split() for x in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])*1000
def controller_cpu():
    return round(sum(x.ru_stime+x.ru_utime for x in (resource.getrusage(resource.RUSAGE_SELF),
                 resource.getrusage(resource.RUSAGE_CHILDREN)))*SEC)
def disk():
    return sum(p.stat().st_size for p in JOB.rglob('*') if p.is_file() and not p.is_symlink())
def wall_start():
    v=read(JOB/'pilot-dispatch-pre.json')
    require(v['boot_id']==boot_id() and v['manifest']==FROZEN,'dispatch or boot identity mismatch')
    require(0<v['start_ns']<=mono(),'invalid monotonic start')
    return v
def elapsed():
    return mono()-wall_start()['start_ns']
def left():
    return CAPS['wall_ns']-elapsed()
def current_fifo():
    j=read(ORIG_QUEUE)
    require([t['spec']['id'] for t in j['tasks'] if t['status']=='running']==[JOB.name],
            'not the existing FIFO claim')
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 'MMD_GPU_LOCK_FD' not in os.environ,'nested GPU owner')

def our_lock():
    st=GPU_LOCK.stat();wanted=(os.major(st.st_dev),os.minor(st.st_dev),st.st_ino)
    for line in Path('/proc/locks').read_text().splitlines():
        p=line.split()
        if not p or '->' in p or 'WRITE' not in p:continue
        for k,x in enumerate(p):
            if re.fullmatch('[0-9a-f]+:[0-9a-f]+:[0-9]+',x):
                a,b,c=x.split(':')
                if (int(a,16),int(b,16),int(c))==wanted:yield int(p[k-1])

def child_fd(pid,fd,cg,lock=GPU_LOCK):
    require(os.path.samestat(os.stat(f'/proc/{pid}/fd/{fd}'),lock.stat()),'child did not inherit this lock inode')
    require(pid in group_pids(cg),'child not in expected live cgroup')
    return pid

def launch_script(interpreter,path,deadline,cpu_cap,cg,fd=None):
    env={**os.environ,**dict.fromkeys(NTHREADS,'1'),'CUDA_VISIBLE_DEVICES':'0' if fd is not None else '',
         'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONDONTWRITEBYTECODE':'1'}
    if fd is not None:
        require(os.path.samestat(os.fstat(fd),GPU_LOCK.stat()) and list(our_lock())==[os.getpid()],'unexpected parent lock owner')
        env.update(PYTHONPATH=str(LIBS),MMD_GPU_LOCK_FD=str(fd),OWL_GPU_END=str(deadline/SEC))
    with (JOB/('pilot-'+path+'.log')).open('xb') as f:
        c=sp.Popen([str(interpreter),'-Bu',str(JOB/(path+'.py'))],cwd=ROOT,env=env,stdout=f,stderr=sp.STDOUT,
                   start_new_session=True,pass_fds=() if fd is None else (fd,))
        try:
            if fd is not None:
                child_fd(c.pid,fd,cg)
                atomic(JOB/'pilot-lock-inheritance.json',
                       {'gpu_unit':MODEL_UNIT,'lock_owner_pid':os.getpid(),'child_pid':c.pid,'lock_fd':fd,
                        'inode':GPU_LOCK.stat().st_ino,'invocation':os.environ['INVOCATION_ID'],'unix_ns':time.time_ns()})
            while c.poll() is None:
                require(mono()<deadline and left()>FINISH_WALL,'original wall/GPU deadline')
                require(cpu_ns(cg)<cpu_cap-FINISH_CPU,'original cumulative CPU cap')
                require(disk()<CAPS['disk_bytes']-(4<<20),'original disk cap')
                time.sleep(.22)
        finally:
            if c.poll() is None:
                os.killpg(c.pid,signal.SIGTERM)
                try:c.wait(timeout=.8)
                except sp.TimeoutExpired:os.killpg(c.pid,signal.SIGKILL);c.wait()
        return c.returncode

def record_complete(s):
    require(s['status'] in TERMINAL,'refuse false completion')
    baseline=wall_start()
    known_pre_ns=baseline['prep_cpu_ns']+baseline['dispatch_cpu_ns']
    r={'outcome':s['status'] if s['status']!='FAILED' else 'ENGINEERING_STOP',
       'phase_outcome':s['status'],'approval':APPROVAL,'manifest_sha':FROZEN,'phase_sha':sha(J.j),
       'cpu_core_s_lower_bound':max(known_pre_ns,s['resources']['cpu_ns'])/SEC,'gpu_lock_s_lower_bound':s['resources']['gpu_ns']/SEC,
       'wall_s_lower_bound':s['resources']['wall_ns']/SEC,'assets':s['assets'],
       'resources_partly_unknown':any(x.get('resource_measurement_incomplete') for x in s['events']),
       'reason':s['events'][-1]['event'],'train':False,'test1000':False,'h600':False}
    p=JOB/'complete.json'
    if p.exists():require(read(p)==r,'conflicting complete.json, no overwrite')
    else:atomic(p,r)
    return r

def force_terminal(kind,why,witness,group_inv=None,cost=None,status='FAILED'):
    d=J.read()
    if d['status'] in TERMINAL:return record_complete(d)
    who=d['claims'].get(kind)
    if who and group_inv is not None:
        require(who['invocation']==group_inv,'different surviving invocation')
    d=J.finish_after_exit(kind,status,why,witness,who,cost)
    return record_complete(d)

def evidence(group,phase,charged=0,held=0):
    return {'cpu_ns':cpu_ns(group)+charged,'gpu_ns':held,'wall_ns':elapsed(),'disk_bytes':disk()}

def cuda_empty():
    return not call('nvidia-smi','--query-compute-apps=pid','--format=csv,noheader')

def gpu():
    cg,inv=my_group(MODEL_UNIT); t=wall_start()
    require(int((cg/'memory.max').read_text())==GPU_RAM and (cg/'memory.swap.max').read_text().strip()=='0','wrong GPU cgroup budget')
    verify_original()
    pre=t['prep_cpu_ns']+t['dispatch_cpu_ns']
    require(J.claim('gpu',MODEL_UNIT,inv),'GPU claim already exists, never rerun')
    # Journal start for the original phase contract is reconciled with the positive dispatch clock at every guard.
    started_lock=None;rel=None;verified={}
    with GPU_LOCK.open('r+b') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        started_lock=mono()
        require('5050' in call('nvidia-smi','--id=0','--query-gpu=name','--format=csv,noheader') and cuda_empty(),'GPU admission')
        code=launch_script(TORCH,'infer',started_lock+min(CAPS['gpu_ns']-FINISH_WALL,left()-FINISH_WALL),
                           CAPS['cpu_ns']-pre,cg,fd.fileno())
        require(code==0,('original infer exit',code))
        require(group_pids(cg)=={os.getpid()} and cuda_empty(),'CUDA process or descendant survived export')
        for k,path in GPU_ASSETS.items():
            p=JOB/path; before=file_stamp(p.stat())
            meta=manifest_file(JOB,path)
            require(file_stamp(p.stat())==before,'artifact changed under GPU lock')
            verified[k]={**meta,'_stamp':list(before)}
        native=read(JOB/'native.json')
        require(native['images']==700 and native['candidate_sha256']==verified['raw']['sha256'],'native manifest mismatch')
        # Hash and process/drain checks are inside the shared lock. No next job is eligible here.
        require(list(our_lock())==[os.getpid()] and group_pids(cg)=={os.getpid()},'unverified lock ownership or descendants')
    rel=mono()
    hold=rel-started_lock
    require(0<hold<=CAPS['gpu_ns'] and left()>0,'measured GPU/wall limit')
    trace={'unit':MODEL_UNIT,'invocation':inv,'lock_start_ns':started_lock,'lock_release_ns':rel,
           'lock_hold_ns':hold,'native_seals':{k:v['sha256'] for k,v in verified.items()},
           'cuda_empty_before_release':True,'all_gpu_children_reaped':True,'boot_id':boot_id(),'observed_at_unix_ns':time.time_ns()}
    atomic(JOB/'pilot-gpu-release.json',trace)
    J.gpu_ready(MODEL_UNIT,inv,GPU_ASSETS,evidence(cg,'gpu',pre,hold),True,verified=verified)

def sysrun(name,mode,seconds,ram,wait=True):
    log=JOB/('pilot-'+mode+'.service.log')
    opts=['systemd-run','--user','--unit='+name,'--service-type=exec','--working-directory='+str(ROOT),
          '--setenv=CUDA_VISIBLE_DEVICES=','--setenv=MMD_PILOT_MANIFEST='+os.environ['MMD_PILOT_MANIFEST'],
          '-p','UMask=0077','-p','Nice=19','-p','IOSchedulingClass=idle','-p','KillMode=control-group','-p','TimeoutStopSec=8s',
          '-p','MemorySwapMax=0','-p','Restart=no','-p','CPUAccounting=yes','-p','MemoryAccounting=yes',
          '-p',f'RuntimeMaxSec={max(1,int(seconds))}s','-p',f'MemoryMax={ram}','-p','CPUQuota=100%',
          '-p','StandardOutput=append:'+str(log),'-p','StandardError=append:'+str(log)]
    if name==TAIL_UNIT:
        opts+=['-p','CPUAffinity=4',
               # A killed publisher must not leave nonterminal debt. The first name
               # is best-effort (leading '-'); the second is the idempotent verifier.
               '-p','ExecStopPost=-/usr/bin/python3 -Bu '+str(THIS)+' tail-stop',
               '-p','ExecStopPost=/usr/bin/python3 -Bu '+str(THIS)+' tail-stop']
    if wait:opts.append('--wait')
    return sp.run([*opts,'/usr/bin/python3','-Bu',str(THIS),mode],timeout=seconds+10 if wait else 10)

def handoff_seed():
    d=J.read(); p=read(JOB/'pilot-gpu-release.json'); g=d['claims']['gpu']
    require(p['invocation']==g['invocation'] and p['unit']==g['unit']==MODEL_UNIT and p['boot_id']==boot_id() and
            p['cuda_empty_before_release'] is True and p['all_gpu_children_reaped'] is True and
            p['lock_hold_ns']==d['resources']['gpu_ns'],'untrusted GPU producer seal')
    require(p['native_seals']=={k:d['assets'][k]['sha256'] for k in GPU_ASSETS},'wrong native share identities')
    return p

def cpu():
    cg,inv=my_group(TAIL_UNIT)
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and int((cg/'memory.max').read_text())==CPU_RAM and
            (cg/'memory.swap.max').read_text().strip()=='0','wrong CPU sidecar cgroup')
    p=handoff_seed()
    d=J.read()
    require(d['status']=='CPU_PENDING' and 'cpu' not in d['claims'],'CPU already claimed, no rerun')
    atomic(JOB/'pilot-handoff-accepted.json',{'unit':TAIL_UNIT,'invocation':inv,'pid':os.getpid(),'boot_id':boot_id(),
        'gpu_release_sha':sha(JOB/'pilot-gpu-release.json'),'assets':p['native_seals'],'ready_ns':mono()})
    # No scoring until the original FIFO transport contributes its pre + measured post CPU.
    cpath=JOB/'pilot-dispatch-settled.json'
    ack_cut=mono()+15*SEC
    while not cpath.exists() and mono()<ack_cut and left()>FINISH_WALL:time.sleep(.10)
    if not cpath.exists():
        raise RuntimeError('original dispatch exited before attesting handoff CPU; retain native, no rerun')
    c=read(cpath)
    require(c['boot_id']==boot_id() and c['ack_sha']==sha(JOB/'pilot-handoff-accepted.json') and c['invocation']==inv
            and type(c['dispatch_post_cpu_ns']) is int and c['dispatch_post_cpu_ns']>=0,'untrusted dispatch settlement')
    base=d['resources']['cpu_ns']+c['dispatch_post_cpu_ns']
    renewed=False
    while left()>FINISH_WALL and cpu_ns(cg)<CAPS['cpu_ns']-base-FINISH_CPU:
        guard_state=unit(GUARD_UNIT)
        if not renewed and not is_active(guard_state) and guard_state.get('Result')=='timeout' and GUARD.name=='control.py':
            # Renew the same expired guard, never override an intentional stop and never invent a new guardian.
            desc=call('systemctl','--user','show',GUARD_UNIT,'-p','ExecStart','--value')
            if str(GUARD)+' watch' in desc:
                renewed=True
                sp.run(['systemctl','--user','start',GUARD_UNIT],check=False,timeout=5)
        if is_active(guard_state):
            try:
                lease_requested=time.time()
                q=sp.run(['/usr/bin/python3','-Bu',str(GUARD),'reserve',TAIL_UNIT,'3','4','4096','0'],
                         stdout=sp.PIPE,stderr=sp.PIPE,text=True,timeout=5)
                if q.returncode==0:
                    a=json.loads(q.stdout)
                    registry=GUARD.parent/'state.json'
                    r=read(registry)['units'][TAIL_UNIT]
                    own=unit(TAIL_UNIT)
                    require(a['unit']==TAIL_UNIT and TAIL_UNIT in a['active_reservations'] and
                            lease_requested-1<=a['at']<=time.time()+1 and
                            lease_requested-1<=r['reserved_at']<=time.time()+1 and
                            r['cpus']==[4] and r['memory_ceiling']==4<<30 and CPU_RAM<=r['memory_ceiling'] and r['swap_ceiling']==0 and
                            own['InvocationID']==inv and own['MainPID']==str(os.getpid()),'wrong/stale lease or service identity')
                    atomic(JOB/'pilot-cpu-lease.json',{'lease':a,'lease_record':r,'invocation':inv,'ack_sha':c['ack_sha']})
                    break
            except sp.TimeoutExpired:raise RuntimeError('resource guard command timed out safely')
        time.sleep(2)
    else:
        force_terminal('cpu','resource wait reached original wall/CPU reserve; no score launched',True,inv,
                       evidence(cg,'cpu',c['dispatch_post_cpu_ns']),status='DEPENDENCY_UNMET')
        return
    J.verified_inputs(GPU_ASSETS)
    require(J.claim('cpu',TAIL_UNIT,inv),'score already claimed')
    ok=launch_script(PROD,'score',mono()+left()-FINISH_WALL,CAPS['cpu_ns']-base,cg)
    require(ok==0,('original score exit',ok))
    s=read(JOB/'scores.json')
    require(set(s['scores'])=={'W0','native','W0+OWL'},'formal score incomplete')
    require(s['joint_sha']==sha(JOB/'joint.json.gz') and s['matches_sha']==sha(JOB/'gt-matches.json.gz') and
            s['frozen_native_sha']==d['assets']['raw']['sha256'],'wrong native/score digests')
    J.terminal('cpu',TAIL_UNIT,inv,'COMPLETE',CPU_ASSETS,evidence(cg,'cpu',c['dispatch_post_cpu_ns']),True,'original score accepted')
    record_complete(J.read())

def tail_stop():
    cg,inv=my_group(TAIL_UNIT)
    # systemd KillMode=control-group runs ExecStopPost even for SIGKILL/OOM/timeout.
    # Do not finalize while an original scorer/child may still be busy.
    require(group_pids(cg)=={os.getpid()},'poststop cannot prove child process drainage')
    p=JOB/'pilot-cpu-stop-sample.json'
    if not p.exists():
        atomic(p,{'invocation':inv,'remaining_pids':[os.getpid()],
               'cpu_ns':cpu_ns(cg),'memory_events':(cg/'memory.events').read_text(),
               'service_result':os.environ.get('SERVICE_RESULT','unknown'),'exit_status':os.environ.get('EXIT_STATUS','unknown'),
               'observed_at_unix_ns':time.time_ns()})
    s=J.read()
    if s['status'] in TERMINAL:record_complete(s);return
    ack=JOB/'pilot-handoff-accepted.json'; settled=JOB/'pilot-dispatch-settled.json'
    cost=None
    try:
        a=read(ack) if ack.exists() else {}
        c=read(settled) if settled.exists() else {}
        if (a.get('invocation')==inv and c.get('invocation')==inv and c.get('boot_id')==boot_id()
                and c.get('ack_sha')==sha(ack) and type(c.get('dispatch_post_cpu_ns')) is int
                and c['dispatch_post_cpu_ns']>=0):
            cost=evidence(cg,'cpu',c['dispatch_post_cpu_ns'])
    except (OSError,ValueError):
        # Atomic write interruption/stale metadata must not strand CPU_PENDING.
        # With actual cgroup children gone, publish a failure with unknown cost instead.
        cost=None
    force_terminal('cpu','CPU tail aborted: '+os.environ.get('SERVICE_RESULT','unknown')+
                   '/'+os.environ.get('EXIT_STATUS','unknown'),True,inv,cost)

def accepted():
    ack=JOB/'pilot-handoff-accepted.json'
    if not ack.exists():return None
    a=read(ack);d=unit(TAIL_UNIT)
    if not (is_active(d) and d['InvocationID']==a['invocation'] and d['MainPID']==str(a['pid']) and a['boot_id']==boot_id()):
        return None
    require(a['gpu_release_sha']==sha(JOB/'pilot-gpu-release.json') and
            a['unit']==TAIL_UNIT and a['assets']==handoff_seed()['native_seals'],'unbound CPU handoff')
    return a

def settle_verified(a):
    p=JOB/'pilot-dispatch-settled.json'
    if not p.exists():return False
    c=read(p)
    return (c.get('boot_id')==boot_id() and c.get('invocation')==a['invocation'] and
            c.get('gpu_release_sha')==a['gpu_release_sha'] and
            c.get('ack_sha')==sha(JOB/'pilot-handoff-accepted.json') and
            type(c.get('dispatch_post_cpu_ns')) is int and c['dispatch_post_cpu_ns']>=0)

def resume_original_tail():
    deadline=mono()+max(0,min(19*SEC,left()-2*SEC))
    while mono()<deadline:
        d=J.read()
        if d['status'] in TERMINAL:record_complete(d);return True
        a=accepted()
        if a and settle_verified(a):return True
        if drained(TAIL_UNIT):reconcile();return True
        time.sleep(.22)
    if drained(TAIL_UNIT):reconcile();return True
    # If the old proven unit itself did not exit, cancel only this original CPU
    # handoff. Never send a signal for a unit without its exact durable identity.
    a=accepted()
    if a and not settle_verified(a):
        u=unit(TAIL_UNIT)
        require(u['InvocationID']==a['invocation'] and u['MainPID']==str(a['pid']),'stale original CPU ownership')
        call('systemctl','--user','stop',TAIL_UNIT,timeout=14)
        require(drained(TAIL_UNIT),'original CPU handoff did not stop cleanly')
        reconcile()
        return True
    return False

def reconcile():
    # Read stage evidence; no compute, no locks, no service restart.
    d=J.read()
    if d['status'] in TERMINAL:return record_complete(d)
    if d['status'] in ('CPU_PENDING','CPU_RUNNING'):
        require(drained(TAIL_UNIT),'CPU still active; not safe to classify as aborted')
        return force_terminal('cpu','detached CPU tail vanished; exact cost unknown; no automatic retry',True)
    if d['status'] in ('GPU_PENDING','GPU_RUNNING'):
        require(drained(MODEL_UNIT) and not list(our_lock()) and cuda_empty(),'cannot prove GPU drained')
        return force_terminal('gpu','GPU aborted without a recommittable sealed handoff; no retry',True)
    raise RuntimeError('queued plan never started')

def dispatch():
    require(sys.argv[2:]==[FROZEN,os.environ['MMD_PILOT_MANIFEST']],'pilot activation token')
    t0=mono(); current_fifo()
    prior=JOB/'pilot-dispatch-pre.json'
    if prior.exists():
        if not J.j.exists():
            require(drained(MODEL_UNIT) and not list(our_lock()) and cuda_empty(),'no independently provable recovery')
            J.prepare(wall_start()['start_ns'])
            reconcile();return
        if J.j.exists():
            d=J.read()
            if d['status'] in TERMINAL:
                record_complete(d);return
            if d['status']=='GPU_RUNNING' and is_active(unit(MODEL_UNIT)):
                while is_active(unit(MODEL_UNIT)) and left()>FINISH_WALL:time.sleep(1)
            d=J.read()
            if d['status'] in ('CPU_PENDING','CPU_RUNNING'):
                # The original dispatcher might have been killed just after systemd
                # ACK but before settlement: wait only for that very same unit.
                if resume_original_tail():
                    return
            d=J.read()
            if d['status'] in ('GPU_PENDING','GPU_RUNNING') or (d['status'] in ('CPU_PENDING','CPU_RUNNING') and drained(TAIL_UNIT)):
                reconcile();return
            if d['status'] in TERMINAL:
                record_complete(d);return
        # Unknown pre-handoff controller CPU is not silently reset; the already sealed
        # GPU result is not destroyed, and a live CPU tail remains independently monitored.
        raise RuntimeError('prior outer invocation interrupted before custody proof; no automatic relaunch')
    prep=verify_original()
    atomic(prior,{'boot_id':boot_id(),'start_ns':t0,'prep_cpu_ns':prep,'dispatch_cpu_ns':controller_cpu(),
                  'manifest':FROZEN,'unix_ns':time.time_ns()})
    J.prepare(t0)
    gpu_rc=sysrun(MODEL_UNIT,'gpu',(left()-FINISH_WALL)/SEC,GPU_RAM).returncode
    require(drained(MODEL_UNIT) and not list(our_lock()),'GPU service/locks not fully drained')
    if not J.j.exists():raise RuntimeError('GPU unit failed before controlled claim')
    if gpu_rc or J.read()['status']!='CPU_PENDING':
        reconcile();return
    handoff_seed()
    c=sysrun(TAIL_UNIT,'cpu',(left()-2*SEC)/SEC,CPU_RAM,wait=False)
    if c.returncode:
        reconcile();return
    deadline=mono()+8*SEC
    a=None
    while a is None and mono()<deadline:
        a=accepted()
        if a is None:
            if J.read()['status'] in TERMINAL:record_complete(J.read());return
            time.sleep(.12)
    if a is None:
        if drained(TAIL_UNIT):reconcile();return
        # Still alive, but not a durable handoff. Leave original lane paused, not an empty done.
        raise RuntimeError('persistent sidecar did not issue its bound acceptance')
    require(accepted()==a,'CPU acceptance vanished before settlement')
    cp={'boot_id':boot_id(),'invocation':a['invocation'],'ack_sha':sha(JOB/'pilot-handoff-accepted.json'),
        'dispatch_post_cpu_ns':max(0,controller_cpu()-wall_start()['dispatch_cpu_ns']),
        'slack_cpu_ns_reserved':FINISH_CPU,'gpu_release_sha':a['gpu_release_sha']}
    atomic(JOB/'pilot-dispatch-settled.json',cp)
    require(settle_verified(a),'settlement publication was not durable')
    print('GPU_EXPORT_DELIVERED_DURABLE_CPU_STILL_OWNS_SCIENCE',a['invocation'],flush=True)

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='dispatch':os.environ['MMD_PILOT_MANIFEST']=sys.argv[3]
    verify_pilot(os.environ.get('MMD_PILOT_MANIFEST'))
    {'dispatch':dispatch,'gpu':gpu,'cpu':cpu,'tail-stop':tail_stop,'reconcile':reconcile}[mode]()
