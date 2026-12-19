"""Exact deployed worker, isolated scratch root. Real process/cgroup/timeout/IO checks."""
import fcntl,hashlib,importlib.util,json,os,signal,subprocess,sys,time
from pathlib import Path

R=Path.home()/'projects/mmd'
N=R/'runs/ops/training-queue/deploy-fault-isolation-20261219'
LIVE=N.parent/'state.json'
HERE=Path(__file__).resolve().parent
SCRATCH=HERE/'scratch'
JOB=HERE/'job'
OUT=HERE/'proof'
PREFIX='mmd-native-fifo-acceptance-20261219a'
AUTH='Sentinel_13eff4a5551c8191adfb26ca25ec96ef'
LEASE=R/'runs/ops/mmd-next-stage-20261209.gpu.lock'
pinned={'queue.py':'51cf28acbe48942329974f8a24f0ea7d54fefb5f5efbf426831c1922a3609419',
'release.py':'d37a6d94042fe36ed4f20e60e9e5cf29888ab1c2c7817206ff0d8a56fc293799',
'outcome.py':'9ba373dfb65d2ac6d957011bfb3be81c4e6355a516b0e10dc3843c4fab9a0b15',
'terminal_status.py':'e1ff91c1493b637dbbb88612e1519bef8ca0e58c994ed633f1a66dfe16662728'}
PY='/usr/bin/python3'
TORCH=R/'.r45-envs/ltdetr/bin/python'
ENV={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
ENV.pop('MMD_GPU_LOCK_FD',None);ENV.pop('MMD_QUEUE_RUN_TOKEN',None)
Q=[PY,'-Bu',str(N/'queue.py'),'--root',str(SCRATCH)]

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p):return json.loads(p.read_text())
def run(*a,ok=True,timeout=12,env=ENV):
    p=subprocess.run(a,text=True,capture_output=True,timeout=timeout,env=env)
    if ok and p.returncode:raise RuntimeError((a,p.returncode,p.stdout,p.stderr))
    return p
def write(p,data):
    with p.open('x') as f:
        json.dump(data,f,sort_keys=True,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
def snapshot(name):
    q=rd(SCRATCH/'state.json')
    write(OUT/(name+'.json'),q)
    return q
def row(q,k):
    return next(z for z in q['tasks'] if z['spec']['id']==k)
def wait(p,deadline=14.):
    now=time.monotonic()
    while time.monotonic()<now+deadline:
        q=rd(SCRATCH/'state.json')
        if p(q):return q
        time.sleep(.18)
    raise TimeoutError('native scratch state not reached')
def props(unit):
    z=run('systemctl','--user','show',unit,'-pActiveState','-pMainPID','-pControlPID','-pControlGroup','-pInvocationID','-pResult','-pLoadState',ok=False)
    a=dict(l.split('=',1) for l in z.stdout.splitlines() if '=' in l)
    assert z.returncode==0 or a.get('LoadState')=='not-found' and a.get('MainPID')=='0',(z.returncode,z.stderr,a)
    return a
def canonical_idle():
    q=rd(LIVE)
    assert q.get('paused') and q.get('pause_policy')==dict(manual=True,system=None) and not q.get('release_fence') and not any(z['status']=='running' for z in q['tasks'])
    with LEASE.open('r+b') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            g=run('nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits').stdout.strip()
            assert not g
        finally:fcntl.flock(f,fcntl.LOCK_UN)
    return hashlib.sha256(LIVE.read_bytes()).hexdigest()
def add(k,extra=None,argv=None):
    o=JOB/k;o.mkdir()
    spec=dict(id=k,directory=str(o),cwd=str(HERE),gpu=False,authorized=True,authorization=AUTH,
        terminal_receipt=str(o/'terminal.json'),stages=[dict(name='actual',argv=argv or [PY,'-Bu',str(HERE/'cases-v4.py'),k,str(o)])],
        env=dict(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'),**(extra or {}))
    d=HERE/(k+'.spec.json');write(d,spec);run(*Q,'add',str(d))

def checkpoint():
    p=HERE/'checkpoint';p.mkdir()
    a=[str(TORCH),'-Bu',str(HERE/'cases-v4.py')]
    s0=run(*a,'ckpt1',str(p),timeout=20)
    f=p/'latest.pth';old=(sha(f),f.stat().st_ino,f.stat().st_size)
    z=run(*a,'ckpt2',str(p),ok=False,timeout=20)
    assert z.returncode==-signal.SIGXFSZ,(z.returncode,z.stdout,z.stderr)
    new=(sha(f),f.stat().st_ino,f.stat().st_size)
    partial=list(p.glob('.epoch-2.*.candidate'))
    assert old==new and len(partial)==1 and partial[0].stat().st_size==4096
    v=run(*a,'ckpt-read',str(p),timeout=18)
    r=json.loads(v.stdout)
    assert (r['checkpoint_sha256'],r['updates'])==(old[0],700)
    write(OUT/'real-interrupted-checkpoint.json',dict(source=sha(HERE/'cases-v4.py'),actual_signal=z.returncode,
      old_sha=old[0],same_inode=old[1],old_bytes=old[2],partial_bytes=partial[0].stat().st_size,
      independent_reader=r,synthetic_state_not_real_detector=True))

def kernel_lock():
    # Same native acquire() implementation, bound to a separate scratch
    # regular file; canonical RTX lease is only observed idle elsewhere.
    c="""from pathlib import Path
import json,sys,os
sys.path.insert(0,sys.argv[1])
import queue as n
assert Path(n.__file__)==Path(sys.argv[1])/'queue.py'
n.GPU_LOCK=sys.argv[2]
f=n.acquire()
print(json.dumps(dict(acquired=f is not None,pid=os.getpid())))
if f:f.close()
"""
    p=HERE/'isolated-device.lock';p.touch(exist_ok=False)
    with p.open('r+b') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        a=json.loads(run(PY,'-B','-c',c,str(N),str(p)).stdout)
    b=json.loads(run(PY,'-B','-c',c,str(N),str(p)).stdout)
    assert not a['acquired'] and b['acquired'] and a['pid']!=b['pid']
    write(OUT/'kernel-lock.json',dict(live_canonical_lock_checked_separately=True,software_scratch_only=True,contended=a,released=b))

def main(claim):
    assert HERE==R/'runs/ops/fifo-isolation-live-proof-20261219a'
    assert cuda_hidden_under_protected_service()
    assert not SCRATCH.exists() and not OUT.exists()
    for p,h in pinned.items():assert sha(N/p)==h,(p,h)
    SCRATCH.mkdir();JOB.mkdir();OUT.mkdir()
    law0=canonical_idle();over=time.monotonic()
    kernel_lock()
    run(*Q,'pause')
    old=HERE/'known-asset.txt';old.write_text('identifiable asset independent of formal terminal')
    add('missing-launch',argv=[str(HERE/'nonexistent-command')])
    add('nonzero')
    add('blocked-artifact',dict(requires_artifacts=[dict(task_id='nonzero',path=str(old),sha256=sha(old))]))
    add('after-only',dict(after=['nonzero']))
    add('timeout')
    add('optional-report')
    add('after-report',dict(after=['optional-report']))
    tail=PREFIX+'-protected-tail.service'
    (HERE/'tail-case').mkdir()
    cpu_guard=R/'runs/ops/cpu-sidecar-guard-20261217a/control.py'
    assert sha(cpu_guard)=='c95954c3611b23fb9f26b8d647768995d4439d166f13e00a2e12af9470adaf23'
    v=run(PY,'-Bu',str(cpu_guard),'reserve',tail,'1','6','128','0').stdout
    write(OUT/'actual-live-tail-reserve.json',json.loads(v))
    entry=HERE/'tail_service.py'
    declared=dict(units=[tail],entry=str(entry),sha256=sha(entry),gpu_lock=str(LEASE))
    write(OUT/'immutable-tail-scope.json',dict(native_spec_declaration=declared,real_guard_cpu=6,
        max_bytes=128<<20,swap=0,primary_scratch_cpu=7))
    for n in ('registered-main-ok','registered-main-baseline-ok','registered-main-nonzero','registered-main-timeout','tail-exit'):
        add(n,dict(protected_cpu_tail=declared))
    add('after-tail-exit',dict(after=['tail-exit']))
    add('leak')
    add('after-drain',dict(after=['leak']))
    assert all(not x['spec']['gpu'] for x in rd(SCRATCH/'state.json')['tasks'])
    with (OUT/'worker.log').open('x') as w:
        # Native worker runs in the bounded test unit; no extra worker on
        # the production state or global lease. Only nested test leak and
        # timeout units (both CPU-affine and runtime-limited) are created.
        child=subprocess.Popen([*Q,'worker'],env=ENV,stdout=w,stderr=subprocess.STDOUT)
        try:
            time.sleep(1.2)
            z=snapshot('stage-real-manual-no-launch')
            assert z['pause_policy']==dict(manual=True,system=None) and all(x['status']=='queued' for x in z['tasks'])
            fcntl.flock(claim,fcntl.LOCK_UN) # only the declared tail will hold it during the primary test
            run(*Q,'resume')
            z=wait(lambda q:row(q,'leak')['task_outcome']=='RESOURCE_RELEASE_UNVERIFIED' if row(q,'leak')['status']=='interrupted' else False,33)
            assert row(z,'missing-launch')['exit_code']==70 and row(z,'missing-launch')['release_proof']['safe']
            assert row(z,'nonzero')['status']=='failed' and row(z,'nonzero')['exit_code']==37 and row(z,'nonzero')['release_proof']['safe']
            assert row(z,'blocked-artifact')['status']=='blocked' and not (JOB/'blocked-artifact'/'terminal.json').exists()
            assert row(z,'after-only')['status']=='done' and row(z,'after-report')['status']=='done'
            assert row(z,'optional-report')['status']=='failed' and row(z,'timeout')['status']=='failed'
            x=rd(JOB/'timeout'/'systemd-timeout.json');assert x['properties']['Result']=='timeout'
            names=('registered-main-ok','registered-main-baseline-ok','registered-main-nonzero','registered-main-timeout')
            first,baseline,second,third=[row(z,name) for name in names]
            assert first['status']==baseline['status']=='done' and second['status']==third['status']=='failed' and second['exit_code']==37
            a,b,c,d=[rd(JOB/name/'terminal.json')['tail'] for name in names]
            assert a==b==c==d and a['service']==tail and all(r['release_proof']['safe'] for r in (first,baseline,second,third))
            proof=first['release_proof']['proved_cuda_hidden_cpu_tails'][tail]
            assert proof==[a['invocation'],'/'+str(Path(a['cgroup']).relative_to('/sys/fs/cgroup')),str(a['pid']),'0'],(proof,a)
            rr=rd(JOB/'registered-main-timeout'/'systemd-timeout.json')['properties']
            assert rr['Result']=='timeout' and rr['MainPID']==rr['ControlPID']=='0'
            e=rd(JOB/'tail-exit'/'terminal.json')
            assert e['real_independent_tail_failure']['real_exit_code']==23 and e['replay_released'] and row(z,'after-tail-exit')['status']=='done'
            write(OUT/'real-declared-tail-matrix.json',dict(scope=declared,active_tail=a,native_proof=proof,
                  primary=[{k:r[k] for k in ('status','exit_code','release_proof','formal_terminal')} for r in (first,baseline,second,third)],
                  actual_timeout_main_unit=rr,actual_independent_tail_failure=e,successor=row(z,'after-tail-exit')['formal_terminal']))
            k=row(z,'leak');leak=PREFIX+'-leak.service'
            assert k['formal_terminal']['kind']=='fresh' and row(z,'after-drain')['status']=='queued'
            assert leak in k['release_proof'].get('new_or_changed_populated_services',{}) and z['release_fence']['id']=='leak'
            live=props(leak);assert live['ActiveState']=='active' and int(live['MainPID'])>0
            snapshot('stage-real-fault-populated-fence')
            refused=run(*Q,'resume',ok=False);assert refused.returncode and 'resources remain unresolved' in refused.stderr
            write(OUT/'real-resume-refused-while-live.json',dict(returncode=refused.returncode,stderr=refused.stderr,live_properties=live))
            run(*Q,'pause')
            run('systemctl','--user','stop',leak)
            z=wait(lambda q:not q.get('release_fence') and bool(q.get('last_recovered_release',{}).get('safe')))
            assert z['pause_policy']['manual'] and z['pause_policy']['system'].startswith('RESOURCE_RELEASE_UNVERIFIED')
            assert props(leak)['MainPID']=='0' and row(z,'after-drain')['status']=='queued'
            snapshot('stage-real-drained-still-admin-paused')
            run(*Q,'resume') # only this scratch root, explicit verified drain
            z=wait(lambda q:row(q,'after-drain')['status']=='done')
            run(*Q,'pause');z=snapshot('stage-real-final')
            assert row(z,'after-drain')['release_proof']['safe'] and not z.get('release_fence') and z['pause_policy']==dict(manual=True,system=None)
            # No implicit retry of failed jobs.
            assert all(len(list((JOB/k).glob('*.attempt-*.json')))==1 for k in ('missing-launch','nonzero','timeout','optional-report','leak'))
        finally:
            if props(PREFIX+'-protected-tail.service')['MainPID']!='0':
                run('systemctl','--user','stop',PREFIX+'-protected-tail.service')
            if props(PREFIX+'-leak.service')['MainPID']!='0':
                run('systemctl','--user','stop',PREFIX+'-leak.service')
            child.terminate();child.wait(timeout=5)
    fcntl.flock(claim,fcntl.LOCK_EX|fcntl.LOCK_NB) # tail exited; isolated checkpoint uses own lease
    checkpoint()
    from guard_case import check as real_guard_cases
    write(OUT/'real-guard-reservation-branches.json',real_guard_cases(HERE))
    law1=canonical_idle()
    write(OUT/'COMPLETE.json',dict(outcome='REAL_NATIVE_QUEUE_SYSTEMD_LIFECYCLE_EXERCISE',gpu=False,no_live_queue_write=True,
        source=pinned,canonical_state_sha_before=law0,canonical_state_sha_after=law1,lab_active_wall_s=time.monotonic()-over,
        kernel_lock=sha(OUT/'kernel-lock.json'),state=sha(OUT/'stage-real-final.json'),
        checkpoint_interruption=sha(OUT/'real-interrupted-checkpoint.json'),
        guard_reservation_priors=sha(OUT/'real-guard-reservation-branches.json'),
        declared_tail_matrix=sha(OUT/'real-declared-tail-matrix.json')))
def cuda_hidden_under_protected_service():
    g=Path('/sys/fs/cgroup')/next(z[3:].lstrip('/') for z in Path('/proc/self/cgroup').read_text().splitlines() if z.startswith('0::'))
    return (g.name==PREFIX+'.service' and (g/'memory.swap.max').read_text().strip()=='0'
       and int((g/'memory.max').read_text())==1<<30 and os.sched_getaffinity(0)=={7} and
       os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 'MMD_GPU_LOCK_FD' not in os.environ)
if __name__=='__main__':
    proof_lock=R/'runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock'
    with proof_lock.open('r+b') as claim:
        t=time.monotonic()
        while True:
            try:fcntl.flock(claim,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:
                if time.monotonic()-t>4:raise
                time.sleep(.05)
        main(claim)
