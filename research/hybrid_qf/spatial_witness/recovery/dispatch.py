"""Same original serial-queue protocol; bounded new service only."""
import fcntl,hashlib,json,os,resource,runpy,signal,subprocess,sys,time
from pathlib import Path

ROOT=Path('/home/luqie/projects/mmd')
J=Path(__file__).resolve().parent
UNIT='mmd-spatial-witness-b700-20261218b.service'
ID=UNIT.removeprefix('mmd-').removesuffix('.service')
Q=ROOT/'runs/ops/training-queue'
QP=ROOT/'runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py'
PY=ROOT/'.r45-envs/ltdetr/bin/python'
CPY=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
SOURCE=('dispatch.py','real_b700.py','spatial_witness.py','freeze.json')
APP='Sentinel_dd23dd0b87e881918aa8383639ebb32e'
LIMITS=(360,720,1200,6<<30,4<<30,180<<20,0)
# Debit both measured attempts conservatively, rounded upwards together.
PRIOR={'cpu_s':6.0,'wall_s':10.1,'gpu_s':0.0,'disk_bytes':45177}
PREP=('recovery.json','geometry.npz','manifest.json','prepare-cpu.log','prepare-cpu.exit')


def load(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(2<<20),b''):h.update(b)
        return h.hexdigest()
def write(p,v):
    p=Path(p); t=p.with_suffix('.tmp')
    with t.open('x') as f:
        json.dump(v,f,allow_nan=False,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(t,p)
def verify(tag,require_running=True):
    actual=load(J/'seal.json')
    assert actual['approval']==APP and sha(J/'seal.json')==tag and tuple(actual['limits'])==LIMITS
    assert all(sha(J/f)==h for f,h in actual['files'].items()) and set(actual['files'])==set(SOURCE)
    assert all(sha(J/f)==h for f,h in actual['prepared'].items()) and set(actual['prepared'])==set(PREP)
    rr=load(J/'recovery.json')
    assert rr['aggregate_debit']==PRIOR and rr['prepare']['exit_code']==0 and (J/'prepare-cpu.exit').read_text().strip()=='0'
    assert sha(J/'geometry.npz')==load(J/'manifest.json')['geometry_sha'] and rr['prepare']['geometry_sha']==sha(J/'geometry.npz')
    assert sha(J/'real_b700.py')==rr['prepare']['source_sha'] and load(J/'manifest.json')['count']==280000

    c=load(J/'freeze.json')
    assert c['authorizer']==APP and tuple(c[k] for k in ('gpu_s','cpu_s','wall_s','memory_bytes','reserved_bytes','extra_disk_bytes','swap_bytes'))==LIMITS
    if require_running:
        assert [t['spec']['id'] for t in load(Q/'state.json')['tasks'] if t['status']=='running']==[ID]
        assert next(t['spec'] for t in load(Q/'state.json')['tasks'] if t['spec']['id']==ID)==load(J/'spec.json')
def enroll():
    assert not (J/'started').exists() and not (J/'complete.json').exists()
    assert PY.is_file() and CPY.is_file()
    ctl=runpy.run_path(str(QP))
    write(J/'seal.json',dict(approval=APP,limits=LIMITS,files={f:sha(J/f) for f in SOURCE},prepared={f:sha(J/f) for f in PREP}))
    tag=sha(J/'seal.json');verify(tag,False)
    argv=['/usr/bin/python3','-Bu',str(J/'dispatch.py'),'dispatch',tag]
    s=dict(id=ID,authorized=True,gpu=False,cwd=str(ROOT),directory=str(J/'fifo'),
           env={'CUDA_VISIBLE_DEVICES':''},terminal_receipt=str(J/'complete.json'),
           stages=[dict(name='spatial_witness_b700',argv=argv,resume_argv=argv)],
           shared_lock_held_by='bounded independent systemd, GPU extract only',
           resource_envelope=dict(gpu_s=360,cpu_s=714,wall_s=1189.9,ram=6<<30,cuda_reserved=4<<30,extra_disk=(180<<20)-PRIOR['disk_bytes'],swap=0),
           recovery_of=load(J/'recovery.json')['original']['id'],aggregate_prior_debit=PRIOR)
    ctl['validate'](s);write(J/'spec.json',s)
    with (Q/'control.lock').open('a+') as l:
        fcntl.flock(l,fcntl.LOCK_EX)
        q=load(Q/'state.json'); before=[x['spec']['id'] for x in q['tasks']]
        assert ID not in before and all(t['spec']['directory']!=s['directory'] for t in q['tasks'])
        # Intentionally an ordinary tail (below existing priorities); a later
        # separately authorized priority insertion never needs to preempt it.
        q['tasks'].append(dict(spec=s,status='queued',stage=0,added=time.time()))
        ctl['write'](Q/'state.json',q)
        check=load(Q/'state.json')
        assert check==q and [x['spec']['id'] for x in check['tasks'][:-1]]==before
    r=dict(id=ID,position=len(q['tasks']),previous_id=before[-1] if before else None,status='queued',
           active=[t['spec']['id'] for t in q['tasks'] if t['status']=='running'],paused=q['paused'],
           seal=tag,spec_sha=sha(J/'spec.json'),priority='tail only; unchanged all existing tasks',approval=APP)
    write(J/'queued.json',r);print(json.dumps(r),flush=True)

def dispatch(tag):
    verify(tag); assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 'MMD_GPU_LOCK_FD' not in os.environ
    terminal=J/'complete.json'
    if terminal.exists():
        assert load(terminal)['seal']==tag
        return 0
    if (J/'started').exists():
        if subprocess.run(['systemctl','--user','is-active','--quiet',UNIT]).returncode==0:
            raise RuntimeError('original service still active; cannot retry')
        write(terminal,dict(seal=tag,outcome='ENGINEERING_STOP',exit_code=1,
                            reason='previous service interrupted, no reset of budget',
                            authoritative_stage_logs=True))
        return 0
    write(J/'started',dict(approval=APP,unix=time.time(),seal=tag))
    props=['RuntimeMaxSec=1185s','TimeoutStopSec=2s','KillMode=control-group',
           'CPUAccounting=yes','MemoryAccounting=yes','CPUQuota=60%','CPUWeight=10',
           'MemoryMax=6G','MemorySwapMax=0','Nice=19','IOSchedulingClass=idle','IOWeight=10',
           'Restart=no','UMask=0077','StandardOutput=append:'+str(J/'service.log'),
           'StandardError=append:'+str(J/'service.log')]
    cmd=['systemd-run','--user','--wait','--unit='+UNIT,'--working-directory='+str(ROOT),
         *['--property='+p for p in props],'/usr/bin/python3','-Bu',str(J/'dispatch.py'),'service',tag]
    sp=subprocess.run(cmd)
    if not terminal.exists():
        if subprocess.run(['systemctl','--user','is-active','--quiet',UNIT]).returncode==0:
            raise RuntimeError('service still active')
        write(terminal,dict(seal=tag,outcome='ENGINEERING_STOP',exit_code=sp.returncode or 1,
                            reason='service lacks final receipt; preserve stage logs/cache',authoritative_stage_logs=True))
    print(terminal.read_text(),flush=True)
    return 0

def service(tag):
    verify(tag)
    cg=Path('/sys/fs/cgroup')/next(x[3:].lstrip('/') for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
    assert UNIT in str(cg) and int((cg/'memory.max').read_text())==LIMITS[3] and int((cg/'memory.swap.max').read_text())==0
    assert not (J/'complete.json').exists()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             NUMEXPR_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1')
    t0=time.monotonic();gpu=0.;stages={};error=None;rc=0
    resource.setrlimit(resource.RLIMIT_FSIZE,(150<<20,150<<20))
    def cpu():return int(dict(a.split() for a in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
    def disk():return sum(p.stat().st_size for p in J.rglob('*') if p.is_file() and not p.is_symlink())
    def softcaps():
        assert PRIOR['wall_s']+time.monotonic()-t0<LIMITS[2]-4,'wall hard cap reserved cleanup'
        assert PRIOR['cpu_s']+cpu()<LIMITS[1]-2,'CPU hard cap reserved cleanup'
        assert PRIOR['disk_bytes']+disk()<=LIMITS[5],'disk cap'
    def run(mode,runenv,fd=None):
        t=time.monotonic();c=cpu();p=None
        try:
            softcaps()
            with (J/(mode+'.log')).open('xb') as f:
                p=subprocess.Popen([PY if fd is not None else CPY,'-Bu',J/'real_b700.py',mode,J],cwd=ROOT,env=runenv,stdout=f,stderr=subprocess.STDOUT,
                                   start_new_session=True,pass_fds=() if fd is None else (fd,))
                try:
                    while p.poll() is None:
                        time.sleep(.25);softcaps()
                        if fd is not None and time.monotonic()-float(runenv['SW_GPU_T0'])>=357:
                            raise TimeoutError('GPU hard deadline cleanup margin')
                finally:
                    if p.poll() is None:
                        os.killpg(p.pid,signal.SIGTERM)
                        try:p.wait(timeout=1)
                        except subprocess.TimeoutExpired:
                            os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=1)
            if p.returncode:
                raise RuntimeError((mode,p.returncode,(J/(mode+'.log')).read_text()[-900:]))
        finally:
            stages[mode]=dict(exit_code=None if p is None else p.returncode,wall_s=time.monotonic()-t,cpu_s=cpu()-c)
            write(J/'stages.json',stages)
    try:
        softcaps()
        stages['prepare']=dict(load(J/'recovery.json')['prepare'],reused=True)
        write(J/'stages.json',stages)
        with LOCK.open('a+') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            begin=time.monotonic()
            try:run('extract',dict(env,CUDA_VISIBLE_DEVICES='0',SW_GPU_T0=str(begin),SW_GPU_LOCK_FD=str(f.fileno())),f.fileno())
            finally:gpu=time.monotonic()-begin
        assert gpu<=LIMITS[0]
        run('score',env)
        assert (J/'report.json').is_file()
    except BaseException as exc:
        rc=1;error=repr(exc)
    ag=dict(wall_s=PRIOR['wall_s']+time.monotonic()-t0,cpu_s=PRIOR['cpu_s']+cpu(),gpu_s=gpu,disk_bytes=PRIOR['disk_bytes']+disk())
    write(J/'complete.json',dict(seal=tag,approval=APP,aggregate_with_prior=ag,outcome='COMPLETE' if not rc else 'ENGINEERING_STOP',
          exit_code=rc,reason=error,wall_s=time.monotonic()-t0,cpu_s=cpu(),gpu_lock_s=gpu,
          memory_peak=int((cg/'memory.peak').read_text()),swap_peak=int((cg/'memory.swap.peak').read_text()),
          disk_bytes=disk(),stages=stages,report_sha=sha(J/'report.json') if (J/'report.json').is_file() else None,
          no_h600=True,no_test=True,no_production=True))
    return rc
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='enroll':enroll()
    elif mode=='dispatch':sys.exit(dispatch(sys.argv[2]))
    elif mode=='service':sys.exit(service(sys.argv[2]))
    else:raise ValueError(mode)
