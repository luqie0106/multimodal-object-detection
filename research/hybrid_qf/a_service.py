"""Only Stage A, approved explicitly; no production entry registered."""
import fcntl, hashlib, json, os, runpy, signal, subprocess as sp, sys, time
from pathlib import Path

ROOT=Path.cwd()
HERE=Path(__file__).resolve().parent
JOB=HERE.parent
ID='hybrid-qf-a-20261218a'
UNIT='mmd-'+ID+'.service'
Q=ROOT/'runs/ops/training-queue'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
NET=ROOT/'.r45-envs/ltdetr/bin/python'
A='Sentinel_33a6222fe3b88191b429aa6ffdb818be'
P='df720dd2e92d4b7fdcbca608d82206ee62ec84afa856f5fae64c0544422d4a20'
LIMIT=dict(gpu_s=720,cpu_core_s=720,wall_s=1200,ram=6<<30,reserved=3<<30,swap=0,disk=1<<30)

def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):
    tmp=p.with_suffix('.tmp')
    with tmp.open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    tmp.rename(p)

def verify(tag=None):
    assert sha(JOB/'input-seal.json')==P
    meta=read(JOB/'input-seal.json')
    assert all(sha(HERE/f)==v for f,v in meta['source'].items())
    if tag is not None:
        p=JOB/'run-plan.json'
        assert sha(p)==tag
        d=read(p)
        assert d==dict(approval=A,inputs=P,limits=LIMIT,supervisor=sha(Path(__file__)))
    return meta

def plan():
    d=verify()
    assert HF==str(JOB)
    assert all(sha(ROOT/f)==v for f,v in d['features'].items())
    write(JOB/'run-plan.json',dict(approval=A,inputs=P,limits=LIMIT,supervisor=sha(Path(__file__))))
    argv=[sys.executable,'-Bu',str(Path(__file__)),'dispatch',sha(JOB/'run-plan.json')]
    spec=dict(id=ID,directory=str(JOB/'fifo'),cwd=str(ROOT),gpu=False,authorized=True,approval=A,
          resource_envelope=LIMIT,terminal_receipt=str(JOB/'complete.json'),env={'CUDA_VISIBLE_DEVICES':''},
          stages=[dict(name='hybrid_qf_a',argv=argv,resume_argv=argv)])
    q=runpy.run_path(str(ROOT/'runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py'))
    assert q['DEFAULT']==str(Q) and q['GPU_LOCK']==str(LOCK)
    q['validate'](spec);write(JOB/'spec.json',spec);print(sha(JOB/'spec.json'))

def ownership():
    assert [t['spec']['id'] for t in read(Q/'state.json')['tasks'] if t['status']=='running']==[ID]

def dispatch(tag):
    verify(tag);ownership();p=JOB/'complete.json'
    if p.exists():assert read(p)['plan']==tag;return
    if (JOB/'started').exists():raise RuntimeError('existing launch; no auto replay')
    (JOB/'started').touch(exist_ok=False)
    props=['Type=exec','RuntimeMaxSec=1197s','TimeoutStopSec=2s','MemoryMax=6G','MemorySwapMax=0',
           'CPUQuota=100%','Nice=19','IOSchedulingClass=idle','KillMode=control-group','Restart=no','UMask=0077',
           'StandardOutput=append:'+str(JOB/'service.log'),'StandardError=append:'+str(JOB/'service.log')]
    rc=sp.run(['systemd-run','--user','--wait','--unit='+UNIT,'--working-directory='+str(ROOT),
               *('--property='+s for s in props),sys.executable,'-Bu',str(Path(__file__)),'service',tag]).returncode
    if not p.exists():
        assert sp.run(['systemctl','--user','is-active','--quiet',UNIT]).returncode
        write(p,dict(plan=tag,outcome='ENGINEERING_STOP',exit_code=rc or 1,resources='unknown'))

def service(tag):
    verify(tag);ownership()
    cg=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::')[-1].lstrip('/')
    assert UNIT in str(cg) and int((cg/'memory.max').read_text())==LIMIT['ram'] and int((cg/'memory.swap.max').read_text())==0
    begin=time.monotonic();hold=0.;notes={};error=None;retval='ENGINEERING_STOP'
    def cpu():return int(dict(x.split() for x in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
    def disk():return sum(p.stat().st_size for p in JOB.rglob('*') if p.is_file())
    def run(name,args,fd=None,end=None):
        t=time.monotonic();c=cpu()
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'0' if fd is not None else '',
             'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','NUMBA_NUM_THREADS':'1',
             'PYTHONDONTWRITEBYTECODE':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
             'MMD_GPU_LOCK_FD':str(fd),'HYBRID_A_GPU_DEADLINE':str(end),'NUMBA_CACHE_DIR':str(JOB/'cache')}
        with (JOB/(name+'.log')).open('xb') as log:
            p=sp.Popen([str(NET),'-Bu',str(HERE/args[0]),*map(str,args[1:])],cwd=ROOT,env=env,
                      stdout=log,stderr=sp.STDOUT,pass_fds=() if fd is None else (fd,),start_new_session=True)
            try:
                while p.poll() is None:
                    if cpu()>LIMIT['cpu_core_s']-5 or time.monotonic()-begin>LIMIT['wall_s']-5 or disk()>LIMIT['disk']:
                        raise TimeoutError('Stage A service budget')
                    if end is not None and time.monotonic()>end-3:raise TimeoutError('Stage A GPU budget')
                    time.sleep(.5)
            finally:
                if p.poll() is None:
                    os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(timeout=.6)
                    except sp.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                notes[name]=dict(cpu_s=cpu()-c,wall_s=time.monotonic()-t,exit=p.returncode)
        assert p.returncode==0,name
    def stop(sig,_):raise InterruptedError(sig)
    signal.signal(signal.SIGTERM,stop)
    out=JOB/'result'
    try:
        with LOCK.open('r+') as l:
            fcntl.flock(l.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);t=time.monotonic()
            try:
                assert not sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,timeout=4).strip()
                run('fit-eval-infer',('stage_a.py','formal','--out',out),l.fileno(),t+LIMIT['gpu_s'])
            finally:
                hold=time.monotonic()-t
                fcntl.flock(l.fileno(),fcntl.LOCK_UN)
        run('score-three-source',('stage_a.py','score','--input',out/'frozen-predictions.json','--out',out/'score.json'))
        run('mature-shadow',('production_link.py','mature-score','--head',out/'relation.pth','--out',out/'mature.json'))
        retval='COMPLETE'
    except BaseException as e:error=repr(e)
    write(JOB/'complete.json',dict(plan=tag,outcome=retval,error=error,phases=notes,gpu_s=hold,cpu_s=cpu(),
          wall_s=time.monotonic()-begin,ram=int((cg/'memory.peak').read_text()),disk=disk(),exit_code=int(retval!='COMPLETE')))
    return int(retval!='COMPLETE')

HF=str(ROOT/'runs/research'/ID)
if __name__=='__main__':
    if sys.argv[1]=='plan':plan()
    elif sys.argv[1]=='dispatch':dispatch(sys.argv[2])
    elif sys.argv[1]=='service':sys.exit(service(sys.argv[2]))
