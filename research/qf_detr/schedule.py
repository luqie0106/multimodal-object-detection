"""Sealed P1 draft; build-plan doesn't add/modify/enable any queue."""
from pathlib import Path
import fcntl,os,runpy,signal,subprocess as sp,sys,time
from qf import J,ROOT,LOCK,PINS,CK,sha,read,write,stamp

ID='qf-detr-20261217a'
UNIT='mmd-'+ID+'.service'
Q=ROOT/'runs/ops/training-queue'
NET=ROOT/'.r45-envs/ltdetr/bin/python'
CPU=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
BUDGET=dict(gpu_s=600,cpu_s=720,wall_s=900,memory=7<<30,cuda_reserved=4<<30,disk=512<<20,swap=0)
APPROVAL='Sentinel_09bfe7001f108191a52887739e9ae598'
THIS=Path(__file__).resolve()


def spec():
    files={f:sha(THIS.parent/f) for f in ('qf.py','schedule.py','score.py')}
    done=read(J/'smoke.json')
    assert done['source_sha']==files['qf.py'] and done['checkpoint_stat']==stamp(CK) and done['checkpoint_sha']==PINS[CK]
    assert done['parity'] and min(done['counts'])>0
    q=read(J/'prep.json.gz');assert len(q['rows'])==600
    assert q['rows'].get(next(iter(q['rows'])))==next(iter(read(J/'prep-one.json.gz')['rows'].values()))
    frozen=dict(files=files,formal_prep_sha=sha(J/'prep.json.gz'),smoke_sha=sha(J/'smoke.json'),limits=BUDGET,request=APPROVAL)
    write(J/'sealed.json',frozen)
    argv=[sys.executable,'-Bu',str(THIS),'dispatch',sha(J/'sealed.json')]
    task=dict(id=ID,directory=str(J/'fifo'),cwd=str(ROOT),gpu=False,authorized=True,
              terminal_receipt=str(J/'complete.json'),resource_envelope=BUDGET,
              stages=[dict(name='qf_detr_h600',argv=argv,resume_argv=argv)],env={'CUDA_VISIBLE_DEVICES':''},
              shared_lock_held_by='Dedicated systemd service, releases after cached GPU output')
    validator=runpy.run_path(str(ROOT/'runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py'))
    assert validator['DEFAULT']==str(Q) and validator['GPU_LOCK']==str(LOCK)
    validator['validate'](task)
    write(J/'spec.json',task)
    print('Prepared; not enqueued',sha(J/'spec.json'),flush=True)

def valid(tag):
    assert sha(J/'sealed.json')==tag
    z=read(J/'sealed.json')
    assert z['request']==APPROVAL and z['limits']==BUDGET and sha(J/'smoke.json')==z['smoke_sha']
    assert all(sha(THIS.parent/f)==v for f,v in z['files'].items())
    assert [t['spec']['id'] for t in read(Q/'state.json')['tasks'] if t['status']=='running']==[ID]


def dispatch(tag):
    valid(tag)
    if (J/'complete.json').exists():
        assert read(J/'complete.json')['manifest']==tag;return
    if (J/'started').exists():
        state=sp.run(['systemctl','--user','is-active','--quiet',UNIT]).returncode
        if not state:raise RuntimeError('existing worker active')
        write(J/'complete.json',dict(outcome='ENGINEERING_STOP',manifest=tag,reason='abnormal service termination; no restart',exit_code=1))
        return
    (J/'started').touch(exist_ok=False)
    props=['RuntimeMaxSec=896s','CPUQuota=120%','MemoryMax=7G','MemorySwapMax=0',
           'UMask=0077','Nice=19','IOSchedulingClass=idle','KillMode=control-group',
           'Restart=no','TimeoutStopSec=2','StandardOutput=append:'+str(J/'service.log'),
           'StandardError=append:'+str(J/'service.log')]
    p=sp.run(['systemd-run','--user','--wait','--unit='+UNIT,'--working-directory='+str(ROOT),
              *['--property='+s for s in props],sys.executable,'-Bu',str(THIS),'service',tag])
    if not (J/'complete.json').exists():
        assert sp.run(['systemctl','--user','is-active','--quiet',UNIT]).returncode
        write(J/'complete.json',dict(outcome='ENGINEERING_STOP',manifest=tag,exit_code=p.returncode,resources='unknown'))

def service(tag):
    valid(tag)
    rel=next(line[3:].lstrip('/') for line in Path('/proc/self/cgroup').read_text().splitlines() if line.startswith('0::'))
    cg=Path('/sys/fs/cgroup')/rel
    assert UNIT in str(cg) and int((cg/'memory.max').read_text())==BUDGET['memory'] and int((cg/'memory.swap.max').read_text())==0
    start=time.monotonic();hold=0.;status='ENGINEERING_STOP';err=None
    def cpu():return int(dict(s.split() for s in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
    def disk():return sum(p.stat().st_size for p in J.rglob('*') if p.is_file())
    def launch(prog,args,fd=None,end=None):
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'0' if fd is not None else '', 'PYTHONDONTWRITEBYTECODE':'1',
             'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','NUMBA_NUM_THREADS':'1',
             'MMD_GPU_LOCK_FD':str(fd),'MMD_QF_DEADLINE':str(end),'PYTHONPATH':str(ROOT)}
        ch=sp.Popen([str(prog),'-Bu',str(THIS.parent/args[0]),*args[1:]],cwd=ROOT,env=env,start_new_session=True,pass_fds=(fd,) if fd is not None else ())
        try:
            while ch.poll() is None:
                if time.monotonic()-start>BUDGET['wall_s']-4 or cpu()>BUDGET['cpu_s']-5 or disk()>BUDGET['disk'] or (end is not None and time.monotonic()>end-3):
                    raise TimeoutError('QF-DETR remaining resource envelope')
                time.sleep(.5)
        finally:
            if ch.poll() is None:
                os.killpg(ch.pid,signal.SIGTERM)
                try:ch.wait(timeout=1)
                except sp.TimeoutExpired:os.killpg(ch.pid,signal.SIGKILL);ch.wait()
        if ch.returncode:raise RuntimeError(f'{args[0]} exit code {ch.returncode}')
    def trap(sig,_):raise InterruptedError(sig)
    signal.signal(signal.SIGTERM,trap)
    try:
        with LOCK.open('r+') as f:
            fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);t=time.monotonic()
            try:
                assert not sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,timeout=4).strip()
                launch(NET,('qf.py','formal'),f.fileno(),t+BUDGET['gpu_s'])
            finally:hold=time.monotonic()-t;fcntl.flock(f.fileno(),fcntl.LOCK_UN)
        launch(CPU,('score.py',))
        status='COMPLETE'
    except BaseException as e:err=repr(e)
    write(J/'complete.json',dict(outcome=status,exit_code=int(status!='COMPLETE'),manifest=tag,
          gpu_lock_s=hold,cpu_core_s=cpu(),wall_s=time.monotonic()-start,memory_peak=int((cg/'memory.peak').read_text()),
          disk_bytes=disk(),error=err,report_sha=sha(J/'report.json') if (J/'report.json').is_file() else None))
    return int(status!='COMPLETE')

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='plan':spec()
    elif mode=='dispatch':dispatch(sys.argv[2])
    elif mode=='service':sys.exit(service(sys.argv[2]))
