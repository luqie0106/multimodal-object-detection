"""Minimal one-shot adapter to the existing persistent MMD queue and GPU/CPU guards."""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import time

ROOT=Path('/home/luqie/projects/mmd')
RUN=Path(__file__).resolve().parent
ID=RUN.name
UNIT='mmd-'+ID+'.service'
STATE=ROOT/'runs/ops/training-queue/state.json'
GPU_LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
SIDE=ROOT/'runs/ops/cpu-sidecar-guard-20261217a'
PYGPU=ROOT/'.r45-envs/ltdetr/bin/python'
PYCPU=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
LIBS=ROOT/'runs/ops/deps-transformers-4.55.4-20261217/py'
AUTH='Sentinel_ca431d511d848191a7c73bb0ea41e649'
CARD='d07bfe0620087d51d05f6c9df38e0d7506240ab7'
CAP=dict(gpu_s=360.,cpu_s=780.,wall_s=1020.,ram=5<<30,reserved=2<<30,disk=int(.45*(1<<30)),swap=0)

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def read(path):return json.loads(path.read_text())
def save(path,obj):
    tmp=path.with_suffix(path.suffix+'.part')
    with tmp.open('x') as f:json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
    assert not path.exists()
    tmp.rename(path)
def pin(tag):
    p=RUN/'authorized.json'
    assert sha(p)==tag
    seal=read(p)
    assert seal['approval']==AUTH and seal['card']==CARD and seal['caps']==CAP and seal['id']==ID
    assert all(sha(RUN/n)==h for n,h in seal['files'].items()),'frozen deployment files'
    assert (RUN/'prep.log').read_text().startswith('PASS:'),'CPU asset verification before queue required'
    return seal
def running():
    return [t['spec']['id'] for t in read(STATE)['tasks'] if t['status']=='running']
def active():
    return sp.run(['/usr/bin/systemctl','--user','is-active','--quiet',UNIT]).returncode==0
def dispatch(tag):
    started=time.monotonic(); rc=None; error=None
    try:
        pin(tag);assert running()==[ID],running()
        if (RUN/'complete.json').exists():return 0
        if (RUN/'claimed').exists():
            while active() and time.monotonic()-started<CAP['wall_s']+15:time.sleep(2)
            if active():return 1 # never hand off an active shared lease.
            if (RUN/'complete.json').exists():return 0
            raise RuntimeError('earlier attempt lacks a complete receipt; no second forward')
        (RUN/'claimed').open('x').close()
        arguments=['/usr/bin/systemd-run','--user','--wait','--unit='+UNIT,'--service-type=exec',
          '-p','RuntimeMaxSec=1008s','-p','MemoryMax=5G','-p','MemorySwapMax=0','-p','CPUQuota=100%',
          '-p','TimeoutStopSec=5s','-p','KillMode=control-group','-p','UMask=0077','-p','Nice=19',
          '-p','IOSchedulingClass=idle','-p','Restart=no','-p','CPUWeight=25','-p','IOWeight=25',
          '-p','StandardOutput=append:'+str(RUN/'service.log'),'-p','StandardError=append:'+str(RUN/'service.log'),
          '--working-directory='+str(ROOT),'--setenv=CUDA_VISIBLE_DEVICES=',
          '/usr/bin/python3','-Bu',str(RUN/'dispatch.py'),'service',tag]
        p=sp.run(arguments,capture_output=True,text=True)
        rc=p.returncode
        save(RUN/'systemd-receipt.json',dict(code=rc,stdout=p.stdout,stderr=p.stderr))
    except Exception as e:error=repr(e)
    if active():return 1
    if not (RUN/'complete.json').exists():save(RUN/'complete.json',dict(outcome='ENGINEERING_STOP_NO_SERVICE_RECEIPT',
        approval=AUTH,error=error,transport_exit=rc,resources_unknown=True))
    return 0 # The durable experiment outcome is separate from queue transport.
def service(tag):
    start=time.monotonic();lock_s=0.;phases={};outcome='ENGINEERING_STOP';error=None;peak=None
    mark=next(l[3:].lstrip('/') for l in Path('/proc/self/cgroup').read_text().splitlines() if l.startswith('0::'))
    cg=Path('/sys/fs/cgroup')/mark
    def cpu():return int(dict(l.split() for l in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
    def disk():return sum(f.stat().st_size for f in RUN.rglob('*') if f.is_file() and not f.is_symlink())
    c0=cpu(); prep_charge=5.0
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OWL_APPROVAL=AUTH,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',NUMBA_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',
             HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',USE_TF='0')
    def check(end):
        assert cpu()-c0+prep_charge<CAP['cpu_s']-6,'cumulative CPU cap'
        assert time.monotonic()<min(end,start+CAP['wall_s'])-7,'elapsed cap'
        assert disk()<CAP['disk']-(4<<20),'new disk cap'
    def stage(name,argv,end,fd=None,extra=None):
        s=time.monotonic();c=cpu();p=None
        try:
            with (RUN/(name+'.log')).open('xb') as f:
                p=sp.Popen(list(map(str,argv)),cwd=ROOT,env={**env,**(extra or {})},stdout=f,stderr=sp.STDOUT,
                    pass_fds=(fd,) if fd is not None else (),start_new_session=True)
                while p.poll() is None:
                    check(end)
                    time.sleep(.45)
            assert p.returncode==0,(name,p.returncode)
        finally:
            if p is not None and p.poll() is None:
                os.killpg(p.pid,signal.SIGTERM)
                try:p.wait(1.5)
                except sp.TimeoutExpired: os.killpg(p.pid,signal.SIGKILL);p.wait(2)
            phases[name]=dict(cpu_s=cpu()-c,wall_s=time.monotonic()-s,exit_code=None if p is None else p.returncode)
    def stop(*_):raise InterruptedError('systemd termination')
    signal.signal(signal.SIGTERM,stop)
    try:
        assert os.environ['CUDA_VISIBLE_DEVICES']=='' and running()==[ID]
        assert int((cg/'memory.max').read_text())==CAP['ram'] and int((cg/'memory.swap.max').read_text())==0
        p=pin(tag)
        stage('before-lock-asset-verify',['/usr/bin/python3','-Bu',RUN/'asset_sha_preflight.py',
              '--root',ROOT,'--manifest',RUN/'assets.json','--manifest-sha256',p['files']['assets.json'],
              '--max-total-bytes','640000000'],start+CAP['wall_s'])
        with GPU_LOCK.open('a+') as fd:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            t=time.monotonic();g_end=t+CAP['gpu_s']
            try:
                assert '5050' in sp.check_output(['nvidia-smi','--id=0','--query-gpu=name','--format=csv,noheader'],text=True,timeout=5)
                assert not sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,timeout=5).strip()
                stage('infer',[PYGPU,'-Bu',RUN/'execute.py','export'],g_end,fd.fileno(),dict(CUDA_VISIBLE_DEVICES='0',
                    MMD_GPU_LOCK_FD=str(fd.fileno()),OWL_END=str(g_end),PYTHONPATH=str(LIBS)))
            finally:lock_s=time.monotonic()-t
        assert lock_s<=CAP['gpu_s'] and (RUN/'native.json').is_file()
        # During an idle resource wait never own the replay lease or GPU.
        end=start+CAP['wall_s']; held=None
        try:
            for i in range(8):
                check(end)
                h=(SIDE/'replay-heavy.lock').open('a+')
                try:fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:h.close();time.sleep(3);continue
                held=h; break
            assert held is not None,'shared CPU replay lease unavailable'
            stage('cpu-reserve',['/usr/bin/python3','-Bu',SIDE/'control.py','reserve',UNIT,'2','6','5120','0'],end)
            stage('score',['/usr/bin/taskset','-c','6',PYCPU,'-Bu',RUN/'execute.py','cpu'],end)
        finally:
            if held is not None:held.close()
        check(end)
        assert (RUN/'result.json').is_file()
        outcome='COMPLETE_REVIEW_REQUIRED'
    except BaseException as e:
        print(repr(e),flush=True);error=repr(e)
    finally:
        files={f:sha(RUN/f) for f in ('admission32.json','native.json','result.json') if (RUN/f).is_file()}
        save(RUN/'complete.json',dict(outcome=outcome,experiment_exit_code=int(error is not None),approval=AUTH,
            error=error,cpu_core_s=cpu()-c0+prep_charge,gpu_s=lock_s,wall_s=time.monotonic()-start,
            memory_peak=int((cg/'memory.peak').read_text()),swap_peak=int((cg/'memory.swap.peak').read_text()),
            disk_bytes=disk(),charges=phases,limits=CAP,assets=files,no_h600_training=True,no_test1000=True,production=False))
    return int(error is not None)
if __name__=='__main__':
    m,tag=sys.argv[1:]
    sys.exit({'dispatch':dispatch,'service':service}[m](tag))
