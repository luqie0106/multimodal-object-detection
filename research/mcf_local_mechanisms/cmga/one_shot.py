"""CMGA-R persistent FIFO stage. No automatic re-execution or unrelated task changes."""
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import time

SRC=Path(__file__).resolve().parent
JOB=SRC.parent
ROOT=Path.cwd().resolve()
Q=ROOT/'runs/ops/training-queue'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
PY=ROOT/'.r45-envs/ltdetr/bin/python'
ID='cmga-r-20261217a'
UNIT='mmd-cmga-r-20261217a.service'
PROTOCOL='9423ebcf20ff2d55f6b2872e93fca25d6a9c9001'
OWNER='Sentinel_799d4dc77e188191b1b3ee2a6c4f6146'
MEM=9<<30
DISK=2<<30
GPU=2520
CPU=3900
WALL=4500

def t():return time.monotonic()
def j(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def write(p,v):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');tmp.replace(p)

def states():
    d=j(Q/'state.json')
    return d,{rec['spec']['id']:rec['status'] for rec in d['tasks']}

def ready():
    md=j(SRC/'source.json')
    assert md['authority']==OWNER and md['protocol']==PROTOCOL
    sha0=md['implementation']
    assert len(sha0)==40 and set(sha0)<=set('abcdef0123456789')
    for p,d in md['files'].items():
        assert sha(SRC/p)==d,p
    return sha0

def systemd_state():
    vals=sp.check_output(['systemctl','--user','show',UNIT,'-p','ActiveState','-p','SubState','-p','Result','-p','ExecMainCode','-p','ExecMainStatus',
       '-p','MemoryMax','-p','MemorySwapMax','-p','MemoryPeak','-p','CPUUsageNSec','-p','ActiveEnterTimestamp'],text=True,timeout=5)
    return dict(line.split('=',1) for line in vals.splitlines() if '=' in line)

def dispatch():
    assert JOB==ROOT/'runs/research'/ID
    impl=ready()
    _,d=states()
    assert {a for a,s in d.items() if s=='running'}=={ID},'unexpected active FIFO owner'
    p=JOB/'gate.json'
    if p.exists():
        if systemd_state().get('ActiveState') in ('active','activating','deactivating'): raise RuntimeError('existing service still active')
        print(p.read_text());return
    invocation=JOB/'invoked'
    try:
        with invocation.open('x') as f: f.write(impl+'\n')
    except FileExistsError:
        st=systemd_state()
        if st.get('ActiveState') in ('active','activating','deactivating'):
            raise RuntimeError('previous service still active; no auto-restart')
        write(p,dict(status='ENGINEERING_STOP',reason='interrupted dispatch; no automatic restart',service=st))
        return
    cmd=['systemd-run','--user','--wait','--unit='+UNIT,'--working-directory='+str(ROOT),
          '--property=Type=exec','--property=RuntimeMaxSec=4498','--property=MemoryMax=9G',
          '--property=MemorySwapMax=0','--property=Nice=19','--property=IOSchedulingClass=idle',
          '--property=CPUQuota=200%','--property=CPUAffinity=2-3','--property=UMask=0077',
          '--property=KillMode=control-group','--property=TimeoutStopSec=2','--property=Restart=no',
          '--property=StandardOutput=append:'+str(JOB/'service.log'),
          '--property=StandardError=append:'+str(JOB/'service.log'),
          '--setenv=HF_HUB_OFFLINE=1','--setenv=TRANSFORMERS_OFFLINE=1','--setenv=PYTHONDONTWRITEBYTECODE=1',
          '/usr/bin/python3',str(SRC/'one_shot.py'),'run']
    try:
        rc=sp.run(cmd,timeout=WALL+12).returncode
        st=systemd_state()
        assert st.get('ActiveState') not in ('active','activating','deactivating'),st
        terminal=JOB/'complete.json'
        val=j(terminal) if terminal.exists() else {}
        ok=rc==0 and val.get('status')=='COMPLETE'
        write(p,dict(status='TERMINAL_VERIFIED' if ok else 'ENGINEERING_STOP',rc=rc,service=st,
            result=val.get('verdict'),terminal_sha=sha(terminal) if terminal.exists() else None))
    except Exception as e:
        st=systemd_state()
        write(p,dict(status='ENGINEERING_STOP',reason=repr(e),service=st))
        if st.get('ActiveState') in ('active','activating','deactivating'):raise
    print(p.read_text(),flush=True)

def run():
    started=t()
    impl=ready()
    with (JOB/'attempt').open('x') as f:f.write(impl+'\n')
    rel=Path('/proc/self/cgroup').read_text().strip().split('::')[1]
    cg=Path('/sys/fs/cgroup')/rel.lstrip('/')
    def num(q):return int((cg/q).read_text().strip())
    def cpu():return int(dict(line.split() for line in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
    def disk():return sum(max(p.stat().st_size,p.stat().st_blocks*512) for p in JOB.rglob('*') if p.is_file() and not p.is_symlink())
    g0=None; gsec=0.; spans=[]; stage=None
    def budget():
        assert cpu()<CPU-2,'CPU cap guard'
        assert t()-started<WALL-3,'service wall cap guard'
        assert disk()<DISK-2**20,'disk cap guard'
        assert g0 is None or t()-g0<GPU-2,'GPU lock cap guard'
    def launch(key,gpu):
        env=os.environ.copy()
        env.update({n:'1' for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS')})
        env.update(PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',NUMBA_CACHE_DIR=str(JOB/'cache'),
                   CUDA_VISIBLE_DEVICES=('0' if gpu else ''),CG=str(cg),CMGA_SOURCE=impl)
        if gpu:env['CMGA_GPU_BEGIN']=str(g0)
        argv=[str(PY if gpu else ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'),'-Bu',str(SRC/('train.py' if gpu else 'score.py'))]+([key] if gpu else [])
        if not gpu:argv=['taskset','-c',str(min(os.sched_getaffinity(0))),*argv]
        span=dict(stage=key,start=t()-started,cores_begin=cpu(),command=argv)
        spans.append(span);write(JOB/'progress.json',span)
        with (JOB/(key+'.log')).open('xb') as f:
            proc=sp.Popen(argv,env=env,cwd=ROOT,stdout=f,stderr=sp.STDOUT,start_new_session=True)
            try:
                while proc.poll() is None:
                    budget()
                    time.sleep(.2)
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid,signal.SIGTERM)
                    try:proc.wait(timeout=.25)
                    except sp.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait(timeout=1)
                span.update(rc=proc.returncode,end=t()-started,cores_end=cpu())
                write(JOB/'step-receipts.json',spans)
        assert proc.returncode==0,f'{key} exit {proc.returncode}'
    status='ENGINEERING_STOP'; fault=None
    try:
        assert num('memory.max')==MEM and num('memory.swap.max')==0
        assert os.environ['CMGA_SOURCE']==impl if 'CMGA_SOURCE' in os.environ else True
        with LOCK.open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            g0=t()
            try:
                assert not sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,timeout=5).strip()
                for arm in ('I','R','C'):
                    stage=arm
                    launch(arm,True)
            finally:
                gsec=t()-g0
                g0=None
        stage='score';launch(stage,False)
        assert j(JOB/'result.json')['verdict'] in ('STOP','REQUEST_INDEPENDENT_CONFIRMATION')
        budget()
        status='COMPLETE'
    except BaseException as e:
        fault=repr(e)
        print(status,stage,fault,flush=True)
    finally:
        finish=dict(status=status,failed_stage=stage if fault else None,error=fault,source=impl,protocol=PROTOCOL,
                    time=datetime.datetime.now().astimezone().isoformat(),wall_s=t()-started,gpu_lock_s=gsec,
                    cpu_core_s=cpu(),memory_peak=num('memory.peak'),swap_peak=num('memory.swap.peak'),disk_bytes=disk(),
                    stages=spans,verdict=j(JOB/'result.json')['verdict'] if status=='COMPLETE' else None)
        write(JOB/'complete.json',finish)
        print(finish,flush=True)
    return 0 if status=='COMPLETE' else 1

if __name__=='__main__':sys.exit({'run':run,'dispatch':dispatch}[sys.argv[1]]())
