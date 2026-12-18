"""Single-use CAS-R payload for the existing FIFO; never called by a CPU smoke."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

OWNER='Sentinel_3a1a8dbe55508191952ff3fd1884036c'
SCOPE='AUTHORIZED:CAS-R:B700-only'
CPU=2400
WALL=3000
RAM=6979321856
DISK=1<<30
UNIT='mmd-cas-r-wbf-roi-20261218a'
ROOT=Path('/home/luqie/projects/mmd')
SRC=Path(__file__).resolve().parent
JOB=SRC.parent
RECEIPT=JOB/'complete.json'
OUT=JOB/'result'
PAYLOAD='approved_run.sh'
ENTRY=__file__
CUMULATIVE_PRIOR=None

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def publish(data):
    if RECEIPT.exists():return
    p=JOB/'complete.tmp'
    with p.open('x') as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(p,RECEIPT)

def read_dict(p):
    return {x.split()[0]:int(x.split()[1]) for x in p.read_text().splitlines() if len(x.split())==2}

def worker():
    # Baseline torch process uses one thread; CPU budget is whole service cgroup,
    # including stages, failed attempts, interpreter startup, prechecks and tails.
    cg=Path('/sys/fs/cgroup') / Path(next(x for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::')).split('::',1)[1].strip()).relative_to('/')
    assert cg.name==UNIT+'.service'
    assert int((cg/'memory.max').read_text())==RAM
    assert (cg/'memory.swap.max').read_text().strip()=='0'
    assert (cg/'cpu.max').read_text().split()[:2]==['100000','100000']
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    env=dict(os.environ,CAS_R_SCOPE=SCOPE,CAS_R_APPROVAL=OWNER,CAS_R_BUDGET_SHA=sha(SRC/'PROTOCOL.md'))
    assert OUT.is_dir() and not any(OUT.iterdir())
    started=time.monotonic()
    p=subprocess.Popen(['bash',str(SRC/PAYLOAD),str(ROOT),str(OUT)],env=env,start_new_session=True)
    why=None
    try:
        while p.poll() is None:
            c=read_dict(cg/'cpu.stat')['usage_usec']/1e6
            b=sum(x.stat().st_size for x in list(OUT.iterdir()) if x.is_file())
            if c>=CPU-5 or b>DISK*0.98 or time.monotonic()-started>=WALL-5:
                why='budget_protection'
                os.killpg(p.pid,signal.SIGTERM)
                try:p.wait(1)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                break
            time.sleep(.25)
    finally:
        if p.poll() is None:
            os.killpg(p.pid,signal.SIGKILL);p.wait()
    c=read_dict(cg/'cpu.stat')['usage_usec']/1e6
    wall=time.monotonic()-started
    peak=int((cg/'memory.peak').read_text())
    ev=read_dict(cg/'memory.events')
    result=OUT/'result.json'
    good=not why and p.returncode==0 and result.is_file() and c<=CPU and peak<=RAM and wall<=WALL
    report=json.loads(result.read_text()) if good else {}
    ats={x.name:dict(bytes=x.stat().st_size,sha256=sha(x)) for x in OUT.iterdir() if x.is_file()}
    rec=dict(outcome='COMPLETE' if good else 'ENGINEERING_STOP',scientific_verdict=('PASS' if report.get('passed') else 'STOP') if good else None,
        exit_code=0 if good else 1,reason=why or (None if good else 'payload_exit_or_missing_result'),
        payload_exit=p.returncode,cpu_s=c,wall_s=wall,memory_peak=peak,memory_events=ev,assets=ats,owner_approval=OWNER)
    if 'gpu-lock-seconds.txt' in ats:
        rec['gpu_lock_s']=float((OUT/'gpu-lock-seconds.txt').read_text())
    if CUMULATIVE_PRIOR:
        rec['fresh_train_steps']=0
        rec['cumulative_prior']=CUMULATIVE_PRIOR
        rec['cumulative']=dict(gpu_lock_s=rec.get('gpu_lock_s',0.)+CUMULATIVE_PRIOR['gpu_s'],
            cpu_s=c+CUMULATIVE_PRIOR['cpu_s'],wall_s=wall+CUMULATIVE_PRIOR['wall_s'])
    publish(rec)
    return rec['exit_code']

def dispatch():
    if RECEIPT.exists():
        old=json.loads(RECEIPT.read_text()); print('Existing terminal receipt; no re-execution:',old['outcome']); return 0
    _,_,approval,seal=sys.argv
    assert approval==OWNER and seal==sha(SRC/'SHA256SUMS')
    subprocess.run(['sha256sum','--check','--strict','SHA256SUMS'],cwd=SRC,check=True)
    active=sorted(os.sched_getaffinity(0))
    assert len(active)>=1
    options=['WorkingDirectory='+str(ROOT),'MemoryMax='+str(RAM),'MemorySwapMax=0','CPUQuota=100%','RuntimeMaxSec='+str(WALL),'TimeoutStopSec=2','KillMode=control-group','Nice=19','IOSchedulingClass=idle','TasksMax=64']
    cmd=['systemd-run','--user','--wait','--pipe','--unit='+UNIT]
    cmd += ['--property='+p for p in options]
    cmd += ['--setenv='+p for p in ('CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','MKL_NUM_THREADS=1','PYTHONUNBUFFERED=1')]
    cmd += ['/usr/bin/python3','-Bu',ENTRY,'worker']
    code=subprocess.call(cmd,cwd=ROOT)
    if not RECEIPT.is_file():
        publish(dict(outcome='ENGINEERING_STOP',exit_code=1,reason='resource_setup_or_kill',systemd_exit_code=code,owner_approval=OWNER))
    terminal=json.loads(RECEIPT.read_text())
    print('CAS-R terminal:',terminal['outcome'],terminal.get('scientific_verdict'))
    # Completion of the transport, not success of the experience. terminal_status.py
    # reads the authoritative true exit_code/outcome; neighboring work can continue.
    return 0

if __name__=='__main__':
    assert Path.cwd()==ROOT
    sys.exit(worker() if sys.argv[1:]==['worker'] else dispatch())
