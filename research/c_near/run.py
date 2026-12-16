"""Resource-bounded C-NEAR chain; only invoked by the dispatched FIFO row."""
import fcntl
import os
import signal
import subprocess as sp
import time
from pathlib import Path
from common import ROOT, SRC, JOB, FIRST, FIRST_RECEIPT, BUDGET, checked, identity, read, write, sha

M=time.monotonic
ENGINE=ROOT/'.r45-envs/ltdetr/bin/python'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
assert SRC==JOB/'source'
with (JOB/'attempt.marker').open('x') as f:
    f.write(str(time.time())+'\n')
start=M()
cg=Path('/sys/fs/cgroup')/next(k[3:] for k in Path('/proc/self/cgroup').read_text().splitlines() if k.startswith('0::')).lstrip('/')
usage=lambda: int(dict(i.split() for i in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
readint=lambda name: int((cg/name).read_text().strip())
def disk():
    total=0
    for p in JOB.rglob('*'):
        try:
            if p.is_symlink() or not p.is_file(): continue
            st=p.stat()
        except FileNotFoundError:
            continue  # atomic replacement by a child in this job
        total+=max(st.st_size,st.st_blocks*512)
    return total
initial=usage()
cores=sorted(os.sched_getaffinity(0))
stages=[]; gpu=0.; outcome='ENGINEERING_STOP'; err=None
def stop_signal(signum,frame): raise InterruptedError(signum)
signal.signal(signal.SIGTERM,stop_signal)

first = read(FIRST/'complete.json')
first_wall=first['wall_seconds']; first_cpu=first['cpu_core_seconds']; first_gpu=first['gpu_lock_seconds']
first_disk=first['disk_bytes']

def enforce(deadline):
    assert M() < min(start+BUDGET['wall_s']-first_wall,deadline)-1,'wall/GPU hard cap'
    assert usage()-initial+first_cpu < BUDGET['cpu_core_s']-2,'CPU hard cap'
    assert disk()+first_disk < BUDGET['disk'],'disk hard cap'

def stage(name, gpu_deadline=None):
    deadline=gpu_deadline or float('inf')
    enforce(deadline)
    gpu_on=gpu_deadline is not None
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0' if gpu_on else '',PYTHONUNBUFFERED='1',
             PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
             NUMBA_CACHE_DIR=str(JOB/'cache'))
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
        env[k]='2' if gpu_on else '1'
    if gpu_on:env['CNEAR_GPU_DEADLINE']=str(deadline)
    cmd=[str(ENGINE),str(SRC/(name+'.py'))]
    if not gpu_on:cmd=['taskset','-c',str(cores[0]),*cmd]
    t=M(); u=usage()
    with (JOB/(name+'.log')).open('x') as f:
        p=sp.Popen(cmd,cwd=ROOT,env=env,stdin=sp.DEVNULL,stdout=f,stderr=sp.STDOUT,start_new_session=True)
        try:
            while p.poll() is None:
                enforce(deadline);time.sleep(.20)
        finally:
            if p.poll() is None:
                try:os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                p.wait(timeout=.5)
            stages.append(dict(stage=name,exit_code=p.returncode,wall_s=M()-t,cpu_s=usage()-u))
    assert p.returncode==0,f'{name} exited {p.returncode}'

try:
    ready=read(SRC/'READY.json')
    assert ready['approval']=='Sentinel_27fe3a365d448191950c251ff1cc9b39'
    assert len(ready['commit'])==40
    assert set(ready['hashes'])=={'PROTOCOL.md','IMPORT_RESUME.md','common.py','export.py','run.py','score.py','fifo.py'}
    assert all(sha(SRC/n)==d for n,d in ready['hashes'].items())
    assert len(cores)==2 and readint('memory.max')<=BUDGET['ram'] and readint('memory.swap.max')==0
    assert (cg/'cpu.max').read_text().split()[0]!='max'
    checked(FIRST/'complete.json', FIRST_RECEIPT)
    assert first['status']=='ENGINEERING_STOP' and first['source']=='eca9dda9bcb9a0c3308dd31a36d0d05db19a3c70'
    assert [(s['stage'],s['exit_code']) for s in first['stages']]==[('assemble',0),('export',1)]
    assert not any((FIRST/a/'export.json').exists() for a in ('C350','MID'))
    checked(FIRST/'identities.json',first['artifacts']['identities.json'])
    ids=read(FIRST/'identities.json')
    stat=checked(FIRST/'midpoint-encoder.pt', ids['midpoint_sha'])
    stages.append(dict(stage='reuse-sealed-assembly', exit_code=0, identities_sha=first['artifacts']['identities.json'],
                       midpoint_sha=ids['midpoint_sha'], first_receipt_sha=FIRST_RECEIPT))
    with LOCK.open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        t=M()
        try: stage('export',t+BUDGET['gpu_s']-first_gpu)
        finally:
            gpu=M()-t
            fcntl.flock(f,fcntl.LOCK_UN)
    assert gpu+first_gpu<=BUDGET['gpu_s'] and identity(FIRST/'midpoint-encoder.pt')==stat
    stage('score')
    enforce(float('inf'))
    assert read(JOB/'report.json')['decision'] in ('STOP','REVIEW_ONLY')
    for a in ('C350','MID'):
        assert read(JOB/a/'export.json')['reserved_bytes']<=BUDGET['reserved']
    outcome='COMPLETE'
except BaseException as e:
    err=repr(e)
finally:
    names=('identities.json','report.json','ap_arrays.npz','C350/admission.json','MID/admission.json','C350/export.json','MID/export.json')
    proof=dict(status=outcome, error=err, approved=BUDGET, cpu_core_seconds=usage()-initial, gpu_lock_seconds=gpu,
               wall_seconds=M()-start, memory_peak_bytes=readint('memory.peak'),
               swap_max=readint('memory.swap.max'), disk_bytes=disk(), stages=stages, source=read(SRC/'READY.json').get('commit'),
               artifacts={n:sha(JOB/n) for n in names if (JOB/n).is_file()}, first_receipt_sha=FIRST_RECEIPT,
               cumulative=dict(cpu_core_seconds=first_cpu+usage()-initial, gpu_lock_seconds=first_gpu+gpu,
                               wall_seconds=first_wall+M()-start, memory_peak_bytes=max(first['memory_peak_bytes'],readint('memory.peak')),
                               disk_bytes=first_disk+disk()))
    write(JOB/'complete.json',proof)
raise SystemExit(int(outcome!='COMPLETE'))
