"""Native-Q singleton FIFO child. Hold GPU only during frozen export."""
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path.cwd().resolve()
SRC=Path(__file__).resolve().parent
JOB=SRC.parent
OLD=ROOT/'runs/research/rf2-a-to-f-20261216a/src'
ENGINE=ROOT/'.r45-envs/ltdetr/bin/python'
IRX=ROOT/'runs/production/irx-realpair-hs-20261216a'
QUEUE=ROOT/'runs/ops/training-queue/rf2-irx-serial-20261216a'
P0=ROOT/'runs/research/rf-phase-p0-recovery-20261216a'
GRADER=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
PROTOCOL='24f54176b443f80ad46859d017946436760762eb'
BUDGET=dict(wall_s=1500, gpu_lock_s=420, cpu_core_s=1080, memory_bytes=6<<30,
            vram_reserved_bytes=int(5.5*(1<<30)), disk_bytes=1<<30)
M=time.monotonic


def digest(p):
    with p.open('rb') as f:
        d=hashlib.sha256()
        for b in iter(lambda:f.read(1<<20),b''):d.update(b)
    return d.hexdigest()


def j(p):
    return json.loads(p.read_text())


def write(p,data):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False,indent=2,ensure_ascii=False)+'\n')
    tmp.replace(p)


def event(kind,**data):
    with (JOB/'run.jsonl').open('a') as f:
        f.write(json.dumps(dict(event=kind,time=datetime.datetime.now().astimezone().isoformat(),
                                wall_s=round(M()-start,3),**data))+'\n')


def good(p):
    n=p.read_text().strip()
    assert n.isdigit(),str(p)
    return int(n)


def core_usage():
    return int(dict(line.split() for line in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6


def used_disk():
    return sum(max(p.stat().st_size, p.stat().st_blocks*512)
               for p in JOB.rglob('*') if p.is_file() and not p.is_symlink())


def budgets():
    assert M()-start<BUDGET['wall_s']-1,'wallclock protection'
    assert core_usage()-cpu0<BUDGET['cpu_core_s']-1,'CPU budget'
    assert used_disk()<BUDGET['disk_bytes'],'disk budget'


def kill_group(proc):
    if proc.poll() is None:
        os.killpg(proc.pid,signal.SIGTERM)
        try:
            proc.wait(timeout=.25)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL)
            proc.wait(timeout=1)


def launch(name, argv, *, gpu=False, deadline=None):
    budgets()
    env=os.environ.copy()
    count='2' if gpu else '1'
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
        env[key]=count
    env.update(PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1', NUMBA_CACHE_DIR=str(JOB/'cache'))
    if gpu:
        env['CUDA_VISIBLE_DEVICES']='0'
        env['NATIVEQ_GPU_DEADLINE']=str(deadline)
    else:
        env['CUDA_VISIBLE_DEVICES']=''
        cp=min(os.sched_getaffinity(0))
        argv=['/usr/bin/taskset','-c',str(cp),*argv]
    s=M()
    event('stage_start',stage=name,timeout_s=None if deadline is None else deadline-M(),argv=list(map(str,argv)))
    with (JOB/f'{name}.log').open('wb') as f:
        p=subprocess.Popen(list(map(str,argv)),cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,
                           start_new_session=True)
        try:
            while p.poll() is None:
                budgets()
                if deadline is not None and M()>=deadline-1:
                    raise TimeoutError('GPU lock hard cap')
                time.sleep(.20)
        finally:
            kill_group(p)
            event('stage_end',stage=name,returncode=p.returncode,seconds=round(M()-s,3),cpu_core_s=core_usage()-cpu0)
    if p.returncode:
        raise RuntimeError(f'{name} exited {p.returncode}. Inspect bounded log.')


def verify():
    assert len(os.sched_getaffinity(0))<=4 and good(cg/'memory.max')<=BUDGET['memory_bytes']
    assert good(cg/'memory.swap.max')==0, 'service swap disabled'
    pi=j(P0/'complete.json')
    assert pi['outcome']=='COMPLETE' and pi['status']=='success' and pi['original_gpu_not_repeated'] is True
    # An actual complete.json is mandatory; a legacy FIFO row marked done is insufficient.
    irx=j(IRX/'complete.json')
    assert irx['status']=='complete' and irx['exit_code']==0 and irx['gpu_lock_released'] is True
    dg=digest(IRX/'complete.json')
    gates=[j(QUEUE/name) for name in ('irx.recovered.gate.json','irx.continuation.gate.json') if (QUEUE/name).is_file()]
    assert any(x.get('status')=='IRX_VERIFIED' and x.get('receipt_sha256')==dg for x in gates)
    manifest=SRC/'SHA256SUMS'
    for ln in manifest.read_text().splitlines():
        d,n=ln.split()
        assert n in ('export.py','score.py','run.py','SOURCE','PROTOCOL.md')
        assert digest(SRC/n)==d,n
    assert len(manifest.read_text().splitlines())==5
    assert (SRC/'SOURCE').read_text().strip()
    assert digest(OLD/'SHA256SUMS')=='5ef8270b736b522c7a3339c9322df2ad86ab8bb8124deb547dc3faa6113c2e8a'
    for row in (OLD/'SHA256SUMS').read_text().splitlines():
        d,n=row.split()
        if n.removeprefix('./') in ('s_pair.py','w3_coverage_ablation.py','clusters.py','assets.py','original_a.json','single.py'):
            assert digest(OLD/n)==d
    event('admitted_service',memory_max_bytes=good(cg/'memory.max'),swap_max=good(cg/'memory.swap.max'),
          effective_cpus=sorted(os.sched_getaffinity(0)), manifest_sha256=digest(manifest),protocol=PROTOCOL,
          source=(SRC/'SOURCE').read_text().strip(), budget=BUDGET)


if __name__=='__main__':
    if len(sys.argv)==2 and sys.argv[1]=='--description':
        print(json.dumps(dict(protocol=PROTOCOL,budget=BUDGET),indent=2))
        sys.exit()
    assert len(sys.argv)==1
    os.umask(0o077)
    guard=os.open(JOB/'attempt.marker',os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    os.close(guard)
    start=M()
    line=next(x for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
    cg=Path('/sys/fs/cgroup')/line[3:].lstrip('/')
    cpu0=core_usage()
    gpu_secs=0.
    status='error'
    decision=None
    outcome='ENGINEERING_STOP'
    error=None
    def handle(sig,frame):
        raise InterruptedError(f'got signal {sig}')
    signal.signal(signal.SIGTERM,handle)
    try:
        verify()
        launch('preflight',[GRADER,SRC/'score.py','admit'])
        lock_fd=os.open(LOCK,os.O_RDWR)
        try:
            fcntl.flock(lock_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            gpu_start=M()
            event('gpu_lock')
            try:
                launch('export',[ENGINE,SRC/'export.py'],gpu=True,deadline=gpu_start+BUDGET['gpu_lock_s'])
            finally:
                fcntl.flock(lock_fd,fcntl.LOCK_UN)
                gpu_secs=M()-gpu_start
                event('gpu_released',seconds=gpu_secs)
        finally:
            os.close(lock_fd)
        assert gpu_secs<=BUDGET['gpu_lock_s']
        assert j(JOB/'native.json')['reserved_bytes']<=BUDGET['vram_reserved_bytes']
        launch('scoring',[GRADER,SRC/'score.py','score'])
        budgets()
        decision=j(JOB/'report.json')['decision']
        assert decision in ('MATURE_REVIEW_ONLY','STOP')
        outcome='COMPLETE'
        status='success'
    except BaseException as ex:
        error=repr(ex)
        event('failure',error=error)
    finally:
        result=dict(status=status,outcome=outcome,academic_decision=decision,error=error,protocol=PROTOCOL,
                    budget=BUDGET,gpu_lock_seconds=gpu_secs,cpu_core_seconds=core_usage()-cpu0,wall_seconds=M()-start,
                    memory_peak_bytes=good(cg/'memory.peak'),new_bytes=used_disk(),
                    outcome_artifacts={n:digest(JOB/n) for n in ('report.json','native.json','admission.json','inputs.json')
                                       if (JOB/n).exists()})
        write(JOB/'complete.json',result)
        event('terminal',**result)
    sys.exit(int(outcome!='COMPLETE'))
