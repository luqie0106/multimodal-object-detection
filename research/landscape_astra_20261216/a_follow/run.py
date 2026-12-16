"""One authorized A T→conditional P train/eval chain under the original FIFO."""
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

# 0.173 core-s / 0.210 wall-s already spent in both A0 attempts.
BUDGET=dict(wall_s=1259.790,gpu_train_s=490,gpu_export_s=210,cpu_core_s=1439.827,
            memory_bytes=7<<30,vram_reserved_bytes=4<<30,disk_bytes=int(2.5*(1<<30)))
CAP_STAGE={'train':245,'export':105,'score':180,'admit':120}
M=time.monotonic
ROOT=Path.cwd().resolve()
SRC=Path(__file__).resolve().parent
JOB=SRC.parent
ENGINE=ROOT/'.r45-envs/ltdetr/bin/python'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
PROTOCOL='7b58c097bf9b272c55c19e7f9dd54546113d27a5'
A0='f82f08e69e1df4c714e2e0acc89badd8df7fef3c'
APPROVAL='Sentinel_724ff930efc48191b133bf345123eb12'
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
    assert gpu==(deadline is not None)
    env['CUDA_VISIBLE_DEVICES']='0' if gpu else ''
    if gpu: env['NG_STAGE_DEADLINE']=str(deadline)
    if not gpu: argv=['taskset','-c',str(min(os.sched_getaffinity(0))),*argv]
    s=M()
    stage_deadline=deadline if gpu else s+CAP_STAGE[name.split('-')[-1]]
    event('stage_start',stage=name,timeout_s=None if deadline is None else deadline-M(),argv=list(map(str,argv)))
    with (JOB/f'{name}.log').open('wb') as f:
        p=subprocess.Popen(list(map(str,argv)),cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,
                           start_new_session=True)
        try:
            while p.poll() is None:
                budgets()
                if M()>=stage_deadline-1:
                    raise TimeoutError(name+' stage hard cap')
                time.sleep(.20)
        finally:
            kill_group(p)
            event('stage_end',stage=name,returncode=p.returncode,seconds=round(M()-s,3),cpu_core_s=core_usage()-cpu0)
    if p.returncode:
        raise RuntimeError(f'{name} exited {p.returncode}. Inspect bounded log.')


def verify():
    assert len(os.sched_getaffinity(0))==2 and good(cg/'memory.max')<=BUDGET['memory_bytes']
    assert good(cg/'memory.swap.max')==0, 'service swap disabled'
    ready=j(SRC/'ready.json')
    required={'train.py','export.py','score.py','run.py','enqueue.py','dose.py','a0_contract.py','EXECUTION.md'}
    assert ready['approval']==APPROVAL and set(ready['files_sha256'])==required
    assert all(digest(SRC/n)==d for n,d in ready['files_sha256'].items())
    event('admitted_service',memory_max_bytes=good(cg/'memory.max'),swap_max=good(cg/'memory.swap.max'),
          effective_cpus=sorted(os.sched_getaffinity(0)),protocol=PROTOCOL,A0=A0,
          source=ready['git_commit'],budget=BUDGET)


def run_gpu(kind,arm):
    lock_fd=os.open(LOCK,os.O_RDWR)
    try:
        fcntl.flock(lock_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        hold=M()
        stage=kind+'-'+arm
        cap=BUDGET[f'gpu_{kind}_s']
        stage_cap=min(CAP_STAGE[kind],cap-gpu[kind])
        event('gpu_lock',stage=stage,spent=gpu[kind],cap=cap)
        try:
            launch(stage,[ENGINE,SRC/(kind+'.py'),arm],gpu=True,deadline=hold+stage_cap)
        finally:
            fcntl.flock(lock_fd,fcntl.LOCK_UN)
            gpu[kind]+=M()-hold
            event('gpu_released',stage=stage,kind_used_seconds=gpu[kind])
        assert gpu[kind]<=cap
    finally:
        os.close(lock_fd)


if __name__=='__main__':
    assert len(sys.argv)==1
    os.umask(0o077)
    guard=os.open(JOB/'attempt.marker',os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    os.close(guard)
    start=M()
    line=next(x for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
    cg=Path('/sys/fs/cgroup')/line[3:].lstrip('/')
    cpu0=core_usage()
    gpu={'train':0.,'export':0.}
    completed=[]
    status='error'
    decision=None
    outcome='ENGINEERING_STOP'
    error=None
    def handle(sig,frame):
        raise InterruptedError(f'got signal {sig}')
    signal.signal(signal.SIGTERM,handle)
    try:
        verify()
        launch('admit',[ENGINE,SRC/'score.py','admit'])
        completed.append('admit')
        for arm in ('T','P'):
            if arm=='P' and not j(JOB/'T'/'score.json')['pass_all']:
                break
            run_gpu('train',arm)
            assert j(JOB/arm/'train.json')['updates']==700
            completed.append(arm+'-train')
            run_gpu('export',arm)
            assert j(JOB/arm/'native.json')['images']==700
            completed.append(arm+'-export')
            launch(arm+'-score',[ENGINE,SRC/'score.py',arm])
            completed.append(arm+'-score')
        budgets()
        if 'P-score' in completed:
            decision='MIGRATION_PROPOSAL_ELIGIBLE_ONLY' if j(JOB/'P'/'score.json')['pass_all'] else 'STOP_P'
        else:
            assert 'T-score' in completed and not j(JOB/'T'/'score.json')['pass_all']
            decision='STOP_T'
        outcome='COMPLETE'
        status='success'
    except BaseException as ex:
        error=repr(ex)
        event('failure',error=error)
    finally:
        assets=['inputs.json']+[a+'/'+n for a in ('T','P') for n in ('train.json','native.json','score.json','dose.json','admission.json','export-admission.json','ap-arrays.npz')]
        result=dict(status=status,outcome=outcome,academic_decision=decision,error=error,protocol=PROTOCOL,
                    source=j(SRC/'ready.json')['git_commit'], budget=BUDGET,stages=completed,A0_charge=dict(cpu=.173,wall=.210),
                    gpu_lock_seconds=sum(gpu.values()),gpu_train_seconds=gpu['train'],gpu_export_seconds=gpu['export'],
                    cpu_core_seconds=core_usage()-cpu0,wall_seconds=M()-start,
                    memory_peak_bytes=good(cg/'memory.peak'),new_bytes=used_disk(),process_exit_code=int(outcome!='COMPLETE'),
                    outcome_artifacts={n:digest(JOB/n) for n in assets if (JOB/n).exists()})
        write(JOB/'complete.json',result)
        event('terminal',**result)
    sys.exit(int(outcome!='COMPLETE'))
