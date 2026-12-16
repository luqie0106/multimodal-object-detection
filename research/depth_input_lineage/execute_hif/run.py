"""One authorized paired G train/eval chain under the original FIFO."""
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

BUDGET=dict(wall_s=1800,gpu_s=1080,cpu_core_s=1800,
            memory_bytes=8<<30,vram_reserved_bytes=5<<30,disk_bytes=int(1.5*(1<<30)))
M=time.monotonic
ROOT=Path.cwd().resolve()
SRC=Path(__file__).resolve().parent
JOB=SRC.parent
ENGINE=ROOT/'.r45-envs/ltdetr/bin/python'
SCORE_ENGINE=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
PROTOCOL='914d3e5ee551bfcd5e7ef056dd4027afaf524a26'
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
    s=M(); c0=core_usage(); projected=False
    event('stage_start',stage=name,timeout_s=None if deadline is None else deadline-M(),argv=list(map(str,argv)))
    with (JOB/f'{name}.log').open('wb') as f:
        p=subprocess.Popen(list(map(str,argv)),cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,
                           start_new_session=True)
        try:
            while p.poll() is None:
                budgets()
                if deadline is not None and M()>=deadline-1:
                    raise TimeoutError('GPU lock hard cap')
                if not projected and (name.startswith('train-') or name.startswith('export-')):
                    kind,arm=name.split('-')
                    r=JOB/arm/('admission.json' if kind=='train' else 'export-admission.json')
                    if r.is_file():
                        e=j(r)
                        if e['passed']:
                            remain=float(e['projected_remaining_seconds' if kind=='train' else 'projected_remaining'])
                            reserve=(230 if kind=='train' else 0)+115  # locked export reservation + both CPU scores
                            cpu_reserve=(350 if kind=='train' else 0)+120
                            pace=max(.75,min(2.15,(core_usage()-c0)/max(M()-s,1.)))
                            wall_hat=M()-start+remain+reserve
                            cpu_hat=core_usage()-cpu0+pace*remain+cpu_reserve
                            event('service_projection',stage=name,wall_projected=wall_hat,cpu_projected=cpu_hat)
                            assert wall_hat<BUDGET['wall_s'] and cpu_hat<BUDGET['cpu_core_s'], 'projected service resource limit'
                            projected=True
                time.sleep(.20)
        finally:
            kill_group(p)
            event('stage_end',stage=name,returncode=p.returncode,seconds=round(M()-s,3),cpu_core_s=core_usage()-cpu0)
    if p.returncode:
        raise RuntimeError(f'{name} exited {p.returncode}. Inspect bounded log.')


def verify():
    assert len(os.sched_getaffinity(0))==2 and good(cg/'memory.max')<=BUDGET['memory_bytes']
    assert good(cg/'memory.swap.max')==0, 'service swap disabled'
    manifest=SRC/'SHA256SUMS'
    for ln in manifest.read_text().splitlines():
        d,n=ln.split()
        assert n in ('depth.py','train.py','export.py','score.py','run.py','fifo.py','SOURCE','HIF_DEPTH_PROTOCOL.md')
        assert digest(SRC/n)==d,n
    assert len(manifest.read_text().splitlines())==8
    assert (SRC/'SOURCE').read_text().strip() and ENGINE.is_file() and SCORE_ENGINE.is_file()
    event('admitted_service',memory_max_bytes=good(cg/'memory.max'),swap_max=good(cg/'memory.swap.max'),
          effective_cpus=sorted(os.sched_getaffinity(0)), manifest_sha256=digest(manifest),protocol=PROTOCOL,
          source=(SRC/'SOURCE').read_text().strip(), budget=BUDGET)


def run_gpu(kind,arm):
    lock_fd=os.open(LOCK,os.O_RDWR)
    try:
        fcntl.flock(lock_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        hold=M()
        stage=kind+'-'+arm
        cap=BUDGET['gpu_s']
        reserve_export=230 if kind=='train' else 0
        deadline=hold+cap-sum(gpu.values())-reserve_export
        event('gpu_lock',stage=stage,spent=sum(gpu.values()),cap=cap,reserve_export=reserve_export)
        try:
            launch(stage,[ENGINE,SRC/(kind+'.py'),arm],gpu=True,deadline=deadline)
        finally:
            fcntl.flock(lock_fd,fcntl.LOCK_UN)
            gpu[kind]+=M()-hold
            event('gpu_released',stage=stage,kind_used_seconds=gpu[kind])
        assert sum(gpu.values())<=cap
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
        launch('admit',[SCORE_ENGINE,SRC/'score.py','admit'])
        completed.append('admit')
        for arm in ('T','M'):
            run_gpu('train',arm)
            assert j(JOB/arm/'train.json')['updates']==700
            completed.append(arm+'-train')
        a,b=(j(JOB/arm/'train.json') for arm in ('T','M'))
        assert all(a[k]==b[k] for k in ('order','sample_payload_sha256','depth_mask_sha256','formats')), 'paired training contract'
        for arm in ('T','M'):
            run_gpu('export',arm)
            assert j(JOB/arm/'native.json')['images']==700
            completed.append(arm+'-export')
        for arm in ('M','T'):
            launch(arm+'-score',[SCORE_ENGINE,SRC/'score.py',arm])
            completed.append(arm+'-score')
        budgets()
        decision=j(JOB/'report.json')['decision']
        assert decision in ('MATURE_REVIEW_ONLY','STOP')
        assert all(j(JOB/a/'native.json')['reserved_bytes']<=BUDGET['vram_reserved_bytes'] and
                   j(JOB/a/'train.json')['peak_reserved_bytes']<=BUDGET['vram_reserved_bytes'] for a in ('T','M'))
        outcome='COMPLETE'
        status='success'
    except BaseException as ex:
        error=repr(ex)
        event('failure',error=error)
    finally:
        assets=('report.json','inputs.json','ap_arrays.npz','M/train.json','T/train.json','M/native.json','T/native.json','M/score.json')
        result=dict(status=status,outcome=outcome,academic_decision=decision,error=error,protocol=PROTOCOL,
                    source=(SRC/'SOURCE').read_text().strip(), budget=BUDGET,stages=completed,
                    gpu_lock_seconds=sum(gpu.values()),gpu_train_seconds=gpu['train'],gpu_export_seconds=gpu['export'],
                    cpu_core_seconds=core_usage()-cpu0,wall_seconds=M()-start,
                    memory_peak_bytes=good(cg/'memory.peak'),new_bytes=used_disk(),process_exit_code=int(outcome!='COMPLETE'),
                    outcome_artifacts={n:digest(JOB/n) for n in assets if (JOB/n).exists()})
        write(JOB/'complete.json',result)
        event('terminal',**result)
    sys.exit(int(outcome!='COMPLETE'))
