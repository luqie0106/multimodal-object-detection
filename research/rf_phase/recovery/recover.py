"""CPU-only completion of the original P0 contract with canonical B image order."""
from pathlib import Path
import datetime, fcntl, hashlib, os, signal, subprocess, sys, time, json

ROOT=Path.cwd().resolve()
SRC=Path(__file__).resolve().parent
JOB=SRC.parent
ORIG=ROOT/'runs/research/rf-phase-p0-20261216a'
IRX=ROOT/'runs/production/irx-realpair-hs-20261216a'
QUEUE=ROOT/'runs/ops/training-queue/rf2-irx-serial-20261216a'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
GRADER=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
AUTH='2499c4cd98b78800b05a6ab61414ee1ab71a53dc'
BUDGET=dict(cpu=1080,wall=1320,gpu=180,mem=6<<30,disk=int(.65*(1<<30)))
M=time.monotonic


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()


def j(p): return json.loads(p.read_text())


def write(p,obj):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    tmp.replace(p)


def cpu(): return int((cg/'cpu.stat').read_text().splitlines()[0].split()[1])/1e6


def disk(): return sum(max(p.stat().st_size,p.stat().st_blocks*512) for p in JOB.rglob('*') if p.is_file() and not p.is_symlink())


def kill(proc):
    if proc and proc.poll() is None:
        os.killpg(proc.pid,signal.SIGTERM)
        try: proc.wait(timeout=.25)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL)
            proc.wait(timeout=1)


def limits():
    assert cpu()-c0+used['cpu_core_seconds']<BUDGET['cpu']-1
    assert M()-start+used['wall_seconds']<BUDGET['wall']-1
    assert disk()+used['new_bytes']<BUDGET['disk']


if __name__=='__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    os.umask(0o077)
    old=ORIG/'complete.json'
    start=M()
    cg=Path('/sys/fs/cgroup')/next(l[3:] for l in Path('/proc/self/cgroup').read_text().splitlines() if l.startswith('0::')).lstrip('/')
    c0=cpu()
    used=j(old)
    status='error'; decision=None; proc=None; err=None
    try:
        assert len(sys.argv)==1 and (SRC/'SOURCE').is_file()
        assert int((cg/'memory.max').read_text())<=BUDGET['mem'] and int((cg/'memory.swap.max').read_text())==0
        assert len(os.sched_getaffinity(0))==1
        actual=IRX/'complete.json'
        shipped=j(actual)
        d=digest(actual)
        gates=[j(QUEUE/name) for name in ('irx.recovered.gate.json','irx.continuation.gate.json') if (QUEUE/name).is_file()]
        assert any(x.get('status')=='IRX_VERIFIED' and x.get('receipt_sha256')==d for x in gates)
        assert shipped['status']=='complete' and shipped['exit_code']==0 and shipped['gpu_lock_released'] is True
        fd=os.open(LOCK,os.O_RDONLY)
        try:
            fcntl.flock(fd,fcntl.LOCK_SH|fcntl.LOCK_NB)
            fcntl.flock(fd,fcntl.LOCK_UN)
        finally:
            os.close(fd)
        assert used['outcome']=='ENGINEERING_STOP' and used['protocol']==AUTH and used['gpu_lock_seconds']<=BUDGET['gpu']
        log=(ORIG/'scoring.log').read_text()
        assert 'AssertionError: (0, 0.5' in log and 'SCORE P 43.301305651336754' in log, 'recovery scope restricted to original canonical stem-order fault'
        for ln in (SRC/'SHA256SUMS').read_text().splitlines():
            sha,n=ln.split()
            assert digest(SRC/n)==sha,n
        for f in ('native.json','admission.json','inputs.json'):
            assert digest(ORIG/f)==used['outcome_artifacts'][f]
            (JOB/f).symlink_to(ORIG/f)
        assert j(JOB/'native.json')['images']==700 and j(JOB/'native.json')['sha256']==digest(ORIG/'native.npz')
        (JOB/'native.npz').symlink_to(ORIG/'native.npz')
        m=os.open(JOB/'attempt.marker',os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600);os.close(m)
        limits()
        env=os.environ.copy()
        for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
            env[k]='1'
        env.update(PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',NUMBA_CACHE_DIR=str(JOB/'cache'))
        def term(s,f): raise InterruptedError(s)
        signal.signal(signal.SIGTERM,term)
        with (JOB/'scoring.log').open('wb') as f:
            proc=subprocess.Popen([str(GRADER),str(SRC/'score.py'),'score'],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            while proc.poll() is None:
                limits()
                time.sleep(.20)
        assert proc.returncode==0
        limits()
        decision=j(JOB/'report.json')['decision']
        assert decision in ('INFERENCE_REVIEW','P1_REVIEW_ONLY','STOP')
        status='success'
    except BaseException as e:
        err=repr(e)
    finally:
        kill(proc)
        receipt=dict(status=status,outcome='COMPLETE' if status=='success' else 'ENGINEERING_STOP',academic_decision=decision,
            protocol=AUTH,original_receipt_sha256=digest(old),original_gpu_not_repeated=True,
            prior=dict(gpu_lock_seconds=used['gpu_lock_seconds'],cpu_core_seconds=used['cpu_core_seconds'],
                       wall_seconds=used['wall_seconds'],new_bytes=used['new_bytes'],memory_peak_bytes=used['memory_peak_bytes']),
            recovered_cpu_core_seconds=cpu()-c0,recovered_wall_seconds=M()-start,recovered_disk_bytes=disk(),
            recovered_memory_peak_bytes=int((cg/'memory.peak').read_text()),scorer_rc=None if not proc else proc.returncode,
            error=err,time=datetime.datetime.now().astimezone().isoformat())
        write(JOB/'complete.json',receipt)
        print(json.dumps(receipt,ensure_ascii=False),flush=True)
    sys.exit(int(status!='success'))
