"""Deferred Full worker. The existing FIFO triggers this dedicated control group."""
import fcntl, hashlib, json, os, shutil, signal, subprocess as sp, sys, time
from pathlib import Path

ROOT=Path.cwd()
JOB=Path(__file__).resolve().parent.parent
P=ROOT/'runs/ops/training-queue/rf2-irx-serial-20261216a'
A=ROOT/'runs/research/rf2-a-to-f-20261216a'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
FULL=ROOT/'runs/production/train2000-20261212/rf-data/train'
PY=ROOT/'.r45-envs/rfdetr-lowenc/bin/python'
SRC=JOB/'src'
sys.path.insert(0,str(P))
from fifo_gate import seal_a,irx_ok,read,write

S=time.monotonic()
cgpath=next(l.split('::',1)[1] for l in Path('/proc/self/cgroup').read_text().splitlines() if l.startswith('0::'))
cg=Path('/sys/fs/cgroup')/cgpath[1:]
assert cg.name=='mmd-rf2-full-after-irx-20261216a.service'
assert (cg/'memory.max').read_text().strip()==str(10*2**30)
assert (cg/'memory.swap.max').read_text().strip()=='0'
assert len(os.sched_getaffinity(0))<=4
def core_s():return int((cg/'cpu.stat').read_text().split()[1])/1e6
def disk():return sum(f.stat().st_size for f in JOB.rglob('*') if f.is_file() and not f.is_symlink())
base=core_s()
held_s=0.
rc=1;stage='F_PRECHECK';proc=None
def log(event,**q):
    row=dict(event=event,wall_s=round(time.monotonic()-S,3),cpu_s=round(core_s()-base,3),
             disk_bytes=disk(),memory_peak=int((cg/'memory.peak').read_text()),**q)
    with (JOB/'run.jsonl').open('a') as f:f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())
    print(json.dumps(row),flush=True)
def kill():
    if proc and proc.poll() is None:
        os.killpg(proc.pid,signal.SIGTERM)
        try:proc.wait(5)
        except sp.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
def stop(sig,frame):raise RuntimeError('service signal '+str(sig))
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
try:
    a=seal_a()
    assert a['verdict']=='PASS'
    assert a['result_sha256']==read(P/'A-sealed.json')['result_sha256']
    assert a['terminal']['wall_s']+310*60<=440*60
    assert a['terminal']['cpu_s']+420*60<=585*60
    assert a['gpu_lock_s']+282*60<=387*60
    i=read(P/'irx.gate.json')
    assert i['status']=='IRX_VERIFIED'
    assert {k:v for k,v in i.items() if k!='status'}==irx_ok(read(P/'irx.child.json'))
    assert shutil.disk_usage(JOB).free>6*2**30
    free=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
    assert free>=11*2**30
    assert (SRC/'OWNER').read_text().strip()=='Sentinel_078f82840b1081918ea2fd7148d8920c Train2000 only after IRX'
    assert not (JOB/'F').exists()
    # The legacy FIFO passes no GPU descriptor for its wrapper. Full owns the
    # only shared mutex for the actual GPU lifetime; no GPU while waiting.
    with LOCK.open('r+') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        start=time.monotonic()
        try:
            assert not sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,timeout=6).strip()
            assert 'RTX 5050' in sp.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True,timeout=6)
            layout=JOB/'rf-data-full';layout.mkdir()
            # Required native dataset layout, disabled validation. No separate
            # historical H600 manifest or prediction path is exposed here.
            (layout/'train').symlink_to(FULL,target_is_directory=True)
            (layout/'valid').symlink_to(FULL,target_is_directory=True)
            env=os.environ|dict(CUDA_VISIBLE_DEVICES='0',RF2_CPU_S0=str(base),RF2_CPU_CAP='25200',
                                LGF_TRAIN_CAP=str(int(282*60-(time.monotonic()-start)-8)))
            stage='F_TRAIN'
            log('gpu_lock',A_result_sha256=a['result_sha256'],IRX_receipt_sha256=i['receipt_sha256'])
            with (JOB/'F-train.log').open('xb') as out:
                proc=sp.Popen([PY,'-Bu',SRC/'train.py','F'],env=env,stdout=out,stderr=sp.STDOUT,start_new_session=True)
                try:
                    while proc.poll() is None:
                        assert time.monotonic()-start < 282*60-7,'F GPU cap'
                        assert time.monotonic()-S < 310*60-7,'F service cap'
                        assert core_s()-base < 420*60-16,'F CPU cap'
                        assert disk()<=6*2**30,'F disk cap'
                        time.sleep(1)
                    code=proc.returncode
                finally:kill()
            log('stage_exit',exit_code=code)
            assert code==0
            z=read(JOB/'F/complete.json')
            q=z['counts']
            assert z['epochs']==50 and q['accumulation_boundaries']==6250 and q['ema_updates']==q['successful_optimizer_updates']>0
            assert q['ema_updates']+q['amp_skips']==6250 and z['peak_mib']<=4.8*1024
            assert read(JOB/'F/admission.json')['passed'] is True
            log('endpoints_retained',checkpoint=z['checkpoint'],sha256=z['sha'])
        finally:
            held_s=time.monotonic()-start
            fcntl.flock(fd,fcntl.LOCK_UN)
            log('gpu_released',gpu_lock_s=held_s)
    rc=0;stage='COMPLETE_NO_EXPORT'
finally:
    kill()
    log('terminal',stage=stage,exit_code=rc,gpu_lock_s=held_s,production=False)
