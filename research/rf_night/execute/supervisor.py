"""One persistent A→F task. Deadline, cgroup CPU, actual GPU lock and storage ledger."""
import fcntl, json, os, shutil, signal, subprocess as sp, sys, time, hashlib
from pathlib import Path
ROOT=Path.cwd(); SRC=Path(__file__).resolve().parent; JOB=SRC.parent
P=ROOT/'.r45-envs/rfdetr-lowenc/bin/python'; CPU=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
FULL=ROOT/'runs/production/train2000-20261212/rf-data/train'
A_DISK=4*2**30; F_DISK=6*2**30
START=time.monotonic()
cgpath=next(line.split('::',1)[1] for line in Path('/proc/self/cgroup').read_text().splitlines() if line.startswith('0::'))
cg=Path('/sys/fs/cgroup')/cgpath[1:]
UNIT=cg.name
assert UNIT=='mmd-rf2-a-to-f-20261216a.service'
assert (cg/'memory.max').read_text().strip()==str(9*2**30)
assert (cg/'memory.swap.max').read_text().strip()=='0'
assert sp.check_output(['loginctl','show-user',str(os.getuid()),'-p','Linger','--value'],text=True).strip()=='yes'
PHASE='A'
t0=START
log=JOB/'run.jsonl'
p=None
limit=130*60;cap=165*60
def memory():return int((cg/'memory.current').read_text())
def cores():return int((cg/'cpu.stat').read_text().split()[1])/1e6
cpu_start=cores()
global_cpu=cpu_start
def disk():
    return sum(f.stat().st_size for f in JOB.rglob('*') if f.is_file() and not f.is_symlink())
def emit(event,**v):
    row=dict(event=event,stage=PHASE,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
             wall_s=round(time.monotonic()-START,3),cpu_s=round(cores()-global_cpu,3),
             mem_bytes=memory(),**v)
    with log.open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n');f.flush()
    print(json.dumps(row,allow_nan=False),flush=True)
def kill():
    if p and p.poll() is None:
        os.killpg(p.pid,signal.SIGTERM)
        try:p.wait(5)
        except sp.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
def stop(sig,frame):raise RuntimeError('service signal '+str(sig))
signal.signal(signal.SIGTERM,stop)
signal.signal(signal.SIGINT,stop)
def phase_guard(allowance_disk):
    assert time.monotonic()-t0 < limit-8, 'stage wall'
    assert cores()-cpu_start < cap-16, 'stage CPU'
    assert disk() <= allowance_disk, 'stage storage'
    assert time.monotonic()-START < 440*60-8, 'total wall'
    assert cores()-global_cpu < 585*60-16, 'total CPU'
def stage(name,argv,deadline=None,one_core=False,disk_slack=A_DISK):
    global p
    env=os.environ.copy()
    threads='1' if one_core else '2'
    env.update(CUDA_VISIBLE_DEVICES='' if one_core else '0',OMP_NUM_THREADS=threads,
               MKL_NUM_THREADS=threads,OPENBLAS_NUM_THREADS=threads,NUMEXPR_NUM_THREADS=threads)
    env['RF2_CPU_S0']=str(cpu_start)
    env['RF2_CPU_CAP']=str(cap)
    if deadline:
        env['LGF_TRAIN_CAP']=str(int(deadline-time.monotonic()-(90 if name=='A-train' else 8)))
    argv=[str(x) for x in argv]
    if one_core:argv=['taskset','-c',str(min(os.sched_getaffinity(0))),*argv]
    emit('stage_start',name=name,argv=argv,cpus=sorted(os.sched_getaffinity(0)))
    tic=time.monotonic()
    with (JOB/(name+'.log')).open('wb') as out:
        p=sp.Popen(argv,start_new_session=True,stdout=out,stderr=sp.STDOUT,env=env)
        try:
            while p.poll() is None:
                phase_guard(disk_slack)
                if deadline:assert time.monotonic() < deadline-7, 'GPU hold limit'
                time.sleep(1)
            code=p.returncode
        finally:kill()
    emit('stage_exit',name=name,exit_code=code,elapsed_s=round(time.monotonic()-tic,3),disk_bytes=disk())
    p=None
    assert code==0,(name,code)
def held(ph):
    with LOCK.open('r+') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        start=time.monotonic()
        deadline=start+60*(105 if ph=='A' else 282)
        try:
            assert not sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(),'GPU occupied'
            line=sp.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True)
            assert 'RTX 5050' in line and len(line.splitlines())==1
            emit('gpu_lock',phase=ph)
            stage(ph+'-train',[P,'-Bu',SRC/'train.py',ph],deadline=deadline,disk_slack=A_DISK if ph=='A' else A_bytes+F_DISK)
            if ph=='A':stage('B-export',[P,'-Bu',SRC/'train.py','B'],deadline=deadline)
        finally:
            emit('gpu_released',phase=ph,gpu_lock_s=round(time.monotonic()-start,3))
            fcntl.flock(fd,fcntl.LOCK_UN)
def mem_avail():
    return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
rc=1
status='ENGINEERING_STOP'
try:
    assert mem_avail()>10*2**30 and shutil.disk_usage(JOB).free>12*2**30, 'host free capacity'
    emit('takeover',unit=UNIT,source=(SRC/'SOURCE').read_text().strip(),linger=True,shared_lock=str(LOCK))
    stage('base',[CPU,'-Bu',SRC/'score_b.py','base'],one_core=True)
    held('A')
    stage('B-score',[CPU,'-Bu',SRC/'score_b.py','final'],one_core=True)
    A_bytes=disk()
    emit('A_complete',stage_disk=A_bytes,stage_mem_peak=int((cg/'memory.peak').read_text()))
    d=json.loads((JOB/'result.json').read_text())
    keys={'point','two_pos_intervals','four_folds','mAP10',*(k+f'_{i}' for i in range(2) for k in ('AP50_safe','AP95_safe','Strict_sum'))}
    checks=d['checks']
    assert set(checks)==keys and all(type(y) is bool for y in checks.values())
    passed=d['verdict']=='PASS' and all(checks.values())
    assert passed==(d['verdict']=='PASS')
    if not passed:
        status='A_STOP_NO_F'
    else:
        # Log today's immediately available window; remaining allowed service time must
        # cover the entire F ceiling. No launch solely on existence of new weights.
        remaining=440*60-(time.monotonic()-START)
        enough=remaining>=310*60 and cores()-global_cpu<=165*60 and A_bytes<=A_DISK
        if not enough or mem_avail()<=11*2**30 or shutil.disk_usage(JOB).free<=F_DISK:
            status='A_PASS_F_RESOURCE_STOP'
        else:
            assert (SRC/'OWNER').read_text().strip()=='Sentinel_de56761d42708191877943446ff20437 A→F Train2000 training only'
            emit('F_gate_pass',checks=checks)
            PHASE='F';t0=time.monotonic();cpu_start=cores();limit=310*60;cap=420*60
            sp.run(['systemctl','--user','set-property','--runtime',UNIT,'MemoryMax=10G'],check=True,timeout=8)
            assert (cg/'memory.max').read_text().strip()==str(10*2**30)
            data=JOB/'rf-data-full';data.mkdir()
            # Native datamodule checks train and valid layout. No validation is enabled.
            # Expose only the approved Train2000 training tree, never original valid/H600.
            (data/'train').symlink_to(FULL,target_is_directory=True)
            (data/'valid').symlink_to(FULL,target_is_directory=True)
            held('F')
            assert (JOB/'F/complete.json').is_file()
            final=json.loads((JOB/'F/complete.json').read_text())
            assert final['epochs']==50 and final['counts']['accumulation_boundaries']==6250
            status='F_COMPLETE_NO_PRODUCTION'
    rc=0
except BaseException as err:
    emit('stop',error=repr(err))
    raise
finally:
    kill()
    emit('terminal',status=status,exit_code=rc,gpu_ledger='run.jsonl',memory_peak=int((cg/'memory.peak').read_text()),
         disk_bytes=disk(),A_F_approval=True,production=False)
