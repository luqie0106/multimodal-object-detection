"""One P-hard endpoint under a user-level systemd cgroup and existing GPU lock."""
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
from budget import (CAPS, PAST, FIRST_ID, FIRST_SHA, FIRST_SERVICE_SHA, FIRST_CAUSE, RESUME_ID,
                    RESUME_SHA, RESUME_SERVICE_SHA, DIAG_SHA, UNIFIED_AMENDMENT, GUARD_STOP_ID, GUARD_STOP_SHA,
                    cpu, group, new_bytes)

M=time.monotonic
ROOT=Path.cwd().resolve()
SRC=Path(__file__).resolve().parent
JOB=SRC.parent
PY=ROOT/'.r45-envs/ltdetr/bin/python'
SCORE_PY=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
ARM='P-hard'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(1<<20),b''):
            h.update(x)
    return h.hexdigest()

def read(p): return json.loads(p.read_text())

def write(p,d):
    z=p.with_suffix('.tmp')
    z.write_text(json.dumps(d,allow_nan=False,ensure_ascii=False,indent=2)+'\n')
    z.replace(p)

def event(name,**kw):
    with (JOB/'run.jsonl').open('a') as f:
        f.write(json.dumps(dict(event=name,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                wall_s=round(M()-start,3),**kw),allow_nan=False)+'\n')

def good(file): return int((group()/file).read_text())

def check():
    assert M()-start+PAST['wall_seconds']<CAPS['wall_seconds']-3,'cumulative wall budget'
    assert cpu()-cpu0+PAST['cpu_core_seconds']<CAPS['cpu_core_seconds']-3,'cumulative CPU budget'
    assert new_bytes(JOB)+PAST['disk_bytes']<CAPS['disk_bytes'],'cumulative disk budget'

def verify():
    proof=read(SRC/'ready.json')
    assert proof['owner_approval']=='Sentinel_d343d9fcfd84819186fa73147e004ff1'
    assert proof['guard_stop_sha']==GUARD_STOP_SHA
    prior_guard=ROOT/'runs/research'/GUARD_STOP_ID
    assert sha(prior_guard/'service.json')==GUARD_STOP_SHA
    assert not (prior_guard/'complete.json').exists()
    assert new_bytes(prior_guard)<=524288
    assert proof['prior_attempt_receipts']==[FIRST_SHA,RESUME_SHA] and proof['prior_charged']==PAST
    for ident,done,outer in ((FIRST_ID,FIRST_SHA,FIRST_SERVICE_SHA),(RESUME_ID,RESUME_SHA,RESUME_SERVICE_SHA)):
        old=ROOT/'runs/research'/ident
        assert sha(old/'service.json')==outer and sha(old/'complete.json')==done
        f=read(old/'complete.json')
        assert f['status']=='ENGINEERING_STOP' and f['decision'] is None and f['gpu_lock_seconds']==0.
    assert FIRST_CAUSE in (ROOT/'runs/research'/FIRST_ID/'admit.log').read_text()
    assert "('C', 'WBF coords/scores/class/tie', '003299')" in (ROOT/'runs/research'/RESUME_ID/'admit.log').read_text()
    assert sha(SRC/'diagnosis.json')==DIAG_SHA
    assert proof['amendment']==UNIFIED_AMENDMENT and proof['budget']==CAPS
    assert {g for g in proof['files']}=={'budget.py','run.py','seam.py','train.py','export.py','score.py','queue_ph.py',
                                        'P_HARD_PROTOCOL.md','P_HARD_AMENDMENT.md','P_HARD_UNIFIED_AMENDMENT.md','diagnosis.json',
                                        'test_queue_guard.py','P_HARD_NIGHT_GUARD.md'}
    assert all(sha(SRC/f)==h for f,h in proof['files'].items())
    assert good('memory.max')==CAPS['memory_bytes'] and good('memory.swap.max')==0
    cpus=sorted(os.sched_getaffinity(0))
    assert len(cpus)==2
    cores={((Path(f'/sys/devices/system/cpu/cpu{k}/topology/physical_package_id')).read_text(),
            (Path(f'/sys/devices/system/cpu/cpu{k}/topology/core_id')).read_text()) for k in cpus}
    assert len(cores)==2
    assert PY.is_file() and SCORE_PY.is_file() and LOCK.is_file()
    event('admitted_service',source=proof['source'],amendment=proof['amendment'],
          caps=CAPS,charged_before_this_run=PAST,cpus=cpus,memory_max=good('memory.max'),swap_max=good('memory.swap.max'))
    return proof

def stop(proc):
    if proc.poll() is None:
        os.killpg(proc.pid,signal.SIGTERM)
        try: proc.wait(timeout=.25)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL)
            proc.wait(timeout=1)

def launch(stage,source,arg,deadline=None):
    check()
    env=os.environ.copy()
    n='2' if deadline else '1'
    env.update({k:n for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
                              'NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS')})
    env.update(CUDA_VISIBLE_DEVICES='0' if deadline else '',
               PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',NUMBA_CACHE_DIR=str(JOB/'cache'),
               PH_CPU_ZERO=str(cpu0-PAST['cpu_core_seconds']),
               PH_WALL_DEADLINE=str(start+CAPS['wall_seconds']-PAST['wall_seconds']))
    argv=[str(PY if deadline or stage=='historical-C' else SCORE_PY),str(SRC/source),arg]
    if deadline:
        env['NG_STAGE_DEADLINE']=str(deadline)
    else:
        argv=['taskset','-c',str(min(os.sched_getaffinity(0))),*argv]
    t=M()
    event('stage_start',stage=stage,cuda=env['CUDA_VISIBLE_DEVICES'],
          monotonic_deadline=deadline,argv=argv)
    with (JOB/(stage+'.log')).open('xb') as fd:
        p=subprocess.Popen(argv,cwd=ROOT,env=env,start_new_session=True,stdout=fd,stderr=subprocess.STDOUT)
        try:
            while p.poll() is None:
                check()
                if deadline and M()>=deadline-2.5: raise TimeoutError('cumulative GPU cap with process-stop reserve')
                time.sleep(.20)
        finally:
            stop(p)
            event('stage_end',stage=stage,returncode=p.returncode,seconds=M()-t,cpu=cpu()-cpu0)
    if p.returncode: raise RuntimeError(f'{stage} exited {p.returncode}; see archived stage log')

def lock_run(stage):
    with LOCK.open('r+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        t=M()
        total_left=CAPS['gpu_lock_seconds']-PAST['gpu_lock_seconds']-sum(gpu.values())
        deadline=t+total_left-(60 if stage=='train' else 0)
        event('gpu_lock',stage=stage,seconds_remaining=total_left)
        try:
            if deadline<=M()+2: raise TimeoutError('insufficient cumulative GPU budget')
            launch(stage,stage+'.py',ARM,deadline)
        finally:
            fcntl.flock(lock,fcntl.LOCK_UN)
            gpu[stage]+=M()-t
            event('gpu_release',stage=stage,seconds=gpu[stage])
        assert sum(gpu.values())+PAST['gpu_lock_seconds']<=CAPS['gpu_lock_seconds']

if __name__=='__main__':
    assert len(sys.argv)==1
    os.umask(0o077)
    (JOB/'attempt.marker').touch(exist_ok=False)
    start=M();cpu0=cpu();gpu={'train':0.,'export':0.};stages=[];decision=None
    proof={};message=None;status='ENGINEERING_STOP'
    def terminate(*_):
        raise InterruptedError('systemd termination')
    signal.signal(signal.SIGTERM,terminate)
    try:
        proof=verify()
        launch('historical-C','score.py','historical');stages.append('historical-C')
        launch('unified-references','score.py','rebuild');stages.append('unified-references')
        assert read(JOB/'historical-C-proof.json')['passed'] and read(JOB/'reference-admission.json')['passed']
        now=M()
        assert CAPS['wall_seconds']-(now-start)-PAST['wall_seconds']>=330, 'whole-run wall preflight'
        assert CAPS['cpu_core_seconds']-(cpu()-cpu0)-PAST['cpu_core_seconds']>=445, 'whole-run CPU preflight'
        event('passed_both_reference_admissions',historical_C_sha256=sha(JOB/'historical-C-proof.json'),
              canonical_references_sha256=sha(JOB/'reference-admission.json'),extra_gpu_work=0)
        lock_run('train');stages.append('train')
        train=read(JOB/ARM/'train.json')
        assert train['updates']==train['ema_updates']==700
        lock_run('export');stages.append('export')
        exp=read(JOB/ARM/'native.json')
        assert exp['images']==700 and exp['parity_first_8']
        assert max(exp['reserved_bytes'],train['peak_reserved_bytes'])<=CAPS['reserved_bytes']
        launch('score','score.py',ARM);stages.append('score')
        decision=read(JOB/'report.json')['decision']
        assert decision in ('STOP','MATURE_REVIEW_ONLY')
        check()
        status='COMPLETE'
    except BaseException as ex:
        message=repr(ex)
        event('failure',error=message)
    finally:
        names=('inputs.json','historical-C-proof.json','reference-admission.json','unified-reference.pkl','report.json','ap_arrays.npz','ledger_phard_vs_C.json.gz','ledger_phard_vs_F0.json.gz',
               'P-hard/train.json','P-hard/native.json','P-hard/admission.json','P-hard/first-batch-proof.json',
               'P-hard/export-admission.json','full_lineage.json.gz','full_formal_predictions.json.gz')
        assets={x:sha(JOB/x) for x in names if (JOB/x).is_file()}
        if status=='COMPLETE':
            try:
                check()
            except BaseException as ex:
                status='ENGINEERING_STOP'
                message=repr(ex)
        retry=dict(gpu_lock_seconds=sum(gpu.values()),cpu_core_seconds=cpu()-cpu0,
                   wall_seconds=M()-start,disk_bytes=new_bytes(JOB),memory_peak_bytes=good('memory.peak'))
        combined={k:(max(retry[k],PAST[k]) if k=='memory_peak_bytes' else retry[k]+PAST[k]) for k in retry}
        receipt=dict(status=status,decision=decision if status=='COMPLETE' else None,error=message,
                     source=proof.get('source'),amendment=proof.get('amendment'),stages=stages,caps=CAPS,
                     **combined,prior_attempt_receipts=[FIRST_SHA,RESUME_SHA],prior_guard_stop_receipt=GUARD_STOP_SHA,
                     prior_charged=PAST,resume_only=retry,
                     gpu_lock_by_stage=gpu,swap_bytes=good('memory.swap.current'),
                     process_exit_code=int(status!='COMPLETE'),assets=assets)
        write(JOB/'complete.json',receipt)
        event('terminal',**receipt)
    sys.exit(int(status!='COMPLETE'))
