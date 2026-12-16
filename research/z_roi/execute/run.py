"""One bounded attempt in a standalone cgroup; release the shared lock before E05."""
import fcntl
import os
import shutil
from pathlib import Path
import signal
import subprocess
import time
import traceback

from common import ROOT,SRC,JOB,ENGINE,PROTOCOL,BUDGET,ORIGINAL_BUDGET,FIRST,FIRST_COMPLETE_SHA,OFFSET,read,write,sha,stamp

M=time.monotonic
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
CORE=Path('/sys/fs/cgroup')/next(v[3:].lstrip('/') for v in
                                  Path('/proc/self/cgroup').read_text().splitlines() if v.startswith('0::'))


def cpu():
    return int(dict(x.split() for x in (CORE/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6


def disk():
    return sum(max(p.stat().st_size,p.stat().st_blocks*512)
               for p in JOB.rglob('*') if p.is_file() and not p.is_symlink())


def enforce():
    assert cpu()-cpu0<BUDGET['cpu_s']-3,'cumulative CPU hard protection'
    assert M()-t0<BUDGET['wall_s']-4,'service wall protection'
    assert disk()<BUDGET['disk'],'experiment disk protection'


def stage(name,file,*args,deadline=None):
    enforce()
    gpu=deadline is not None
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='0' if gpu else '',PYTHONDONTWRITEBYTECODE='1',
               NUMBA_CACHE_DIR=str(JOB/'cache'),ZROI_GPU_DEADLINE=str(deadline),
               ZROI_WALL_DEADLINE=str(t0+BUDGET['wall_s']),ZROI_CGROUP=str(CORE),
               ZROI_CPU_ORIGIN=str(cpu0))
    for n in ('OMP','MKL','OPENBLAS','NUMEXPR','NUMBA'):
        env[n+'_NUM_THREADS']='2' if gpu else '1'
    argv=[str(ENGINE),'-Bu',str(SRC/file),*args]
    if not gpu: argv=['taskset','-c',str(min(os.sched_getaffinity(0))),*argv]
    started=M(); c0=cpu()
    proc=None
    try:
        with (JOB/(name+'.log')).open('xb') as fh:
            proc=subprocess.Popen(argv,cwd=ROOT,env=env,stdout=fh,stderr=subprocess.STDOUT,start_new_session=True)
            while proc.poll() is None:
                enforce()
                if deadline is not None and M()>deadline-2: raise TimeoutError('GPU hard protection')
                time.sleep(.25)
            if proc.returncode: raise RuntimeError(f'{name} exited {proc.returncode}, see {name}.log')
    finally:
        if proc is not None and proc.poll() is None:
            os.killpg(proc.pid,signal.SIGTERM)
            try: proc.wait(.3)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait(1)
        stages[name]=dict(exit=None if proc is None else proc.returncode,wall_s=M()-started,cpu_s=cpu()-c0)
        write(JOB/'stages.json',stages)


def reuse_sealed():
    old=FIRST/'complete.json'
    assert sha(old)==FIRST_COMPLETE_SHA
    r=read(old)
    assert r['outcome']=='ENGINEERING_STOP' and r['decision'] is None and r['process_exit_code']==1
    assert r['source']=='90b01c68fe4b7152662dda90eebbce880203d9dd' and r['protocol']==PROTOCOL
    assert r['resource_limits']==ORIGINAL_BUDGET and r['gpu_lock_seconds']==OFFSET['gpu_s']
    assert r['cpu_core_seconds']<=OFFSET['cpu_s'] and r['service_wall_seconds']<=OFFSET['wall_s']
    assert r['new_bytes']==OFFSET['disk'] and r['stages']['forward']['exit']==1
    assert not any((FIRST/n).exists() for n in ('report.json','parity.json','admission.json','crops.jsonl.gz','crops-partial.jsonl.gz'))
    f=FIRST/'forward.log'
    assert "cfgops[0]['size']==[1024,1024]" in f.read_text()
    s=read(FIRST/'service.json')
    assert s['hash']==FIRST_COMPLETE_SHA and s['service_exit']==1 and s['outcome']=='ENGINEERING_STOP'
    assert '6.849s' in s['stderr'] and '5.229s' in s['stderr']
    for n in ('identity.json','windows.json'):
        assert sha(FIRST/n)==r['assets'][n]
        with (FIRST/n).open('rb') as src,(JOB/n).open('xb') as dst:
            shutil.copyfileobj(src,dst)
        assert sha(JOB/n)==r['assets'][n]
    pr=read(JOB/'identity.json')
    assert pr['plan_sha256']==r['assets']['windows.json']
    for name,q in pr['verified'].items():
        p=Path(name)
        assert stamp(p)==q['stat'] and sha(p)==q['sha256'] and stamp(p)==q['stat'],name
    plan=read(JOB/'windows.json')
    assert not plan['annotation_payload_parsed'] and len(plan['frames'])==700
    assert plan['routed']==681 and plan['physical']==1362
    write(JOB/'resume.json',dict(first_complete_sha256=FIRST_COMPLETE_SHA,first_service_sha256=sha(FIRST/'service.json'),
          first_forward_log_sha256=sha(f),inherited=r['assets'],first_measured=r,charged=OFFSET,
          retained_remaining=BUDGET,scientific_change=False,no_plan_regeneration=True))


def run():
    global t0,cpu0,stages
    os.umask(0o077)
    ready=read(SRC/'ready.json')
    with (JOB/'attempt.marker').open('x') as f:f.write(ready['source']+'\n')
    t0=M();cpu0=cpu()
    stages={};used_gpu=0.;result='ENGINEERING_STOP';verdict=None;ex=None
    signal.signal(signal.SIGTERM,lambda s,f: (_ for _ in ()).throw(InterruptedError(s)))
    try:
        assert all(sha(SRC/k)==v for k,v in ready['files_sha256'].items())
        assert int((CORE/'memory.max').read_text())==BUDGET['memory']
        assert int((CORE/'memory.swap.max').read_text())==0 and len(os.sched_getaffinity(0))<=2
        t=M();before=cpu()
        reuse_sealed()
        stages['reuse_sealed']=dict(exit=0,wall_s=M()-t,cpu_s=cpu()-before)
        p=read(JOB/'windows.json')
        if not p['routed']:
            verdict='STOP_NO_ROUTING_SUPPORT';result='COMPLETE'
            write(JOB/'report.json',dict(decision=verdict,detail='K and Z equal F0 everywhere, no fit or inference.'))
            return
        with LOCK.open('r+b') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            started=M()
            try:
                apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],
                                             text=True,timeout=5).strip()
                assert not apps,'GPU incumbent'
                stage('forward','forward.py',deadline=started+BUDGET['gpu_s'])
            finally:
                used_gpu=M()-started
                fcntl.flock(lock,fcntl.LOCK_UN)
        assert used_gpu<=BUDGET['gpu_s']
        stage('score','score.py','score')
        enforce()
        verdict=read(JOB/'report.json')['decision']
        assert verdict in ('STOP','MATURE_REVIEW_ONLY')
        result='COMPLETE'
    except BaseException as e:
        ex=repr(e);traceback.print_exc()
    finally:
        a=['resume.json','identity.json','windows.json','parity.json','admission.json','forward.json','crops.jsonl.gz',
           'crops-partial.jsonl.gz','report.json','formal.json.gz','lineage.json.gz','ap_arrays.npz','stages.json']
        forward=read(JOB/'forward.json') if (JOB/'forward.json').is_file() else {}
        admission=read(JOB/'admission.json') if (JOB/'admission.json').is_file() else {}
        assets={k:sha(JOB/k) for k in a if (JOB/k).is_file()}
        if result=='COMPLETE':
            try: enforce()
            except AssertionError as e:
                result='ENGINEERING_STOP';verdict=None;ex=repr(e)
        write(JOB/'complete.json',dict(outcome=result,decision=verdict,error=ex,resource_limits=ORIGINAL_BUDGET,remaining_limits_at_start=BUDGET,
              gpu_lock_seconds=used_gpu,cpu_core_seconds=cpu()-cpu0,service_wall_seconds=M()-t0,
              cumulative=dict(gpu_lock_seconds=OFFSET['gpu_s']+used_gpu,cpu_core_seconds=OFFSET['cpu_s']+cpu()-cpu0,
                              service_wall_seconds=OFFSET['wall_s']+M()-t0, new_bytes=OFFSET['disk']+disk()),
              memory_peak_bytes=int((CORE/'memory.peak').read_text()),
              reserved_peak_bytes=forward.get('peak_reserved_bytes',admission.get('peak_reserved_bytes')),
              new_bytes=disk(),swap_max=int((CORE/'memory.swap.max').read_text()),
              source=ready['source'],protocol=PROTOCOL,stages=stages,process_exit_code=int(result!='COMPLETE'),
              assets=assets))
    raise SystemExit(int(result!='COMPLETE'))


if __name__=='__main__': run()
