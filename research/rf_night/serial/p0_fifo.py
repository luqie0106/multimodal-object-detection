"""One P0 insertion using the original production-first disk FIFO."""
import importlib.util
import json
from pathlib import Path
import subprocess as sp
import sys
import time
from fifo_gate import P, ROOT, AUNIT, IUNIT, FUNIT, read, write, sha, show, no_running, release

ID='rf-phase-p0-20261216a'
UNIT='mmd-rf-phase-p0-20261216a.service'
APPROVAL='Sentinel_6b32873ea7208191974ab9ec1bf9881d'
IRX='irx-realpair-hs-deferred-20261216a'
HSE='hse-original-anchor-deferred-20261216a'
FULL='rf2-full-after-irx-deferred-20261216a'
LEGACY=ROOT/'runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py'
Q=ROOT/'runs/ops/training-queue'
D=ROOT/'runs/research'/ID
PY=Path.home()/'miniconda3/envs/fusion/bin/python'

def check():
    m=read(P/'p0.admitted.json')
    assert m['approval']==APPROVAL and m['ready'] is True
    assert m['unit']==UNIT and m['boundary']=='P0-only no H600/Test1000/training/production'
    assert m['entry_path']==str(D/'src/run.py')
    manifest=Path(m['manifest_path'])
    assert manifest.is_relative_to(D/'src')
    assert sha(manifest)==m['manifest_sha256'] and sha(D/'src/run.py')==m['entry_sha256']
    assert m['argv']==[str(PY),str(D/'src/run.py')] and PY.is_file()
    assert m['cpu_affinity'] in ('2','2-3')
    return m

def store_after_production(state,entry):
    assert not state['paused']
    rows=state['tasks'];ids=[t['spec']['id'] for t in rows]
    assert len(ids)==len(set(ids)) and ID not in ids
    i,h,f=(ids.index(k) for k in (IRX,HSE,FULL))
    assert i<h<f
    running=[k for k,t in enumerate(rows) if t['status']=='running']
    if (len(running)==1 and running[0]<f and rows[f]['status']=='queued'
            and rows[f]['stage']==0 and not rows[f].get('resume')):
        # A claimed job keeps this from racing the legacy worker's unlocked
        # choose→claim window. Never alter a previously claimed Full task.
        rows.insert(f,entry)
        return 'after-production-before-pending-Full'
    rows.append(entry)
    return 'append-without-moving-existing-claims'

def append():
    m=check()
    assert no_running(show(UNIT)) and not (D/'complete.json').exists()
    z=importlib.util.spec_from_file_location('legacy_fifo',LEGACY)
    legacy=importlib.util.module_from_spec(z);z.loader.exec_module(legacy)
    assert Path(legacy.DEFAULT)==Q
    argv=['/usr/bin/python3','-Bu',str(P/'p0_fifo.py'),'execute']
    spec=dict(id=ID,directory=str(P/'p0-fifo'),cwd=str(ROOT),gpu=False,authorized=True,
        stages=[dict(name='gate',argv=argv,resume_argv=argv)],
        env=dict(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
    legacy.validate(spec); entry=dict(spec=spec,status='queued',stage=0,added=time.time())
    with legacy.state(Q) as q: position=store_after_production(q,entry)
    write(P/'p0-queue-receipt.json',dict(position=position,entry=entry))
    print(json.dumps(dict(position=position,id=ID),indent=2))

def execute():
    out=P/'p0.gate.json'
    if out.exists():print(out.read_text(),flush=True);return
    try:
        with (P/'p0.invoked').open('x') as f:f.write(str(time.time())+'\n')
    except FileExistsError:
        write(out,dict(status='INTERRUPTED_NO_RETRY'));return
    launched=False
    try:
        tasks=read(Q/'state.json')['tasks']
        assert next(t for t in tasks if t['spec']['id']==IRX)['status']=='done'
        hse=next(t for t in tasks if t['spec']['id']==HSE)
        if hse['status']=='cancelled':
            handoff=read(P/'hse.parallel-detached.json')['queue']
            assert handoff==hse
            assert hse['parallel_dispatch']['approval']=='Sentinel_91fd9b7f5ad88191b05847a495e88ffe'
            assert time.time()-hse['parallel_dispatch']['detached_unix']>240, 'Parallel HSE dispatch interval not expired'
        else:assert hse['status']=='done'
        assert all(no_running(show(u)) for u in (AUNIT,IUNIT,'mmd-hse-original-anchor-20261216a.service',FUNIT))
        release()
        m=check()
        assert show(UNIT).get('LoadState')=='not-found'
        quota='100%' if m['cpu_affinity']=='2' else '200%'
        cmd=['systemd-run','--user','--wait','--unit='+UNIT,'--working-directory='+str(ROOT),
            '--property=Type=exec','--property=RuntimeMaxSec=1320','--property=MemoryMax=6G','--property=MemorySwapMax=0',
            '--property=Nice=19','--property=IOSchedulingClass=idle','--property=CPUQuota='+quota,
            '--property=CPUAffinity='+m['cpu_affinity'],'--property=UMask=0077','--property=TasksMax=40',
            '--property=KillMode=control-group','--property=TimeoutStopSec=12','--property=Restart=no',
            '--property=StandardOutput=append:'+str(D/'service.log'),'--property=StandardError=append:'+str(D/'service.log'),
            '--setenv=HF_HUB_OFFLINE=1','--setenv=TRANSFORMERS_OFFLINE=1','--setenv=PYTHONDONTWRITEBYTECODE=1',
            *['--setenv='+v+'=1' for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS')],
            *m['argv']]
        begun=time.time();launched=True
        rc=sp.run(cmd,timeout=1360).returncode
        facts=show(UNIT)
        write(P/'p0.child.json',dict(unit=UNIT,exit_code=rc,begun=begun,ended=time.time(),unit_status_after=facts))
        assert rc==0 and no_running(facts)
        path=D/'complete.json'; c=read(path);assert path.stat().st_mtime>=begun
        assert c['gpu_lock_seconds']<=180 and c['cpu_core_seconds']<=1080 and c['wall_seconds']<=1320
        assert c['memory_peak_bytes']<=6*2**30 and c['new_bytes']<=int(.65*2**30)
        write(out,dict(status='P0_TERMINAL_VERIFIED',receipt_sha256=sha(path),runner_status=c['status'],
                       outcome=c['outcome'],academic_decision=c['academic_decision']))
    except Exception as exc:
        unsafe=bool(launched and not no_running(show(UNIT)))
        write(out,dict(status='P0_INCOMPLETE',reason=repr(exc),retry=False,suppress_unrelated=unsafe))
        if unsafe:raise RuntimeError('P0 process still owns resources; FIFO safety stop') from exc
    finally:print(out.read_text(),flush=True)

if __name__=='__main__':
    {'append':append,'execute':execute}[sys.argv[1]]()
