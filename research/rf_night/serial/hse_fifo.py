"""Single approved HSE insertion through the original FIFO, never a GPU task."""
import importlib.util
import json
from pathlib import Path
import subprocess as sp
import sys
import time
from fifo_gate import P, ROOT, AUNIT, IUNIT, read, write, sha, show, no_running, release

HSE='hse-original-anchor-deferred-20261216a'
IRX='irx-realpair-hs-deferred-20261216a'
FULL='rf2-full-after-irx-deferred-20261216a'
APPROVAL='Sentinel_77c4177432a481918dabbeab2e2b3ab1'
QUOTA_WAIVER='Sentinel_8f2a8b077c348191b0db7fd928f6ece6'
LEGACY=ROOT/'runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py'
qroot=ROOT/'runs/ops/training-queue'

def config():
    m=read(P/'hse.admitted.json')
    assert m['approval']==APPROVAL and m['ready'] is True
    assert m['rules_checked'] is True and m['leaderboard_retention_checked'] is True
    assert m['quota_status']=='unresolved' and m['quota_waiver']==QUOTA_WAIVER and m['offline_only'] is True
    assert m['automatic_submission'] is False and m['submission_limit_checked'] is False
    base=Path(m['production_directory'])
    entry=Path(m['entry_path']);manifest=Path(m['manifest_path']);rules=Path(m['rules_receipt_path'])
    python=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
    assert m['argv']==[str(python),'-Bu',str(entry)] and python.is_file()
    assert base.is_relative_to(ROOT/'runs/production') and entry.is_relative_to(base) and manifest.is_relative_to(base)
    assert base.name=='hse-original-anchor-20261216a' and m['unit']=='mmd-hse-original-anchor-20261216a.service'
    assert rules.is_relative_to(base) and sha(rules)==m['rules_receipt_sha256']
    receipt=read(rules)
    assert receipt['project_id']==10900305 and receipt['rules_checked_for_local_candidate'] is True
    assert receipt['known_multihypothesis_conflict'] is False and receipt['retains_best_score'] is True
    assert receipt['submit_quota_verified'] is False and receipt['submission_authorized'] is False
    assert receipt['offline_quota_waiver_message_id']==QUOTA_WAIVER and receipt['original_approval_message_id']==APPROVAL
    assert sha(entry)==m['entry_sha256'] and sha(manifest)==m['manifest_sha256']
    return m

def insert_after_irx(state,entry):
    assert not state['paused']
    rows=state['tasks']
    ids=[t['spec']['id'] for t in rows]
    assert HSE not in ids and len(ids)==len(set(ids))
    i,j=ids.index(IRX),ids.index(FULL)
    assert i<j
    assert rows[i]['status']=='running' and rows[i].get('pid',0)>0
    assert rows[j]['status']=='queued' and rows[j]['stage']==0 and not rows[j].get('resume')
    assert sum(t['status']=='running' for t in rows)==1
    # The worker has already claimed IRX, so no idle select/claim race.
    # Keep all older records, the IRX/Full dependency, and the relative order
    # of other jobs; insert ahead of the first unstarted job after IRX.
    assert all(t['status'] in ('done','held','cancelled','skipped','queued') for t in rows[i+1:])
    rows.insert(i+1,entry)

def service(m):
    d=Path(m['production_directory'])
    return ['systemd-run','--user','--wait','--unit='+m['unit'],'--working-directory='+str(ROOT),
            '--property=Type=exec','--property=RuntimeMaxSec=240','--property=MemoryMax=2G','--property=MemorySwapMax=0',
            '--property=Nice=19','--property=IOSchedulingClass=idle','--property=CPUQuota=100%',
            '--property=CPUAffinity=2','--property=UMask=0077','--property=TasksMax=32','--property=KillMode=control-group',
            '--property=TimeoutStopSec=12','--property=Restart=no','--property=StandardOutput=append:'+str(d/'service.log'),
            '--property=StandardError=append:'+str(d/'service.log'),'--setenv=HF_HUB_OFFLINE=1',
            '--setenv=TRANSFORMERS_OFFLINE=1','--setenv=PYTHONDONTWRITEBYTECODE=1','--setenv=CUDA_VISIBLE_DEVICES=',
            '--setenv=MMD_HSE_RULES_SHA256='+m['rules_receipt_sha256'],
            *['--setenv='+v+'=1' for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS')],
            *m['argv']]

def append():
    m=config()
    assert no_running(show(m['unit'])) and not Path(m['production_directory'],'complete.json').exists()
    z=importlib.util.spec_from_file_location('legacy_fifo',LEGACY)
    legacy=importlib.util.module_from_spec(z);z.loader.exec_module(legacy)
    assert Path(legacy.DEFAULT)==qroot
    argv=['/usr/bin/python3','-Bu',str(P/'hse_fifo.py'),'execute']
    spec=dict(id=HSE,directory=str(P/'hse-fifo'),cwd=str(ROOT),gpu=False,authorized=True,
              stages=[dict(name='gate',argv=argv,resume_argv=argv)],
              env=dict(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
    legacy.validate(spec)
    entry=dict(spec=spec,status='queued',stage=0,added=time.time())
    with legacy.state(qroot) as state:
        insert_after_irx(state,entry)
    write(P/'hse-queue-receipt.json',entry)
    print(json.dumps(entry,indent=2))

def execute():
    out=P/'hse.gate.json'; once=P/'hse.invoked'
    if out.exists():print(out.read_text(),flush=True);return
    try:
        with once.open('x') as f:f.write(str(time.time())+'\n')
    except FileExistsError:
        write(out,dict(status='INTERRUPTED_NO_RETRY'))
        return
    m=None; launched=False
    try:
        irx=next(t for t in read(qroot/'state.json')['tasks'] if t['spec']['id']==IRX)
        assert irx['status']=='done' and (P/'irx.gate.json').is_file()
        assert no_running(show(IUNIT)) and no_running(show(AUNIT)), 'another phase is still active'
        release()
        m=config()
        unit=m['unit']
        assert show(unit).get('LoadState')=='not-found'
        begun=time.time()
        launched=True
        rc=sp.run(service(m),timeout=260).returncode
        facts=show(unit)
        write(P/'hse.child.json',dict(unit=unit,exit_code=rc,begun=begun,ended=time.time(),unit_status_after=facts))
        assert rc==0 and no_running(facts)
        path=Path(m['production_directory'],'complete.json')
        c=read(path)
        assert path.stat().st_mtime>=begun and c['status']=='complete' and c['exit_code']==0
        assert c['crc_pass'] is True and c['images']==1000 and c['max_rows']<=100 and c['submitted'] is False
        assert c['resources']['cpu_core_seconds']<=120 and c['resources']['service_wall_seconds']<=240
        assert c['resources']['gpu_lock_seconds']==0
        assert c['resources']['memory_peak_bytes']<=2*2**30 and c['resources']['disk_bytes']<=int(.30*2**30)
        z=Path(c['zip_path']).resolve()
        assert z.is_relative_to(Path(m['production_directory']).resolve()) and z.name=='results.zip'
        assert z.stat().st_size>0 and len(c['zip_sha256'])==64 and int(c['zip_sha256'],16)>0
        write(out,dict(status='HSE_VERIFIED',receipt_sha256=sha(path),zip_sha256=c['zip_sha256']))
    except Exception as exc:
        unsafe=bool(launched and m is not None and not no_running(show(m['unit'])))
        write(out,dict(status='HSE_INCOMPLETE',reason=repr(exc),retry=False,suppress_unrelated=unsafe))
        if unsafe:raise RuntimeError('HSE process still owns resources; FIFO safety stop') from exc
    finally:print(out.read_text(),flush=True)

if __name__=='__main__':
    {'append':append,'execute':execute}[sys.argv[1]]()
