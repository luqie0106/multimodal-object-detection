"""Append both fully bound tasks in one transaction to the existing TX FIFO.

Never run before the IRX child source and organizer/engineering admission
manifest are actually prepared and rechecked. No legacy worker code changes.
"""
from pathlib import Path
import importlib.util, json, sys, time
from fifo_gate import P, I, F, IUNIT, FUNIT, ROOT, read, sha, write

qroot=ROOT/'runs/ops/training-queue'
existing=ROOT/'runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py'
spec=importlib.util.spec_from_file_location('legacy_fifo',existing)
legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
assert Path(legacy.DEFAULT)==qroot
irx_binding=read(P/'irx.admitted.json')
assert irx_binding['unit']==IUNIT and irx_binding['fixed_source']==str(I/'source/run.py')
assert irx_binding['source_sha256']==sha(I/'source/run.py')
assert irx_binding['ready_for_deferred_execution'] is True
assert irx_binding['rule_and_engineering_admission'] is True
assert sha(F/'src/train.py')=='ec4afca7d9f7ed1159aa26eff4f74ca219f897cf3174c8cd22ace3003e3d90f4'
assert (F/'src/full_entry.py').is_file() and not (F/'F').exists()

def service(k):
    d=I if k=='irx' else F
    name=IUNIT if k=='irx' else FUNIT
    path=d/('source/run.py' if k=='irx' else 'src/full_entry.py')
    memory='8G' if k=='irx' else '10G'
    wall='1920' if k=='irx' else '18600'
    priority='19' if k=='irx' else '10'
    cpus='2' if k=='irx' else '2-5'
    quota='100%' if k=='irx' else '400%'
    threads='1' if k=='irx' else '2'
    cmd=['systemd-run','--user','--wait','--unit='+name,
         '--working-directory='+str(ROOT),'--property=Type=exec',
         '--property=RuntimeMaxSec='+wall,'--property=MemoryMax='+memory,'--property=MemorySwapMax=0',
         '--property=Nice='+priority,'--property=IOSchedulingClass=idle','--property=CPUQuota='+quota,
         '--property=CPUAffinity='+cpus,'--property=UMask=0077','--property=TasksMax=70',
         '--property=KillMode=control-group','--property=TimeoutStopSec=20','--property=Restart=no',
         '--property=StandardOutput=append:'+str(d/'service.log'),'--property=StandardError=append:'+str(d/'service.log'),
         '--setenv=HF_HUB_OFFLINE=1','--setenv=TRANSFORMERS_OFFLINE=1','--setenv=PYTHONDONTWRITEBYTECODE=1',
         *['--setenv='+v+'='+threads for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS')],
         '/usr/bin/python3','-Bu',str(path)]
    return dict(path=str(d),argv=cmd)

keys=('irx','full')
records=[]
for key in keys:
    path=P/(key+'-fifo')
    argv=['/usr/bin/python3','-Bu',str(P/'fifo_gate.py'),key]
    unit='irx-realpair-hs-deferred-20261216a' if key=='irx' else 'rf2-full-after-irx-deferred-20261216a'
    job=dict(id=unit,directory=str(path),cwd=str(ROOT),gpu=False,authorized=True,
             stages=[dict(name='gate',argv=argv,resume_argv=argv)],
             env={'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
    legacy.validate(job)
    records.append(dict(spec=job,status='queued',stage=0,added=time.time()))
    write(P/(key+'.systemd.json'),service(key))
if len(sys.argv)==1:
    print(json.dumps(records,indent=2));sys.exit(0)
assert sys.argv[1:]==['--append']
with legacy.state(qroot) as state:
    # No pending tasks at the observed handoff. Refuse to reorder an unrelated
    # job or race worker claims; adjudicate a nonempty queue separately.
    assert state['paused'] is False and all(t['status'] in ('done','cancelled','skipped') for t in state['tasks'])
    assert not {r['spec']['id'] for r in records}&{t['spec']['id'] for t in state['tasks']}
    state['tasks']+=records
print(json.dumps(records,indent=2))
