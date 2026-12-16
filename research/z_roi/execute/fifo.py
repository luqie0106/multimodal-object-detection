"""Use the existing FIFO for one approved experiment. Never modify its holds."""
import importlib.util
import os
import subprocess
import sys
import time

from common import ROOT,SRC,JOB,APPROVAL,ID,ORIGINAL_ID,PROTOCOL,read,write,sha

SCRIPT=ROOT/'runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py'
QUEUE=ROOT/'runs/ops/training-queue'
UNIT='mmd-'+ID+'.service'
PROD_PREFIX='e-side-realhs-20261216'
PRIOR=('e-side-realhs-20261216a','sib0-exemplar-sibling-20261216a',ORIGINAL_ID)
HOLDS={'ecdet-dense-a700-20261216a','rf2-full-after-irx-deferred-20261216a'}
TERMINAL={'done','skipped','cancelled'}


def ready():
    q=read(SRC/'ready.json')
    assert q['approval']==APPROVAL and q['protocol']==PROTOCOL and len(q['source'])==40
    assert set(q['files_sha256'])=={'common.py','fifo.py','run.py','forward.py','score.py'}
    assert all(sha(SRC/n)==h for n,h in q['files_sha256'].items())
    assert JOB==ROOT/'runs/research'/ID
    return q


def before(s,pos,finished):
    assert not s['paused'] and HOLDS<=s['task_holds'].keys()
    assert all(t['status']=='cancelled' and t['stage']==0 and not t.get('pid')
               for t in s['tasks'] if t['spec']['id'] in HOLDS)
    ids={t['spec']['id']:(i,t['status']) for i,t in enumerate(s['tasks'])}
    earlier={t['spec']['id']:t['status'] for i,t in enumerate(s['tasks'][:pos])}
    assert all(x in earlier for x in PRIOR)
    assert any(x.startswith(PROD_PREFIX) and x!=PRIOR[0] for x in ids), 'approved E-SIDE recovery not registered'
    assert all(i<pos for x,(i,_) in ids.items() if x.startswith(PROD_PREFIX))
    assert all(v in TERMINAL for v in earlier.values()) if finished else all(
        v in TERMINAL|{'running','queued'} for v in earlier.values())
    return {x:v for x,v in earlier.items() if x.startswith(PROD_PREFIX) or x in PRIOR}


def append():
    q=ready()
    spec=importlib.util.spec_from_file_location("original_fifo",SCRIPT)
    fifo=importlib.util.module_from_spec(spec); spec.loader.exec_module(fifo)
    assert str(QUEUE)==fifo.DEFAULT
    argv=['/usr/bin/python3','-Bu',str(SRC/'fifo.py'),'execute']
    task=dict(id=ID,directory=str(JOB/'fifo'),cwd=str(ROOT),gpu=False,authorized=True,
              stages=[dict(name='z_roi_b700',argv=argv,resume_argv=argv)],
              env=dict(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
    fifo.validate(task)
    with fifo.state(QUEUE) as state:
        assert all(t['spec']['id']!=ID for t in state['tasks'])
        previous=before(state,len(state['tasks']),False)
        receipt=dict(id=ID,source=q['source'],approval=APPROVAL,ahead=previous,holds=sorted(HOLDS),spec=task)
        write(JOB/'queue.json',receipt)
        state['tasks'].append(dict(spec=task,status='queued',stage=0,added=time.time()))
    print('QUEUE_APPEND',previous,flush=True)


def execute():
    q=ready()
    if (JOB/'service.json').is_file():
        print('PRESERVED_TERMINAL_RECEIPT',flush=True);return
    note=dict(source=q['source'],approval=APPROVAL,unit=UNIT,started=time.time(),no_retries=True)
    try:
        with (JOB/'dispatch.marker').open('x') as f:f.write(q['source']+'\n')
        state=read(QUEUE/'state.json')
        pos=next(i for i,t in enumerate(state['tasks']) if t['spec']['id']==ID and t['status']=='running')
        assert 'MMD_GPU_LOCK_FD' not in os.environ
        note['prior_terminal']=before(state,pos,True)
        occupied=subprocess.check_output(['systemctl','--user','list-units','--type=service','--state=running,activating',
                                          '--no-legend','--no-pager'],text=True,timeout=5)
        assert not any(t.split()[0].startswith('mmd-') and t.split()[0]!='mmd-training-queue.service'
                       for t in occupied.splitlines() if t.strip()), 'untracked workspace incumbent'
        cores=sorted(os.sched_getaffinity(0))[:2]
        log=JOB/'service.log'
        prop=['Type=exec','RuntimeMaxSec=1788s','TimeoutStopSec=2s','CPUAccounting=yes',
              'MemoryAccounting=yes','MemoryMax=8G','MemorySwapMax=0','Nice=19','IOSchedulingClass=idle',
              'CPUQuota=200%','CPUAffinity='+','.join(map(str,cores)),'UMask=0077','TasksMax=18',
              'KillMode=control-group','LimitFSIZE=1000M','Restart=no',
              'StandardOutput=append:'+str(log),'StandardError=append:'+str(log)]
        cmd=['systemd-run','--user','--wait','--unit='+UNIT,'--working-directory='+str(ROOT),
             *['--property='+p for p in prop],
             '--setenv=CUDA_VISIBLE_DEVICES=','--setenv=PYTHONDONTWRITEBYTECODE=1',
             '--setenv=OMP_NUM_THREADS=1','--setenv=OPENBLAS_NUM_THREADS=1',
             '--setenv=HF_HUB_OFFLINE=1','--setenv=TRANSFORMERS_OFFLINE=1',
             '/usr/bin/python3','-Bu',str(SRC/'run.py')]
        note['argv']=cmd
        p=subprocess.run(cmd,text=True,capture_output=True,timeout=1800)
        note.update(service_exit=p.returncode,stdout=p.stdout,stderr=p.stderr)
        r=read(JOB/'complete.json')
        assert r['source']==q['source'] and r['process_exit_code']==p.returncode
        note.update(outcome=r['outcome'],decision=r['decision'],hash=sha(JOB/'complete.json'))
    except Exception as e:
        note.update(outcome='ENGINEERING_STOP',error=repr(e))
    finally:
        active=subprocess.run(['systemctl','--user','is-active',UNIT],text=True,capture_output=True,timeout=5)
        assert active.stdout.strip() not in ('activating','active','deactivating'), 'working unit not terminal'
        note['finished']=time.time()
        write(JOB/'service.json',note)
        print('TERMINAL',note['outcome'],flush=True)


if __name__=='__main__': {'append':append,'execute':execute}[sys.argv[1]]()
