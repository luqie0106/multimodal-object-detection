"""Existing FIFO only: enqueue after root releases a complete safe window."""
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path.cwd().resolve()
SRC=Path(__file__).resolve().parent
JOB=SRC.parent
ID='p-hard-20261216a-night-guard'
GUARD_STOP_ID='p-hard-20261216a-unified-resume'
GUARD_STOP_SHA='f2a71578e65640589f32c6446840042ed7bbe7d285e3855047653e1074759929'
HIF='hif-depth-20261216a'
GPU_LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
PREV_ID='p-hard-20261216a-pickle-resume'
PREV_SHA='6368fca75856e29b530384ffb5fbfdf5081c0b203dbcabf6402a58f9975327b2'
PROD={'fc26-legacy-realhs-20261216a','c4-age-realhs-20261216a'}
FIRST_ID='p-hard-20261216a'
FIRST_SHA='5fb5faad3ac9dca80272fb12a2e52e8da851b1ad25dec9dda519cd62ae65bdcf'
UNIT='mmd-'+ID+'.service'
QUEUE=ROOT/'runs/ops/training-queue'
L=ROOT/'runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py'
K='k-ecdet1400-realhs-20261216a-receipt-resume'
RF='rf2-full-after-irx-deferred-20261216a'
DENSE='ecdet-dense-a700-20261216a'
TERMINAL={'done','cancelled','skipped'}
AUTH='Sentinel_d343d9fcfd84819186fa73147e004ff1'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text())
def archive(p,x):
    with p.with_suffix('.tmp').open('x') as f:
        json.dump(x,f,ensure_ascii=False,allow_nan=False,indent=2)
        f.write('\n')
    p.with_suffix('.tmp').rename(p)

def ready():
    assert JOB==ROOT/'runs/research'/ID
    data=read(SRC/'ready.json')
    assert data['owner_approval']==AUTH and data['state']=='PREPARED_NOT_QUEUED'
    assert data['prior_attempt_receipts']==[FIRST_SHA,PREV_SHA]
    assert data['guard_stop_sha']==GUARD_STOP_SHA
    assert sha(ROOT/'runs/research'/GUARD_STOP_ID/'service.json')==GUARD_STOP_SHA
    assert sha(ROOT/'runs/research'/FIRST_ID/'complete.json')==FIRST_SHA
    assert sha(ROOT/'runs/research'/PREV_ID/'complete.json')==PREV_SHA
    assert data['amendment']=='bdbee9170a638f7266a031392b5f0428fbf59fc5'
    assert all(sha(SRC/n)==v for n,v in data['files'].items())
    return data

def active():
    cmd=['systemctl','--user','list-units','--type=service','--state=running,activating','--no-legend','--no-pager']
    return [p.split()[0] for p in subprocess.check_output(cmd,text=True,timeout=5).splitlines()
            if p.strip().startswith('mmd-') and p.split()[0]!='mmd-training-queue.service']

def idle():
    assert not active(), 'existing MMD service active'
    cmd=['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']
    assert not subprocess.check_output(cmd,text=True,timeout=5).strip(), 'another CUDA job is active'

def ordered_guard(tasks, *, ident=ID, expected_pid=None, expected_spec=None):
    ids=[t['spec']['id'] for t in tasks]
    assert len(set(ids))==len(ids), 'duplicate task identity'
    if expected_pid is None:
        assert ident not in ids, 'target is already in FIFO'
        assert all(t['status'] in TERMINAL for t in tasks), 'an earlier task is not terminal'
        return
    assert ident in ids, 'target is missing from active FIFO'
    i=ids.index(ident)
    own=tasks[i]
    assert own['status']=='running' and own.get('pid')==expected_pid, 'current task state/PID mismatch'
    if expected_spec is not None:
        assert own['spec']==expected_spec, 'current task launch identity mismatch'
    assert all(t['status'] in TERMINAL for t in tasks[:i]), 'an earlier task is not terminal'
    assert sum(t['status']=='running' for t in tasks)==1, 'another FIFO task is running'
    assert all(t['status'] in TERMINAL|{'queued'} for t in tasks[i+1:]), 'a successor state is unsafe'
    if DENSE in ids: assert i<ids.index(DENSE), 'Dense must follow P-hard'
    if RF in ids:
        assert DENSE in ids and i<ids.index(DENSE)<ids.index(RF), 'RF must follow Dense and P-hard'


def gpu_lock_free(path=GPU_LOCK):
    # Probe the same existing lock as run.lock_run; never replace/create it or
    # hold it while waiting for the child. The child reacquires before GPU work.
    with path.open('r+b') as f:
        try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as e: raise RuntimeError('shared GPU lock is held') from e


def safety(state,self_running=False,release=None):
    if release is None: release=read(JOB/'release.json')
    assert not state['paused'], 'original FIFO paused'
    rows={t['spec']['id']:t for t in state['tasks']}
    assert all(i in rows and rows[i]['status']=='done' for i in ({K,FIRST_ID,PREV_ID,GUARD_STOP_ID,HIF}|PROD)), 'approved predecessor terminal records missing'
    k=rows[K]
    item=Path(k['spec']['directory'])/(k['spec']['stages'][-1]['name']+'.result.json')
    assert read(item)['exit_code']==0 and sha(item)==release['k_fifo_receipt_sha'], 'K receipt mismatch'
    if self_running:
        expected=read(JOB/'queue.json')['row']['spec']
        ordered_guard(state['tasks'],expected_pid=os.getpid(),expected_spec=expected)
    else:
        ordered_guard(state['tasks'])
        assert DENSE not in rows and RF not in rows, 'long trains must be registered after this task'
    assert time.time()+600<=release['safe_until_epoch_s'], 'night authorization window expired'

def append(k_fifo_receipt_sha,safe_until_epoch_s):
    ready()
    assert sys.executable=='/usr/bin/python3'
    assert not (JOB/'invoked').exists() and not (JOB/'release.json').exists()
    assert len(k_fifo_receipt_sha)==64 and int(k_fifo_receipt_sha,16)>0
    release=dict(k_fifo_receipt_sha=k_fifo_receipt_sha,
                 safe_until_epoch_s=float(safe_until_epoch_s),released_at=time.time())
    spec0=importlib.util.spec_from_file_location('original_fifo',L)
    mod=importlib.util.module_from_spec(spec0)
    spec0.loader.exec_module(mod)
    assert Path(mod.DEFAULT)==QUEUE
    argv=['/usr/bin/python3','-Bu',str(SRC/'queue_ph.py'),'execute']
    spec=dict(id=ID,directory=str(JOB/'fifo'),cwd=str(ROOT),gpu=False,authorized=True,
              stages=[dict(name='p_hard',argv=argv,resume_argv=argv)],
              env=dict(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'))
    mod.validate(spec)
    row=dict(spec=spec,status='queued',added=time.time(),stage=0)
    with mod.state(QUEUE) as state:
        safety(state,release=release)
        archive(JOB/'release.json',release)
        flags=sorted(state.get('task_holds',{}))
        archive(JOB/'queue.json',dict(approval=AUTH,inherited_holds=flags,row=row))
        state['tasks'].append(row)

def affinity():
    found={}
    for k in sorted(os.sched_getaffinity(0)):
        d=Path(f'/sys/devices/system/cpu/cpu{k}/topology')
        key=((d/'physical_package_id').read_text(),(d/'core_id').read_text())
        found.setdefault(key,k)
    assert len(found)>=2
    return ','.join(map(str,list(found.values())[:2]))

def execute():
    if (JOB/'invoked').exists() or (JOB/'service.json').exists():
        print('NO_REPEAT',flush=True)
        return
    (JOB/'invoked').touch(exist_ok=False)
    receipt=dict(status='BLOCKED_OR_ENGINEERING_STOP',started=time.time(),retries=0)
    launched=False
    try:
        proof=ready()
        idle()
        safety(read(QUEUE/'state.json'),self_running=True)
        gpu_lock_free()
        log=JOB/'service.log'
        props={'Type':'exec','RuntimeMaxSec':'564s','TimeoutStopSec':'2s','MemoryMax':'7G',
               'MemorySwapMax':'0','Nice':'19','IOSchedulingClass':'idle','CPUQuota':'200%',
               'CPUAccounting':'yes','MemoryAccounting':'yes','CPUAffinity':affinity(),
               'UMask':'0077','TasksMax':'40','KillMode':'control-group','Restart':'no',
               'StandardOutput':'append:'+str(log),'StandardError':'append:'+str(log)}
        cmd=['systemd-run','--user','--wait','--unit='+UNIT,'--working-directory='+str(ROOT),
             *['--property='+k+'='+v for k,v in props.items()],
             '--setenv=HF_HUB_OFFLINE=1','--setenv=TRANSFORMERS_OFFLINE=1',
             '--setenv=PYTHONDONTWRITEBYTECODE=1','/usr/bin/python3','-Bu',str(SRC/'run.py')]
        receipt.update(unit=UNIT,source=proof['source'],command=cmd)
        launched=True
        out=subprocess.run(cmd,capture_output=True,text=True,timeout=603)
        receipt.update(service_exit_code=out.returncode,stdout=out.stdout,stderr=out.stderr)
        result=read(JOB/'complete.json')
        assert out.returncode==result['process_exit_code']
        receipt.update(status=result['status'],decision=result['decision'],receipt_sha=sha(JOB/'complete.json'))
    except Exception as e:
        receipt['error']=repr(e)
        import traceback
        receipt['traceback']=traceback.format_exc()
    finally:
        if launched and UNIT in active():
            subprocess.run(['systemctl','--user','stop',UNIT],timeout=5,check=False)
        receipt['ended']=time.time()
        archive(JOB/'service.json',receipt)
        print(receipt['status'],receipt.get('decision'),flush=True)
    # An independently registered hold/future job must not pause the shared queue
    # on scientific STOP or an already preserved one-shot engineering failure.

if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='append':
        append(sys.argv[2],sys.argv[3])
    else:
        assert sys.argv[1:]==['execute']
        execute()
