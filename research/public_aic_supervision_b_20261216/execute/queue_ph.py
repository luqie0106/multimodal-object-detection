"""Existing FIFO only: enqueue after root releases a complete safe window."""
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
ID='p-hard-20261216a-unified-resume'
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
AUTH='Sentinel_877be9ea2f28819188a9539d853c20e3'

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

def safety(state,self_running=False,release=None):
    if release is None: release=read(JOB/'release.json')
    assert not state['paused']
    rows={t['spec']['id']:t for t in state['tasks']}
    assert K in rows and rows[K]['status']=='done'
    assert all(i in rows and rows[i]['status']=='done' for i in (FIRST_ID,PREV_ID))
    assert PROD<=set(rows)
    k=rows[K]
    item=Path(k['spec']['directory'])/(k['spec']['stages'][-1]['name']+'.result.json')
    assert read(item)['exit_code']==0 and sha(item)==release['k_fifo_receipt_sha']
    # A night hold release / production insertion wins even if it arrived one tick
    # after P-hard was appended. Never write, reorder, or restore the hold map.
    assert all(i not in rows or rows[i]['status'] in TERMINAL for i in (RF,DENSE))
    if self_running:
        assert rows[ID]['status']=='running'
        assert all(t['status'] in TERMINAL for i,t in rows.items() if i!=ID)
    else:
        assert ID not in rows
        assert all(t['status'] in TERMINAL or (i in PROD and t['status'] in ('queued','running'))
                   for i,t in rows.items())
    assert time.time()+600<=release['safe_until_epoch_s']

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
        state['tasks'].append(row)
    archive(JOB/'queue.json',dict(approval=AUTH,inherited_holds=flags,row=row))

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
