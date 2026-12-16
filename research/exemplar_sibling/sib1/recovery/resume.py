"""Possible CPU-only entry repair. Requires explicit continuation authorization."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

ROOT=Path.cwd().resolve()
SRC=Path(__file__).resolve().parent
JOB=SRC.parent
OLD=ROOT/'runs/research/sib1-exemplar-sibling-20261216a'
ID='sib1-exemplar-sibling-20261216a-score-recovery'
UNIT='mmd-'+ID+'.service'
Q=ROOT/'runs/ops/training-queue'
ORIGINAL='d5925cd597b7e8707e3a3e33e316927060236a0a'
NATIVE='2cb3149cd0af873b48c814e419633d65361d5a970785a17ca213c38c62bf40c4'
SEAL='bcc3293187b50a2ffaeda33f082c851dd7ea058dc37885d2cb02cab13fb7a5c0'
LOG='679c72833c242584b9a792dabcec513692e70b249174b29c23ac254b733d86f0'
SERV='9be4d200b82b35d238c30548d578973be8864709095b317ec252bf9bd51dbd39'
CODE={'common.py':'91dd8388dc880a8aecffc340978ffd3d53de178817906ec260dd9e998288214a',
      'score.py':'5e36cb5fc9258fed2ce0a60982d604e67177a3434c9ae6e88c6e6b2972f043d6'}
ENV=dict(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
         MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')

def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):
    with p.open('x') as f:json.dump(d,f,indent=2,ensure_ascii=False); f.write('\n')

def source():
    assert JOB==ROOT/'runs/research'/ID
    x=read(SRC/'ready.json')
    assert x['owner_approval'].startswith('Sentinel_') and len(x['owner_approval'])>=30
    assert len(x['source'])==40 and sha(SRC/'resume.py')==x['runner_sha'] and x['original']==ORIGINAL
    assert sha(OLD/'service.json')==SERV and sha(OLD/'score.log')==LOG
    assert sha(OLD/'native.json')==NATIVE and sha(OLD/'seal.json')==SEAL and not (OLD/'score.json').exists()
    s=read(OLD/'service.json')
    assert s['decision']=='ENGINEERING_STOP' and s['unit']['ExecMainStatus']=='1'
    seal=read(OLD/'seal.json')
    assert seal['native_sha']==NATIVE and seal['source']==ORIGINAL and seal['no_annotations'] and seal['queries']=={'E':1366,'N':1366}
    return x

def material(install=False):
    for name,d in CODE.items():
        p=OLD/'source'/name
        assert sha(p)==d
        b=p.read_bytes()
        if name=='score.py':
            before=b"seal['requests_sha']"
            assert b.count(before)==1
            b=b.replace(before,b"seal['request_sha']")
        dest=SRC/name
        if install:
            with dest.open('xb') as f:f.write(b)
        assert dest.read_bytes()==b
    for name in ('native.json','seal.json','admission.json'):
        p=JOB/name
        if install:p.symlink_to(OLD/name)
        assert p.is_symlink() and p.resolve()==OLD/name

def append():
    x=source()
    assert not (JOB/'invoked').exists()
    material(install=True)
    spec=importlib.util.spec_from_file_location('original_fifo',ROOT/'runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py')
    fifo=importlib.util.module_from_spec(spec);spec.loader.exec_module(fifo)
    argv=['/usr/bin/python3','-Bu',str(SRC/'resume.py'),'execute']
    job=dict(id=ID,directory=str(JOB/'fifo'),cwd=str(ROOT),gpu=False,authorized=True,
             stages=[dict(name='score',argv=argv,resume_argv=argv)],env=ENV)
    fifo.validate(job)
    with fifo.state(Q) as q:
        by={t['spec']['id']:t for t in q['tasks']}
        assert not q['paused'] and by['sib1-exemplar-sibling-20261216a']['status']=='done' and ID not in by
        ahead=[(k,t['status']) for k,t in by.items() if t['status'] not in ('done','skipped','cancelled')]
        holds=sorted(q.get('task_holds',{}))
        q['tasks'].append(dict(spec=job,status='queued',stage=0,added=time.time()))
    write(JOB/'queue.json',dict(recovery=x,original_native=NATIVE,remaining_predecessors=ahead,holds_unchanged=holds,gpu=False))
    print('QUEUED_CPU_ONLY_SIB1_SCORE',ahead,flush=True)

def facts():
    fields=('SubState','Result','MainPID','ExecMainStatus','CPUUsageNSec','MemoryPeak','MemorySwapMax',
            'ExecMainStartTimestampMonotonic','ExecMainExitTimestampMonotonic','InvocationID')
    v=sp.check_output(['systemctl','--user','show',UNIT,*['-p'+k for k in fields]],text=True,timeout=6)
    return dict(x.split('=',1) for x in v.splitlines() if '=' in x)

def execute():
    if (JOB/'service.json').exists():return
    x=source(); material()
    with (JOB/'invoked').open('x') as f:f.write(x['source']+'\n')
    result=dict(original_source=ORIGINAL,recovery=x,original_native=NATIVE,decision='ENGINEERING_STOP',gpu_s=0)
    start=time.monotonic()
    cpu=min(os.sched_getaffinity(0))
    props=['Type=exec','RuntimeMaxSec=1780s','TimeoutStopSec=3s','MemoryMax=10G','MemorySwapMax=0',
           f'CPUAffinity={cpu}','CPUQuota=100%','Nice=19','IOSchedulingClass=idle','TasksMax=15',
           'UMask=0077','KillMode=control-group','LimitFSIZE=80M',
           f'StandardOutput=append:{JOB}/score.log',f'StandardError=append:{JOB}/score.log']
    cmd=['systemd-run','--user','--remain-after-exit',f'--unit={UNIT}',f'--working-directory={ROOT}',
         *['--property='+t for t in props],*['--setenv='+k+'='+v for k,v in dict(ENV,FROZEN_SHA=ORIGINAL).items()],
         str(ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'),'-Bu',str(SRC/'score.py')]
    try:
        p=sp.run(cmd,capture_output=True,text=True,timeout=10)
        result.update(output=p.stdout,stderr=p.stderr)
        assert p.returncode==0
        while True:
            a=facts()
            if a['MainPID']=='0' and a['SubState'] in {'exited','failed','dead'}:break
            if time.monotonic()-start>=1800:raise TimeoutError('CPU recovery elapsed cap')
            time.sleep(1)
        result['unit']=a
        assert a['Result']=='success' and a['ExecMainStatus']=='0' and a['MemorySwapMax']=='0'
        sc=read(JOB/'score.json')
        assert sc['decision'] in ('STOP_SIB1','PASS_SIB1_PROPOSAL_ONLY') and sc['source']==ORIGINAL and sha(OLD/'native.json')==NATIVE
        original=read(OLD/'service.json')['unit']
        total_cpu=(int(a['CPUUsageNSec'])+int(original['CPUUsageNSec']))/1e9
        old_fifo=read(OLD/'fifo/sib1.result.json')
        total_wall=time.monotonic()-start+old_fifo['finished']-old_fifo['started']
        disk=sum(p.stat().st_size for base in (OLD,JOB) for p in base.rglob('*') if p.is_file() and not p.is_symlink())
        assert total_cpu<=2520 and total_wall<=2280 and disk<2**30 and int(a['MemoryPeak'])<=10*2**30
        result.update(decision=sc['decision'],score_sha=sha(JOB/'score.json'),total_cpu_s=total_cpu,
            total_wall_s=total_wall, cumulative_new_disk_bytes=disk,original_gpu_s=read(OLD/'complete.json')['gpu_s'],
            no_new_gpu_forward=True,terminal_verified=True)
    except Exception as exc:
        result['error']=repr(exc)
        if isinstance(exc,TimeoutError):
            sp.run(['systemctl','--user','stop',UNIT],timeout=8,check=True)
            assert facts()['MainPID']=='0'
    result['wrapper_s']=time.monotonic()-start
    result['holds_after']=sorted(read(Q/'state.json').get('task_holds',{}))
    write(JOB/'service.json',result)
    print('CPU RECOVERY',result['decision'],flush=True)

if __name__=='__main__':
    {'append':append,'execute':execute}[sys.argv[1]]()
