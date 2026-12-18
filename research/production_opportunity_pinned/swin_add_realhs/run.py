"""Owner-approved three independent queued RealHS services; no retry or submission."""
import fcntl
import importlib.util
import os
from pathlib import Path
import shutil
import signal
import subprocess as sp
import sys
import time
import traceback
from zipfile import ZipFile

from sealed import ROOT,RUN,SOURCE,ID,ARM,ARMS,IDS,APPROVAL,DESIGN,LIM,GROUP,ANCHOR,G,bank,task_path,check,sha,read,atomic,RETRY,FIRST,FIRST_SHA,DEBIT

Q=ROOT/'runs/ops/training-queue'
F=ROOT/'runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
HOST=ROOT/'runs/ops/recovery-memory-v1-20261218a/admission.py'
UNIT='mmd-'+ID+'.service'
CPU=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
NET=ROOT/'.r45-envs/ltdetr/bin/python'
SAM=ROOT/'.sam-envs/g1-411f0f1/venv/bin/python'
M=time.monotonic


def module(p,name):
    spec=importlib.util.spec_from_file_location(name,p)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def ready():
    p=read(SOURCE/'ready.json')
    assert len(p['source'])==40 and all(sha(SOURCE/k)==v for k,v in p['files'].items())
    return p


def make_spec():
    p=ready()
    spec=dict(id=ID,directory=str(RUN/'fifo'),cwd=str(ROOT),gpu=False,authorized=True,
              terminal_receipt=str(RUN/'complete.json'),
              stages=[dict(name='swin_fixed_'+ARM.lower(),argv=['/usr/bin/python3','-Bu',str(SOURCE/'run.py'),'dispatch'])],
              env=dict(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
    m=module(F,'queue_spec')
    assert m.DEFAULT==str(Q)
    m.validate(spec)
    atomic(RUN/'fifo-spec.json',spec)


def precedents():
    i=['L','B','LB'].index(ARM)
    q=read(Q/'state.json')['tasks']
    lookup={r['spec']['id']:(j,r) for j,r in enumerate(q)}
    our,active=lookup[ID]
    assert [t['spec']['id'] for t in q if t['status']=='running']==[ID]
    assert active['spec']==read(RUN/'fifo-spec.json')
    tally={k:0 for k in GROUP}; proof={}
    if RETRY:
        for a in FIRST:
            j,t=lookup[FIRST[a]]
            assert j<our and t['status']=='done'
            nm=ROOT/'runs/production'/FIRST[a]
            d=read(check(nm/'complete.json',FIRST_SHA[a]))
            assert d['outcome']=='ENGINEERING_STOP' and d['accounting_complete'] and not d['stages']
            assert d['gpu_lock_seconds']==0 and d['wall_seconds']<=DEBIT['wall_s']
            assert d['cpu_core_seconds']<=DEBIT['cpu_s'] and d['disk_bytes']<=DEBIT['disk']
            assert not (nm/'native/report.json').exists(), 'never re-export a valid bank'
            proof['first_'+a]=FIRST_SHA[a]
        for k in GROUP:tally[k]+=3*DEBIT[k]
    history=['L','B','LB'][:i]
    for a in history:
        j,r=lookup[IDS[a]]
        assert j<our and r['status'] in ('done','failed'), ('earlier requested arm not terminal',a,r['status'])
        p=task_path(a)/'complete.json'
        data=read(p)
        assert data['approval']==APPROVAL and data['source']==ready()['source'] and data['arm']==a
        assert data['accounting_complete'] and data['outcome'] in ('COMPLETE','ENGINEERING_STOP')
        assert all(data[k]>=0 for k in ('cpu_core_seconds','gpu_lock_seconds','wall_seconds','disk_bytes'))
        for k,u in [('gpu_total_s','gpu_lock_seconds'),('cpu_s','cpu_core_seconds'),('wall_s','wall_seconds'),('disk','disk_bytes')]:
            tally[k]+=data[u]
        proof[a]=sha(p)
    assert all(tally[k]+LIM[k]<=GROUP[k]+1e-6 for k in GROUP), 'not enough cumulative authorized budget'
    return proof,tally


def dispatch():
    p=ready()
    note=dict(arm=ARM,source=p['source'],unit=UNIT,started=time.time())
    submitted=False
    try:
        with (RUN/'invoked').open('x') as file:file.write(p['source']+'\n')
        assert 'MMD_GPU_LOCK_FD' not in os.environ
        pre,tally=precedents()
        atomic(RUN/'predecessor.json',dict(previous=pre,aggregate_prior=tally,limits=GROUP))
        cols=sorted(os.sched_getaffinity(0))[:2]
        props=['Type=exec','RuntimeMaxSec='+str(LIM['wall_s']-2),'TimeoutStopSec=3s','MemoryAccounting=yes',
               'MemoryMax=9G','MemorySwapMax=0','CPUQuota=200%','CPUAffinity='+','.join(map(str,cols)),
               'Nice=19','IOSchedulingClass=idle','UMask=0077','TasksMax=20','KillMode=control-group',
               'OOMPolicy=kill','Restart=no','LimitFSIZE='+str(LIM['disk']),
               'StandardOutput=append:'+str(RUN/'service.log'),'StandardError=append:'+str(RUN/'service.log')]
        args=['systemd-run','--user','--wait','--unit='+UNIT,'--working-directory='+str(ROOT),
              *['--property='+x for x in props],'--setenv=CUDA_VISIBLE_DEVICES=','--setenv=PYTHONDONTWRITEBYTECODE=1',
              '--setenv=HF_HUB_OFFLINE=1','--setenv=TRANSFORMERS_OFFLINE=1',
              '/usr/bin/python3','-Bu',str(SOURCE/'run.py'),'service']
        submitted=True
        out=sp.run(args,text=True,capture_output=True,timeout=LIM['wall_s']+2)
        note.update(service_exit=out.returncode,stdout=out.stdout,stderr=out.stderr)
        z=read(RUN/'complete.json')
        assert z['source']==p['source'] and z['exit_code']==out.returncode
        note.update(outcome=z['outcome'],complete_sha=sha(RUN/'complete.json'))
    except BaseException as e:
        note.update(outcome='ENGINEERING_STOP',error=repr(e))
        if not (RUN/'complete.json').exists():
            brief=dict(source=p['source'],approval=APPROVAL,arm=ARM,exit_code=1,outcome='ENGINEERING_STOP',
                       error=repr(e),accounting_complete=not submitted,no_auto_submit=True)
            if not submitted:
                brief.update(cpu_core_seconds=time.process_time(),gpu_lock_seconds=0,wall_seconds=time.time()-note['started'],
                             disk_bytes=sum(x.stat().st_size for x in RUN.rglob('*') if x.is_file()))
            atomic(RUN/'complete.json',brief)
    finally:
        r=sp.run(['systemctl','--user','is-active',UNIT],capture_output=True,text=True,timeout=5)
        assert r.stdout.strip() not in ('active','activating','deactivating')
        note['ended']=time.time()
        atomic(RUN/'service.json',note)
        print('TERMINAL',ARM,note['outcome'],flush=True)
    # The FIFO acknowledges an accounted terminal receipt after clean release.
    # The actual independent service/receipt still records an engineering exit 1.
    # Unknown resource accounting is a real FIFO failure and may not be skipped.
    z=read(RUN/'complete.json')
    raise SystemExit(int(not z['accounting_complete']))


def service():
    p=ready()
    with (RUN/'attempt').open('x') as f:f.write(p['source']+'\n')
    t0=M();outcome='ENGINEERING_STOP';error=None;stages={};locks={};part=None
    cg=Path('/sys/fs/cgroup')/next(x[3:].lstrip('/') for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
    def cpu():return int(dict(x.split() for x in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
    def disk():return sum(max(k.stat().st_size,k.stat().st_blocks*512) for k in RUN.rglob('*') if k.is_file() and not k.is_symlink())
    c0=cpu()
    def guard():
        assert M()-t0<LIM['wall_s']-5,'wall cap'
        assert cpu()-c0<LIM['cpu_s']-5,'CPU cap'
        assert disk()<LIM['disk'],'disk cap'
    def child(name,py,file,mode,fd=None,deadline=None):
        begin=M();bc=cpu();proc=None
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='0' if fd is not None else '',PYTHONPATH=str(ROOT),
                 NUMBA_CACHE_DIR=str(RUN/'cache'),HF_HUB_DISABLE_TELEMETRY='1',PYTHONNOUSERSITE='1')
        for k in ('MKL','OMP','OPENBLAS','NUMEXPR','NUMBA'):env[k+'_NUM_THREADS']='1'
        if fd is not None:
            env.update(MMD_GPU_LOCK_FD=str(fd),K_SAM_DEADLINE=str(deadline),K_STAGE_DEADLINE=str(deadline))
        args=[str(py),'-Bu',str(SOURCE/file),mode]
        if fd is None:args=['taskset','-c',str(min(os.sched_getaffinity(0))),*args]
        try:
            guard()
            with (RUN/(name+'.log')).open('xb') as fh:
                proc=sp.Popen(args,cwd=ROOT,env=env,stdout=fh,stderr=sp.STDOUT,start_new_session=True,
                              pass_fds=(fd,) if fd is not None else ())
                try:
                    while proc.poll() is None:
                        guard()
                        if deadline is not None and M()>deadline-3:raise TimeoutError(name+' GPU lock cap')
                        time.sleep(.35)
                finally:
                    if proc.poll() is None:
                        os.killpg(proc.pid,signal.SIGTERM)
                        try:proc.wait(.65)
                        except sp.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait(1)
            assert proc.returncode==0,(name,'child exit',proc.returncode)
        finally:
            stages[name]=dict(exit=proc.returncode if proc else None,cpu_s=cpu()-bc,wall_s=M()-begin)
            # Same small mutable progress filename, only one service writes.
            atomic(RUN/'stages.json',stages)
    def gpu(name,py,file,mode,cap):
        with LOCK.open('r+b') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            begin=M()
            try:
                m=sp.check_output(['nvidia-smi','--id=0','--query-gpu=name,memory.free','--format=csv,noheader,nounits'],
                                  text=True,timeout=5)
                assert '5050' in m
                minimum=7.35 if name=='native' and ARM=='B' else (3.5 if name=='native' else 4.6)
                assert float(m.strip().rsplit(',',1)[1])*2**20 >= minimum*G,'free CUDA reservation'
                apps=sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,timeout=5)
                assert not apps.strip(),'GPU incumbent'
                child(name,py,file,mode,fd=f.fileno(),deadline=begin+cap)
            finally:
                locks[name]=M()-begin
                fcntl.flock(f,fcntl.LOCK_UN)
        assert locks[name]<=cap and sum(locks.values())<=LIM['gpu_total_s']
    def stop(sig,_):raise InterruptedError(sig)
    signal.signal(signal.SIGTERM,stop)
    try:
        assert os.environ['CUDA_VISIBLE_DEVICES']=='' and 'MMD_GPU_LOCK_FD' not in os.environ
        assert int((cg/'memory.max').read_text())==LIM['memory'] and int((cg/'memory.swap.max').read_text())==0
        assert shutil.disk_usage(RUN).free>=LIM['disk']+512*2**20
        assert sp.check_output(['loginctl','show-user',str(os.getuid()),'-p','Linger','--value'],text=True).strip()=='yes'
        host=module(check(HOST,'8eb2ff11951dd32dc4b09abfd09b5bae6a08848889b02f65f8711ec4a9d34042'),'frozen_host_admission')
        observed=[]
        try:
            host.await_low_pressure(receipt=observed.append,check=guard,timeout=15,memory_limit=LIM['memory'],
                                    minimum_memory=int(7.5*G),minimum_available=9*G,swap_limit=0,requested_swap=0)
        finally:
            atomic(RUN/'host-admission.json',observed)
        if ARM=='LB':
            for a in ARMS:bank(a)
        child('anchor_txt',SAM,'geometry.py','anchor')
        child('anchor_s0',CPU,'fusion.py','anchor')
        child('cache_donors',SAM,'geometry.py','donors')
        if ARM in ('L','B'):
            child('native_preflight',Path('/usr/bin/python3'),'native.py','preflight')
            atomic(RUN/'pre-gpu-seal.json',dict(anchor_sha=sha(RUN/'anchor.json'),native_sha=sha(RUN/'native-preflight.json')))
            gpu('native',NET,'native.py','export',LIM['det_gpu_s'])
        child('fusion',CPU,'fusion.py','treatment')
        gpu('sam',SAM,'geometry.py','sam',min(LIM['sam_gpu_s'],LIM['gpu_total_s']-sum(locks.values())))
        child('emit_and_validate',SAM,'geometry.py','emit')
        k=read(RUN/'package.json');z=RUN/'delivery/results.zip'
        assert k['zip_sha256']==sha(z) and k['images']==1000 and k['classes']==12 and k['max_rows']<=100
        assert k['crc_pass'] and not k['submitted'] and k['changed_final_images']>0
        assert len(list((RUN/'delivery').iterdir()))==1
        with ZipFile(z) as a:assert len(a.namelist())==1000 and a.testzip() is None
        assert sha(ROOT/read(SOURCE/'inputs.json')['zip_hs'])==ANCHOR
        guard()
        part=k;outcome='COMPLETE'
    except BaseException as e:
        error=repr(e);traceback.print_exc()
    finally:
        names=('anchor.json','anchor_fusion.json','native-preflight.json','native-admission.json','native/report.json',
               'native/native-source.jsonl.gz','native/candidates.json.gz','fusion.json','swin_s0.json.gz',
               'sam_admission.json','sam.json','donors.json','package.json','delivery/results.zip')
        sums={k:sha(RUN/k) for k in names if (RUN/k).is_file()}
        if outcome=='COMPLETE':
            try:guard()
            except AssertionError as e:outcome='ENGINEERING_STOP';part=None;error=repr(e)
        atomic(RUN/'complete.json',dict(arm=ARM,approval=APPROVAL,design=DESIGN,source=p['source'],outcome=outcome,
               error=error,exit_code=int(outcome!='COMPLETE'),limits=LIM,stages=stages,package=part,
               accounting_complete=True,cpu_core_seconds=cpu()-c0,wall_seconds=M()-t0,gpu_seconds_per_phase=locks,
               gpu_lock_seconds=sum(locks.values()),memory_peak=int((cg/'memory.peak').read_text()),swap_max=0,
               disk_bytes=disk(),no_auto_submit=True,assets=sums))
    raise SystemExit(int(outcome!='COMPLETE'))


if __name__=='__main__':
    {'spec':make_spec,'dispatch':dispatch,'service':service}[sys.argv[1]]()
