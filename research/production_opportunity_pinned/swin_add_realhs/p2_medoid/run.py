"""One owner-approved queued RealHS P2 MEDOID. No retry or online submission."""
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

from sealed import (ROOT,RUN,SOURCE,ID,ARM,APPROVAL,DESIGN,LIM,G,LB_HASHES,LB,LEFT,
                    BASE_ZIP,check,sha,read,atomic,ORIGINAL_ID,R1_ID,R1,R1_PINS,R1_SOURCE,R2_ID,R2,R2_PINS,R2_SOURCE)
from order_admission import authority, validate_order, running_state, R16, R16_COMPLETED, R16_SYSTEMD
from resume_json import prior_receipts

Q=ROOT/'runs/ops/training-queue'
F=ROOT/'runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
HOST=ROOT/'runs/ops/recovery-memory-v1-20261218a/admission.py'
UNIT='mmd-'+ID+'.service'
CPU=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
SAM=ROOT/'.sam-envs/g1-411f0f1/venv/bin/python'
M=time.monotonic
# R2 booked the previous cumulative attempts exactly once: 328.036489703
# CPU s, 338.0012514591217 wall s, no GPU, 6,383,746 bytes. Round up
# to include this fix/fixture: do not add either earlier attempt all over again.
PREPARATION_DEBIT=dict(cpu_s=330.,wall_s=340.,disk_bytes=7<<20)
DISK_REMAINING=LIM['disk']-PREPARATION_DEBIT['disk_bytes']


def module(p,name):
    spec=importlib.util.spec_from_file_location(name,p)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def ready():
    p=read(SOURCE/'ready.json')
    assert len(p['source'])==40 and all(sha(SOURCE/k)==v for k,v in p['files'].items())
    return p


def ticket_at(h):
    return authority(read(check(RUN/'owner-recovery-authority.json',h)),R2_PINS['complete.json'])


def trusted_spec(h,ticket):
    return dict(id=ID,directory=str(RUN/'fifo'),cwd=str(ROOT),gpu=False,authorized=True,
              authorization=ticket['new_owner_approval'],terminal_receipt=str(RUN/'complete.json'),
              stages=[dict(name='p2_medoid_lb_realhs_e7_order_retry',
                       argv=['/usr/bin/python3','-Bu',str(SOURCE/'run.py'),'dispatch',h])],
              env=dict(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))


def make_spec(h):
    ready()
    if (RUN/'invoked').exists() or (RUN/'fifo-spec.json').exists():
        raise ValueError('new isolated attempt/spec already claimed')
    spec=trusted_spec(h,ticket_at(h))
    m=module(F,'queue_spec')
    assert m.DEFAULT==str(Q)
    m.validate(spec)
    atomic(RUN/'fifo-spec.json',spec)


def verify_failed_dispatch():
    for n,z in R2_PINS.items():check(R2/n,z)
    p=read(R2/'complete.json');ss=read(R2/'service.json')
    if (p['source']!=R2_SOURCE or p['outcome']!='ENGINEERING_STOP' or p['exit_code']!=1
        or p['accounting_complete'] is not True or p['gpu_lock_seconds']!=0
        or (p['cpu_core_seconds'],p['wall_seconds'],p['disk_bytes'])!=(328.036489703,338.0012514591217,6383746)
        or ss['complete_sha']!=R2_PINS['complete.json'] or ss['dispatch_exit']!=1 or 'service_exit' in ss
        or any((R2/n).exists() for n in ('attempt','predecessor.json','fusion.json','sam.json','delivery'))):
        raise ValueError('previous #174 was not the verified no-compute admission failure')
    return p


def precedents(h,ticket):
    q,token=running_state(Q/'state.json',ID)
    spec=read(RUN/'fifo-spec.json')
    if spec!=trusted_spec(h,ticket):
        raise ValueError('new FIFO spec differs from exact authorized dispatch')
    order=validate_order(q,spec,ticket,h,token,os.getpid(),ident=ID,old_id=ORIGINAL_ID,r1_id=R1_ID,
                         failed_id=R2_ID,failed_digest=R2_PINS['complete.json'])
    prior_row=next(r for r in q['tasks'] if r['spec']['id']==R2_ID)
    if prior_row['spec']!=read(check(R2/'fifo-spec.json',R2_PINS['fifo-spec.json'])):
        raise ValueError('actual older failure row has a different frozen spec')
    end=verify_failed_dispatch()
    original,_=prior_receipts()
    observed_disk=sum(max(p.stat().st_size,p.stat().st_blocks*512) for old in (R1,R2) for p in old.rglob('*')
                     if p.is_file() and not p.is_symlink())
    if (observed_disk+131072>PREPARATION_DEBIT['disk_bytes'] or end['cpu_core_seconds']>PREPARATION_DEBIT['cpu_s']
        or end['wall_seconds']>PREPARATION_DEBIT['wall_s']):
        raise ValueError('prior cumulative debit exceeds the conservative reservation')
    statuses={}
    if order['r16_retrospective_native_drain']:
        d=ROOT/'runs/production'/R16
        r=read(check(d/'complete.json',R16_COMPLETED))
        x=read(check(d/'service.json',R16_SYSTEMD))
        if (r['outcome']!='COMPLETE' or r['exit_code']!=0 or not r['accounting_complete']
            or x['outcome']!='COMPLETE' or x['service_exit']!=0 or x['dispatch_exit']!=0
            or x['complete_sha']!=R16_COMPLETED or x['unit']!='mmd-'+R16+'.service'):
            raise ValueError('R16 actual terminal and native-reconciled release are not consistent')
    for ident in (R1_ID,R2_ID,R16):
        u='mmd-'+ident+'.service'
        txt=sp.check_output(['systemctl','--user','show','-p','MainPID','-p','ControlPID','-p','ActiveState','-p','ControlGroup',u],
                            text=True,timeout=5)
        s=dict(row.split('=',1) for row in txt.splitlines())
        cg=s['ControlGroup']
        ev=Path('/sys/fs/cgroup')/cg.lstrip('/')/'cgroup.events'
        if (s['MainPID']!=s['ControlPID'] or s['MainPID']!='0' or s['ActiveState'] not in ('inactive','failed')
            or (cg and ev.is_file() and 'populated 0' not in ev.read_text().splitlines())):
            raise ValueError('previous attempt is not actually drained: '+ident)
        statuses[u]=s
    return dict(**order,previous_invocations=statuses,previous_cumulative=PREPARATION_DEBIT,
                last_failure_receipts=R2_PINS,prior_s0_sha=R1_PINS['p2_s0.json.gz'],
                prior_diagnostic_failure_sha=R1_PINS['complete.json'],prior_runtime_cpu_s=original['cpu_core_seconds'])


def dispatch(h):
    p=ready()
    note=dict(arm=ARM,source=p['source'],unit=UNIT,started=time.time())
    submitted=False
    try:
        with (RUN/'invoked').open('x') as file:file.write(p['source']+'\n')
        assert 'MMD_GPU_LOCK_FD' not in os.environ
        ticket=ticket_at(h)
        atomic(RUN/'predecessor.json',precedents(h,ticket))
        cols=sorted(os.sched_getaffinity(0))[:2]
        props=['Type=exec','RuntimeMaxSec='+str(int(LIM['wall_s']-PREPARATION_DEBIT['wall_s']-2)),'TimeoutStopSec=3s','MemoryAccounting=yes',
               'MemoryMax=9G','MemorySwapMax=0','CPUQuota=200%','CPUAffinity='+','.join(map(str,cols)),
               'Nice=19','IOSchedulingClass=idle','UMask=0077','TasksMax=20','KillMode=control-group',
               'OOMPolicy=kill','Restart=no','LimitFSIZE='+str(DISK_REMAINING),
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
        note.update(outcome='ENGINEERING_STOP',error=repr(e),traceback=traceback.format_exc())
        if not (RUN/'complete.json').exists():
            brief=dict(source=p['source'],approval=APPROVAL,arm=ARM,exit_code=1,outcome='ENGINEERING_STOP',
                       error=repr(e),accounting_complete=not submitted,no_auto_submit=True)
            if not submitted:
                brief.update(cpu_core_seconds=time.process_time()+PREPARATION_DEBIT['cpu_s'],gpu_lock_seconds=0,
                             wall_seconds=time.time()-note['started']+PREPARATION_DEBIT['wall_s'],
                             preparation_debit=PREPARATION_DEBIT,
                             disk_bytes=PREPARATION_DEBIT['disk_bytes']+sum(x.stat().st_size for x in RUN.rglob('*') if x.is_file()))
            atomic(RUN/'complete.json',brief)
    finally:
        r=sp.run(['systemctl','--user','is-active',UNIT],capture_output=True,text=True,timeout=5)
        assert r.stdout.strip() not in ('active','activating','deactivating')
        note['ended']=time.time()
        z=read(RUN/'complete.json')
        note.update(dispatch_exit=terminal_exit(z),complete_sha=sha(RUN/'complete.json'))
        atomic(RUN/'service.json',note)
        print('TERMINAL',ARM,note['outcome'],flush=True)
    # Failure accounting is not a successful computation. The queue applies its
    # own isolation/dependency policy to this real nonzero dispatch status.
    raise SystemExit(terminal_exit(z))


def terminal_exit(receipt):
    return 0 if (receipt.get('outcome')=='COMPLETE' and receipt.get('exit_code')==0 and
                 receipt.get('accounting_complete') is True) else 1


def service():
    p=ready()
    proof=read(RUN/'predecessor.json')
    if proof.get('verified_actual_native_fence') is not True or proof.get('prior_s0_sha')!=R1_PINS['p2_s0.json.gz']:
        raise ValueError('missing validated separate native-dispatch receipt')
    with (RUN/'attempt').open('x') as f:f.write(p['source']+'\n')
    t0=M();outcome='ENGINEERING_STOP';error=None;stages={};locks={};part=None
    cg=Path('/sys/fs/cgroup')/next(x[3:].lstrip('/') for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
    def cpu():return int(dict(x.split() for x in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
    def disk():return sum(max(k.stat().st_size,k.stat().st_blocks*512) for k in RUN.rglob('*') if k.is_file() and not k.is_symlink())
    c0=cpu()
    def guard():
        assert M()-t0+PREPARATION_DEBIT['wall_s']<LIM['wall_s']-5,'wall cap'
        assert cpu()-c0+PREPARATION_DEBIT['cpu_s']<LIM['cpu_s']-5,'CPU cap'
        assert disk()<DISK_REMAINING,'disk cap'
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
                minimum=4.6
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
        assert shutil.disk_usage(RUN).free>=DISK_REMAINING+512*2**20
        assert sp.check_output(['loginctl','show-user',str(os.getuid()),'-p','Linger','--value'],text=True).strip()=='yes'
        host=module(check(HOST,'8eb2ff11951dd32dc4b09abfd09b5bae6a08848889b02f65f8711ec4a9d34042'),'frozen_host_admission')
        observed=[]
        try:
            host.await_low_pressure(receipt=observed.append,check=guard,timeout=15,memory_limit=LIM['memory'],
                                    minimum_memory=int(7.5*G),minimum_available=9*G,swap_limit=0,requested_swap=0)
        finally:
            atomic(RUN/'host-admission.json',observed)
        child('restore_audit_and_s0',CPU,'resume_json.py','audit')
        child('sam_prompt_plan',SAM,'geometry.py','plan')
        if read(RUN/'prompt-plan.json')['new_unique_prompts']>0:
            gpu('sam',SAM,'geometry.py','sam',LIM['gpu_total_s'])
        else:
            child('sam_exact_reuse',SAM,'geometry.py','sam')
        child('emit_and_validate',SAM,'geometry.py','emit')
        k=read(RUN/'package.json');z=RUN/'delivery/results.zip'
        assert k['zip_sha256']==sha(z) and k['images']==1000 and k['classes']==12 and k['max_rows']<=100
        assert k['crc_pass'] and not k['submitted'] and k['changed_final_images']>0
        assert len(list((RUN/'delivery').iterdir()))==1
        with ZipFile(z) as a:assert len(a.namelist())==1000 and a.testzip() is None
        assert sha(ROOT/LEFT['zip_hs'])==LEFT['zip_sha'] and sha(LB/'delivery/results.zip')==BASE_ZIP
        guard()
        part=k;outcome='COMPLETE'
    except BaseException as e:
        error=repr(e);traceback.print_exc()
    finally:
        names=('anchor.json','predecessor.json','fusion.json','p2_s0.json.gz','fixed-seat-audit.json.gz',
               'prompt-plan.json','sam_admission.json','sam.json','package.json','delivery/results.zip')
        sums={k:sha(RUN/k) for k in names if (RUN/k).is_file()}
        if outcome=='COMPLETE':
            try:guard()
            except AssertionError as e:outcome='ENGINEERING_STOP';part=None;error=repr(e)
        atomic(RUN/'complete.json',dict(arm=ARM,approval=APPROVAL,design=DESIGN,source=p['source'],outcome=outcome,
               error=error,exit_code=int(outcome!='COMPLETE'),limits=LIM,reserved_cuda_is_telemetry=True,stages=stages,package=part,
               accounting_complete=True,preparation_debit=PREPARATION_DEBIT,service_cpu_core_seconds=cpu()-c0,
               service_wall_seconds=M()-t0,cpu_core_seconds=cpu()-c0+PREPARATION_DEBIT['cpu_s'],
               wall_seconds=M()-t0+PREPARATION_DEBIT['wall_s'],gpu_seconds_per_phase=locks,
               gpu_lock_seconds=sum(locks.values()),memory_peak=int((cg/'memory.peak').read_text()),swap_max=0,
               disk_bytes=disk()+PREPARATION_DEBIT['disk_bytes'],no_auto_submit=True,assets=sums))
    raise SystemExit(int(outcome!='COMPLETE'))


if __name__=='__main__':
    if sys.argv[1:] == ['service']:service()
    elif len(sys.argv)==3 and sys.argv[1] in ('spec','dispatch'):
        {'spec':make_spec,'dispatch':dispatch}[sys.argv[1]](sys.argv[2])
    else:raise SystemExit('explicit fresh operator authority SHA required')
