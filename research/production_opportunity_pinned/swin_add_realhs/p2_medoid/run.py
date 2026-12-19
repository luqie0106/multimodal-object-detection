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
                    BASE_ZIP,check,sha,read,atomic,ORIGINAL_ID,ORIGINAL,ORIGINAL_RECEIPTS,
                    B_ID,B_FIT,B_RELEASE_SHA,B_SKIP_SHA,B_FAILED_STAGE,B_SKIP_OWNER)

Q=ROOT/'runs/ops/training-queue'
F=ROOT/'runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
HOST=ROOT/'runs/ops/recovery-memory-v1-20261218a/admission.py'
UNIT='mmd-'+ID+'.service'
CPU=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
SAM=ROOT/'.sam-envs/g1-411f0f1/venv/bin/python'
M=time.monotonic
RECOVERY_OWNER='Sentinel_2c1ad6a8b63081918d6d3309501a269e'
LOGICAL_SLOT=167
ATTEMPT_ORDINAL=1
# Charge both tiny synthetic probes to the owner envelope without resetting its cap.
# Recorded prior CPU 3.033018895 s, wall 3.0015201568603516 s, GPU 0.
# Round to 4 s each for the focused synthetic repair; actual occupied original disk
# was 122,880 B after all receipts were written. Keep a conservative 128 KiB debit.
PREPARATION_DEBIT=dict(cpu_s=4.,wall_s=4.,disk_bytes=128<<10)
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


def make_spec():
    p=ready()
    spec=dict(id=ID,directory=str(RUN/'fifo'),cwd=str(ROOT),gpu=False,authorized=True,
              authorization=RECOVERY_OWNER,
              terminal_receipt=str(RUN/'complete.json'),
              stages=[dict(name='p2_medoid_lb_realhs',argv=['/usr/bin/python3','-Bu',str(SOURCE/'run.py'),'dispatch'])],
              env=dict(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
    m=module(F,'queue_spec')
    assert m.DEFAULT==str(Q)
    m.validate(spec)
    atomic(RUN/'fifo-spec.json',spec)


def old_attempt():
    for name,expected in ORIGINAL_RECEIPTS.items():check(ORIGINAL/name,expected)
    term=read(ORIGINAL/'complete.json');srv=read(ORIGINAL/'service.json')
    assert term['approval']==APPROVAL and term['arm']==ARM and term['accounting_complete']
    assert (term['outcome'],term['exit_code'],term['gpu_lock_seconds'])==('ENGINEERING_STOP',1,0)
    assert srv['outcome']=='ENGINEERING_STOP' and 'service_exit' not in srv
    assert not any((ORIGINAL/f).exists() for f in ('attempt','stages.json','anchor.json','delivery','sam.json'))
    assert 0<=term['cpu_core_seconds']<=PREPARATION_DEBIT['cpu_s']
    assert 0<=term['wall_seconds']<=PREPARATION_DEBIT['wall_s']
    occupied=sum(max(p.stat().st_size,512*p.stat().st_blocks)
                 for p in ORIGINAL.rglob('*') if p.is_file() and not p.is_symlink())
    assert occupied<=PREPARATION_DEBIT['disk_bytes'], 'prior disk debit is too small'
    return dict(receipts=ORIGINAL_RECEIPTS,cpu_s=term['cpu_core_seconds'],wall_s=term['wall_seconds'],
                disk_bytes=occupied,gpu_lock_s=0,prior_registered_done_not_success=True)


def validate_b_release(row, release, authorization):
    # This is only an order fence. The genuine weights/candidate bank remain B E10.
    assert row['spec']['id']==B_ID and row['status']=='skipped' and row.get('pid') is None
    assert row.get('failed_stage')==B_FAILED_STAGE and row.get('exit_code')==1
    assert authorization['owner_message']==B_SKIP_OWNER and authorization['fit_release_sha256']==B_RELEASE_SHA
    previous=authorization['failure']
    assert previous['spec']==row['spec'] and (previous['status'],previous['exit_code'],previous['failed_stage'])==('failed',1,B_FAILED_STAGE)
    assert release['outcome']=='ENGINEERING_OR_RESOURCE_STOP' and release['exit_code']==1 and release['epoch']==20
    assert release['gpu_released'] is True and release['gpu_after']['apps']==[]
    assert release['milestone_sha256'] is None and release['forward'] is None
    return dict(id=B_ID,status='skipped_runnable_position_only',fit_exit=1,has_e20_asset=False,
                b_fit_release_sha=B_RELEASE_SHA,b_skipped_failure_sha=B_SKIP_SHA)


def confirm_b_release(row):
    release=read(check(B_FIT/'fit-release.json',B_RELEASE_SHA))
    auth=read(check(B_FIT/'fifo-failure-preserved-before-owner-skip.json',B_SKIP_SHA))
    proof=validate_b_release(row,release,auth)
    for n in ('fit','export'):
        unit='mmd-astra-codetr-b50-e20-'+n+'.service'
        txt=sp.check_output(['systemctl','--user','show','-p','MainPID','-p','ActiveState',unit],text=True,timeout=5)
        status=dict(line.split('=',1) for line in txt.splitlines())
        assert status['MainPID']=='0' and status['ActiveState'] not in ('active','activating','deactivating','reloading')
    # Probe only; service uses original exclusive lock for the unchanged SAM stage.
    with LOCK.open('r+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(lock,fcntl.LOCK_UN)
    return proof


def precedents(state=None,guard=None,our_spec=None,*,release_check=confirm_b_release):
    q=read(Q/'state.json')['tasks'] if state is None else state
    fence=read(RUN/'enrollment.json') if guard is None else guard
    spec=read(RUN/'fifo-spec.json') if our_spec is None else our_spec
    assert fence['approval']==APPROVAL and fence['order_reservation_verified']
    assert (fence['after_b_formal_queue_id'],fence['recovers_exact_id'])==(B_ID,ORIGINAL_ID)
    assert (fence['recovery_owner'],fence['logical_slot'],fence['attempt_ordinal'])==(RECOVERY_OWNER,LOGICAL_SLOT,ATTEMPT_ORDINAL)
    ids=[r['spec']['id'] for r in q]
    assert len(set(ids))==len(ids)
    assert tuple(ids[165:167])==(B_ID,ORIGINAL_ID),'original #166/#167 were not preserved physically'
    assert [t['spec']['id'] for t in q if t['status']=='running']==[ID]
    ours=q[ids.index(ID)]
    assert ours['spec']==spec and (ours.get('recovery_of'),ours.get('logical_slot'),ours.get('attempt_ordinal'))==(
        ORIGINAL_ID,LOGICAL_SLOT,ATTEMPT_ORDINAL), 'wrong actual logical recovery row'
    old=q[166]
    assert old['status']=='done' and old.get('exit_code')==0 and 'recovery_of' not in old
    slots=[(r.get('logical_slot',i),r.get('attempt_ordinal',0)) for i,r in enumerate(q,1)]
    assert len(set(slots))==len(slots) and slots[165:167]==[(166,0),(167,0)]
    # v2 worker order: immutable physical ledger + lexicographic logical attempts.
    # Future #168/#169/#170 remain queued behind us even though this row is appended.
    view=[r for _,r in sorted(zip(slots,q),key=lambda t:t[0])]
    decision=[r['spec']['id'] for r in view]
    j,prior,our=(decision.index(x) for x in (B_ID,ORIGINAL_ID,ID))
    assert j<prior and prior+1==our
    assert all(r['status'] in ('done','failed','cancelled') for r in view[j+1:our])
    proof=release_check(q[165])
    return dict(after_b_formal=B_ID,predecessor_release=proof,old_attempt_id=ORIGINAL_ID,
                physical_index=ids.index(ID)+1,logical_slot=LOGICAL_SLOT,attempt_ordinal=ATTEMPT_ORDINAL)


def dispatch():
    p=ready()
    note=dict(arm=ARM,source=p['source'],unit=UNIT,started=time.time())
    submitted=False
    try:
        with (RUN/'invoked').open('x') as file:file.write(p['source']+'\n')
        assert 'MMD_GPU_LOCK_FD' not in os.environ
        pre=precedents(); old=old_attempt()
        atomic(RUN/'predecessor.json',dict(previous=pre,recovers=old,limits=LIM,charged_previous=PREPARATION_DEBIT))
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
        note.update(outcome='ENGINEERING_STOP',error=repr(e))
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
        child('anchor_txt',SAM,'geometry.py','anchor')
        child('exact_lb_trace',CPU,'fusion.py','overlay')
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
    {'spec':make_spec,'dispatch':dispatch,'service':service}[sys.argv[1]]()
