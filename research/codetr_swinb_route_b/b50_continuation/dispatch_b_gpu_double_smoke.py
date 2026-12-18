"""Existing FIFO lease, two separate real CUDA systemd children, one ≤5min smoke."""
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time

from b50_guard import ROOT, B, INITIAL, GPU_LOCK, check, read, sha, terminal
from b50_continue import tick

AUTH='Sentinel_3f13b995dca48191b847c9d40b4e6f05'
SCOPE='ONE_B_DOUBLE_RESTORE_TRACE_NO_FORMAL_TRAINING'
RUN=Path(__file__).resolve().parent
IDENT='astra-codetr-swinb-b10-gpu-double-restore-20261218a'
FIFO_PY=ROOT/'runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py'
MEM_GUARD=ROOT/'runs/ops/recovery-memory-v1-20261218a/admission.py'
P2_ID='mmd-wbf-stage2-p2-reference-20261218a.service'
P2_REC=ROOT/'runs/research/wbf-stage2-p2-reference-20261218a/complete.json'
P2_SOURCE='e34156d02d7c79dbc6224414448a9df6f8bcce608ba45f308c400e298b2ef4ff'
ENDPOINT_ID='r15-maturity-e25-e50-20261218a'
ENDPOINT_REC=ROOT/'runs/research'/ENDPOINT_ID/'complete.json'
ENDPOINT_STOP='fed062b846dde0d258a686aafe60608ab6a998a3c42cfda8b1a104fe71bfc0b3'
ENDPOINT_STOP_CHILD='122de48a68f5e1d08521773b52ef6498fa76770f3581dd0759e0d2dd757c7ad0'
DEIM_ID='r15-maturity-deim-import-recovery-20261218a'
DEIM_REC=ROOT/'runs/research'/DEIM_ID/'complete.json'
LATEST_ORDER='Sentinel_c4262ac34c088191857f4b5ac35f11f5'
G=1<<30


def commands():
    sys.path.insert(0,str(B/'code'))
    from dispatch_b10 import unit_info,unit_receipt
    from dispatch_last_stage import call,gpu,populated,assert_upstream
    return unit_info,unit_receipt,call,gpu,populated,assert_upstream


def signed(pin):
    q=read(check(RUN/'manifest.json',pin))
    if q['approval']!=AUTH or q['execution_order']!=LATEST_ORDER or q['scope']!=SCOPE or q['directory']!=str(RUN):
        raise ValueError('exact authorized one-time B diagnostic scope')
    if q['gpu_seconds']!=300 or not (0<q['cpu_seconds']<=480 and 0<q['wall_seconds']<=480
                                   and 0<q['memory_bytes']<=9*G and 0<q['disk_bytes']<=G):
        raise ValueError('diagnostic exceeds owner-approved bounds')
    for name,d in q['source'].items():check(RUN/name,d)
    return q


def verify_prerequisite(proof):
    path=Path(proof['p2_path']).resolve(strict=True)
    if path!=P2_REC:raise ValueError('P2 obsolete stop is not a real replacement receipt')
    v=read(check(path,proof['p2_sha256']))
    if v.get('state')!='COMPLETE_APPROVED_P2_ONLY' or v.get('source')!=P2_SOURCE or v.get('gpu') or not v.get('no_Test1000'):
        raise ValueError('corrected P2 lacks actual formal sealed terminal')
    endpoint=Path(proof['endpoint_path']).resolve(strict=True)
    if endpoint!=ENDPOINT_REC or proof['endpoint_sha256']!=ENDPOINT_STOP:
        raise ValueError('not the exact prior #162 safely released engineering terminal')
    z=read(check(endpoint,ENDPOINT_STOP))
    if z.get('status')!='ENGINEERING_STOP' or z.get('child_exit')!=77 or z.get('successful') or not z.get('verified_gpu_release') or z.get('score_started'):
        raise ValueError('preserve the actual #162 engineering stop, not a four-bank success')
    if z.get('service_sha256')!=ENDPOINT_STOP_CHILD or z['driver_after']['compute_apps']:
        raise ValueError('missing exact #162 verified released driver proof')
    w=read(check(endpoint.parent/'service.json',ENDPOINT_STOP_CHILD))
    if w.get('sealed_endpoints')!=0 or not w.get('gpu_no_training') or not w.get('no_test1000'):
        raise ValueError('not the original zero-bank #162 log')
    deim=Path(proof['deim_path']).resolve(strict=True)
    if deim!=DEIM_REC:raise ValueError('require the authorized DEIM-only recovery, no RF retry')
    r=read(check(deim,proof['deim_sha256']))
    if r.get('status') not in ('SEALED_DEIM_TWO','SEALED_PARTIAL','ENGINEERING_STOP') or r.get('verified_gpu_release') is not True:
        raise ValueError('DEIM real released terminal missing')
    if r.get('driver_after',{}).get('compute_apps',[]):raise ValueError('DEIM CUDA apps not empty')
    q=read(ROOT/'runs/ops/training-queue/state.json')
    for ix,allowed in ((ENDPOINT_ID,('failed','skipped')),(DEIM_ID,('done','failed','skipped'))):
        orders=[a for a in q['tasks'] if a['spec']['id']==ix]
        if len(orders)!=1 or orders[0]['status'] not in allowed:
            raise ValueError('native FIFO predecessor not terminal: '+ix)
    for unit in (P2_ID,'mmd-'+ENDPOINT_ID+'.service','mmd-'+DEIM_ID+'.service'):
        a=subprocess.run(['systemctl','--user','is-active','--quiet',unit])
        if a.returncode==0:raise ValueError('approved predecessor systemd still active')
    if not (ROOT/'runs/research/wbf-stage2-p1-20261218a/result/terminal.json').is_file():
        raise ValueError('P1 not terminal')
    return proof

def prepare(pin,proof,proof_pin):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or (RUN/'preflight.json').exists():
        raise ValueError('one CPU-only preflight before FIFO; do not overwrite existing preparation')
    t=time.monotonic();c=time.process_time()
    q=signed(pin);dep=verify_prerequisite(read(check(Path(proof),proof_pin)))
    _,_,_,_,_,assert_upstream=commands();assert_upstream()
    m,status=terminal()
    if m is None or m.result_meta['bytes']!=765323445 or m.endpoint.stat().st_size!=504441400:
        raise ValueError(status)
    og=(m.resume.stat(),m.endpoint.stat())
    if shutil.disk_usage(RUN).free<q['disk_bytes']+G:raise ValueError('not enough isolated checkpoint reserve')
    state=dict(outcome='CPU_GUARD_EXISTING_IMMUTABLE_7000',manifest_sha=pin,dependency=dep,
        original_resume_sha256=m.result_meta['sha256'],original_native_sha256=m.result_meta['native_sha256'],
        fit_release_sha256=sha(m.fit_release),
        bytes_inode_mtime=[[a.st_size,a.st_ino,a.st_mtime_ns] for a in og],
        preflight_wall_s=time.monotonic()-t,preflight_cpu_s=time.process_time()-c,gpu=False)
    tick(RUN/'preflight.json',state)
    (RUN/'fifo').mkdir(mode=0o700)
    tick(RUN/'queue.release.json',dict(id=IDENT,authorized=True,authorization=AUTH,cwd=str(RUN),gpu=True,
         directory=str(RUN/'fifo'),terminal_receipt=str(RUN/'complete.json'),
         stages=[dict(name='B-two-independent-GPU-restarts',argv=[
             '/usr/bin/python3','-Bu',str(Path(__file__).resolve()),'dispatch',pin,sha(RUN/'preflight.json')])]))
    print(sha(RUN/'queue.release.json'),flush=True)


def dispatch(pin,pre_pin):
    t0=time.monotonic();c0=time.process_time()
    fd=int(os.environ['MMD_GPU_LOCK_FD'])
    if not os.path.samefile(f'/proc/self/fd/{fd}',GPU_LOCK):
        raise ValueError('requires original FIFO GPU ownership')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    q=signed(pin);deadline=t0+min(q['gpu_seconds'],q['wall_seconds'])-8
    s=read(check(RUN/'preflight.json',pre_pin))
    if s['manifest_sha']!=pin:raise ValueError('original CPU provenance mismatch')
    verify_prerequisite(s['dependency'])
    for f,(n,i,t) in zip((B/'fit'/'final-resume.pth',B/'fit'/'final-native.pth'),s['bytes_inode_mtime']):
        st=f.stat()
        if (st.st_size,st.st_ino,st.st_mtime_ns)!=(n,i,t):raise ValueError('original checkpoint metadata changed')
    unitinfo,acct,call,gpu,populated,_=commands()
    before=None; tail=None; finished={}; bad=None; safe=False
    gspec=importlib.util.spec_from_file_location('smoke_actual_guard',MEM_GUARD)
    guard=importlib.util.module_from_spec(gspec);gspec.loader.exec_module(guard)
    samples=[]
    try:
        with guard.one_recovery_lease():
            before=gpu()
            if before['apps']:raise ValueError('previous approved GPU phase has not released all CUDA PIDs')
            plan=guard.await_low_pressure(receipt=samples.append, check=lambda:None,timeout=15,
                         memory_limit=q['memory_bytes'],minimum_memory=5*G,swap_limit=0,requested_swap=0)
            for phase,low,high in (('first',7000,7002),('second',7002,7003)):
                unit='mmd-'+IDENT+'-'+phase+'.service'; groups=set(); iv=None; proc=None
                if unitinfo(unit).get('ActiveState','inactive') not in ('inactive','failed') or (RUN/f'phase-{phase}.json').exists():
                    raise ValueError('refuse previously attempted diagnostic process')
                if time.monotonic()>=deadline-40:raise TimeoutError('no safe remaining process+CUDA release budget')
                cmd=['systemd-run','--user','--wait','--pipe','--service-type=exec','--unit='+unit.removesuffix('.service')]
                pp=['CPUQuota=100%','MemoryAccounting=yes','Nice=10','IOWeight=25','KillMode=control-group',
                    'OOMPolicy=kill','Restart=no','SendSIGKILL=yes','UMask=0077','TasksMax=40','TimeoutStopSec=3',
                    'RuntimeMaxSec='+str(int(deadline-time.monotonic()-7)),'WorkingDirectory='+str(ROOT)]
                for x in pp+guard.property_args(plan):cmd+=['-p',x]
                env=dict(MMD_TRANSFER_DISPATCH_PID=str(os.getpid()),MMD_TRANSFER_DISPATCH_FD=str(fd),
                    MMD_TRANSFER_DEADLINE=str(deadline),CUDA_VISIBLE_DEVICES='0',OPENBLAS_NUM_THREADS='1',
                    MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONNOUSERSITE='1',PYTHONPATH=str(INITIAL/'tx-pure'),
                    HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1')
                cmd+=['--setenv='+k+'='+v for k,v in env.items()]
                cmd+=[str(ROOT/'.r45-envs/ltdetr/bin/python'),'-Bu',str(RUN/'b_gpu_double_smoke.py'),phase,str(RUN),pin]
                try:
                    proc=subprocess.Popen(cmd)
                    runtime=guard.RuntimeGuard(samples.append,interval=8)
                    while True:
                        z=unitinfo(unit)
                        if z.get('ControlGroup'):groups.add(z['ControlGroup'])
                        if z.get('InvocationID'):iv=z['InvocationID']
                        left=deadline-time.monotonic()-9
                        if left<=0:raise TimeoutError('bounded cumulative 5-minute lease')
                        try:
                            code=proc.wait(timeout=min(left,6));break
                        except subprocess.TimeoutExpired:runtime.check()
                finally:
                    if proc is not None and (proc.poll() is None or populated(groups)):
                        call('systemctl','--user','kill','--kill-whom=all','--signal=SIGKILL',unit,ok=False)
                        try:proc.wait(timeout=3)
                        except subprocess.TimeoutExpired:proc.kill();proc.wait()
                    safe=False
                    until=min(deadline,time.monotonic()+10)
                    while time.monotonic()<until:
                        if not populated(groups) and unitinfo(unit).get('ActiveState') in ('inactive','failed'):
                            tail=gpu()
                            if tail['uuid']==before['uuid'] and not tail['apps'] and tail['used_mib']<=before['used_mib']+160:
                                safe=True; break
                        time.sleep(.4)
                if not safe or code!=0:raise ValueError('no child success or complete native GPU release')
                info=acct(unit); rec=read(RUN/f'phase-{phase}.json')
                if (rec['outcome']!='PHASE_PASS' or rec['start_updates']!=low or rec['end_updates']!=high
                  or rec['systemd_invocation']!=info['invocation'] or (iv and info['invocation']!=iv)
                  or info['mem_peak']>q['memory_bytes'] or info['swap_peak']):
                    raise ValueError('child clock/resources/systemd proof inconsistent')
                finished[phase]=dict(result=rec,accounting=info,gpu_after=tail)
                if phase=='first':
                    p=RUN/'temporary-restart.ckpt'
                    if p.stat().st_size>q['disk_bytes'] or sha(p)!=rec['temporary_sha256']:
                        raise ValueError('checkpoint not securely sealed between real processes')
                    tick(RUN/'between.json',dict(outcome='FIRST_EXITED_DRIVER_EMPTY',gpu=tail,
                         first_receipt_sha256=sha(RUN/'phase-first.json'),temporary_sha256=rec['temporary_sha256'],
                         first_cgroup_empty=True,physical_gpu_released=True,queue_reservation_still_held=True))
            if finished['first']['accounting']['invocation']==finished['second']['accounting']['invocation']:
                raise ValueError('must be two separate processes and invocations')
            if any(sha(B/'fit'/f)!=s[k] for f,k in [('final-resume.pth','original_resume_sha256'),
                                                   ('final-native.pth','original_native_sha256')]):
                raise ValueError('original B10 immutable checkpoint checksum changed')
    except BaseException as e:bad=repr(e)
    wall=time.monotonic()-t0
    used=resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_upper=s['preflight_cpu_s']+time.process_time()-c0+used.ru_utime+used.ru_stime+sum(
          v['accounting']['cpu_seconds'] for v in finished.values())
    n=sum(f.stat().st_size for f in RUN.rglob('*') if f.is_file())
    done=bad is None and safe and len(finished)==2 and wall<q['gpu_seconds'] and cpu_upper<=q['cpu_seconds'] and n<=q['disk_bytes']
    tick(RUN/'complete.json',dict(outcome='DOUBLE_GPU_RESTORE_VERIFIED_NO_FORMAL_TRAINING' if done else 'ENGINEERING_STOP',
         phases=finished,error=bad,original_resume_sha256=s['original_resume_sha256'],
         original_native_sha256=s['original_native_sha256'],manifest_sha256=pin,verified_gpu_release=safe,
         gpu_lock_s=wall,wall_s=wall,cpu_upper_s=cpu_upper,disk_bytes=n,host_samples=samples,
         formal_train_started=False,gpu_inference=False,H600_read=False,test1000_read=False,AP_measured=False))
    return 0 if done else (1 if safe else 2)


if __name__=='__main__':
    if len(sys.argv)==5 and sys.argv[1]=='preflight':prepare(*sys.argv[2:])
    elif len(sys.argv)==4 and sys.argv[1]=='dispatch':raise SystemExit(dispatch(*sys.argv[2:]))
    else:raise SystemExit('expected explicit preflight with immutable predecessors, or original FIFO dispatch')
