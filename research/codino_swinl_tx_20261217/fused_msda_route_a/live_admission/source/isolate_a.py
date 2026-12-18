"""Co-DINO only: dispatch/cgroup failure gate outside capped systemd service."""
import contextlib,fcntl,importlib.util,json,os,signal,subprocess,sys,time
from pathlib import Path
from fit import ROOT,HERE,REF,RECOVERY,save,sha
from release_a import RUN,PREP_AUTHORIZATIONS,gpu_authorization

LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
OUT=RUN/'result'
UNIT='mmd-'+RUN.name+'.service'
PY=ROOT/'.r45-envs/ltdetr/bin/python'
GIB=1<<30
GPU_SECONDS=360.0
PRIOR_GPU_SECONDS=203.58982432598714
PRIOR_RECEIPT_SHA256='61ed7fd6f4f53c231e43a2fc71ea84898e75bb318ca3475ea97eb2e3eacae7c7'
WORK_SECONDS=344
HARD_RAM=10*GIB
HARD_SWAP=4*GIB
MIN_RAM=5*GIB
STARTUP_SECONDS=14
SWAP_REQUEST=GIB  # General-policy default; no demonstrated reason for more.
SHARED_POLICY=ROOT/'runs/ops/recovery-memory-v1-20261218a/admission.py'
SHARED_POLICY_SHA='8eb2ff11951dd32dc4b09abfd09b5bae6a08848889b02f65f8711ec4a9d34042'

def load_policy():
    if sha(SHARED_POLICY)!=SHARED_POLICY_SHA:
        raise RuntimeError('Shared recovery guard identity changed; do not launch')
    spec=importlib.util.spec_from_file_location('mmd_recovery_memory_v1_frozen',SHARED_POLICY)
    gp=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gp)
    assert gp.FLOOR==3*GIB and gp.EMERGENCY==2*GIB and gp.MAX_MEMORY==HARD_RAM and gp.MAX_SWAP==HARD_SWAP
    return gp

shared=load_policy()

def call(*argv,timeout=2,ok=True):
    x=subprocess.run(argv,timeout=timeout,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    if ok and x.returncode:raise RuntimeError(f'{argv[0]} rc={x.returncode}: {x.stderr[-340:]}')
    return x

def headroom():
    m=dict(x.split(':',1) for x in Path('/proc/meminfo').read_text().splitlines())
    return int(m['MemAvailable'].split()[0])*1024,int(m['SwapFree'].split()[0])*1024

def bounded_high(generic,limit):
    return min(generic,8*GIB,limit-512*(1<<20))

def startup_plan(check,receipt):
    p=shared.await_low_pressure(check=check,receipt=receipt,timeout=STARTUP_SECONDS,
           memory_limit=HARD_RAM,swap_limit=HARD_SWAP,minimum_memory=MIN_RAM,requested_swap=SWAP_REQUEST)
    p['memory_high']=bounded_high(p['memory_high'],p['memory_max'])
    return p

def large_after(maximum,current,s,rate):
    # Preserve normal headroom after the active sidecar promises AND this
    # unit's whole new promised tail, not just after the incremental cap lift.
    ml=512*(1<<20)
    available=s['available']-s['sidecar_memory_tail']
    swaps=s['swap_free']-s['sidecar_swap_tail']
    if (s['full']>.20 or s['some']>1.0 or shared.thrash(rate) or
            available<shared.FLOOR or swaps<shared.SWAP_RESERVE or current<maximum-ml):
        return maximum
    potential=min(HARD_RAM,maximum+ml,(current+available-shared.FLOOR)//shared.M*shared.M)
    return max(maximum,potential)

class RuntimeMemory:
    def __init__(self,receipt):
        self.shared=shared.RuntimeGuard(receipt,interval=5)
        self.tight=0
        self.receipt=receipt
    def check(self):
        prev=self.shared.last
        self.shared.check()
        s=self.shared.last
        if s is prev:return None
        rate=shared.rates(prev,s) if prev else (0,0)
        swap_net=s['swap_free']-s['sidecar_swap_tail']
        self.tight=self.tight+1 if s['full']>.50 and swap_net<shared.SWAP_RESERVE else 0
        if self.tight>=4:
            self.receipt(dict(event='ENGINEERING_STOP_HOST_LEGACY_LOW_SWAP',sample=s,rates_mib_s=rate))
            raise shared.HostPressure('Sustained PSI with low swap after sidecar promises')
        return s,rate

def startticks(pid):
    return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[-1].split()[19]

def lease():
    pid=int(os.environ['MMD_CODINO_DISPATCH_PID'])
    fd=int(os.environ['MMD_CODINO_DISPATCH_FD'])
    assert startticks(pid)==os.environ['MMD_CODINO_DISPATCH_TICKS']
    assert os.path.samefile(f'/proc/{pid}/fd/{fd}',LOCK)
    # Do not lock or close the worker-owned description, ever. The separate
    # open is only a negative verification that a real exclusive lock exists.
    with LOCK.open('a+') as witness:
        try:fcntl.flock(witness,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        raise RuntimeError('dispatcher GPU lease is not held')

def gpu_snapshot():
    row=call('nvidia-smi','--query-gpu=uuid,memory.used','--format=csv,noheader,nounits').stdout.strip().splitlines()
    assert len(row)==1,row
    u,m=row[0].split(',')
    assert u.strip().startswith('GPU-')
    apps=call('nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits').stdout.strip().splitlines()
    apps=[x for x in apps if 'No running processes' not in x and x.strip()]
    assert all(x.split(',')[0].strip().isdigit() for x in apps),apps
    mem,swap=headroom()
    return dict(uuid=u.strip(),gpu_used_MiB=int(m),compute_apps=apps,MemAvailable_bytes=mem,SwapFree_bytes=swap)

def unitstat(unit=UNIT):
    x=call('systemctl','--user','show',unit,'-p','ActiveState','-p','SubState','-p','Result',
           '-p','LoadState','-p','ControlGroup','-p','ExecMainCode','-p','ExecMainStatus',
           '-p','OOMPolicy','-p','KillMode',ok=False)
    p=dict(y.split('=',1) for y in x.stdout.splitlines() if '=' in y)
    if not p:raise RuntimeError('cannot establish systemd unit state '+x.stderr[-180:])
    return p

def empty_cgroup(p):
    e=Path('/sys/fs/cgroup')/p.lstrip('/')/'cgroup.events'
    try:return dict(l.split() for l in e.read_text().splitlines()).get('populated')=='0'
    except FileNotFoundError:return True

def drained(st,cgroups):
    return st.get('ActiveState') in ('inactive','failed') and all(empty_cgroup(x) for x in cgroups if x)

def healthy_again(pre,now):
    return (pre is not None and pre['uuid']==now['uuid'] and not now['compute_apps']
            and now['gpu_used_MiB']<=pre['gpu_used_MiB']+160 and now['MemAvailable_bytes']>=2*GIB)

def reason(rc,st,timed,inner,attempts,pressure):
    if st.get('Result') in ('oom-kill','oom'):return 'CGROUP_OOM'
    if pressure:return 'SUSTAINED_HOST_MEMORY_PRESSURE'
    if timed or st.get('Result') in ('timeout','watchdog'):return 'TIMEOUT'
    if rc in (-9,137) or st.get('ExecMainStatus')=='9':return 'SIGKILL'
    if attempts and all(x.get('status')=='OOM' for x in attempts):return 'CUDA_OOM'
    if inner and inner.get('error'):return 'PROBE_EXCEPTION'
    return 'NONZERO_OR_INVALID_RECEIPT'

def retain_until_empty(discover,cgroups):
    # Exceptional kernel/D-state case only. No rerun, reset, child launches or
    # GPU calls here. The failure receipt is already durable. Never hand a
    # populated or uninspectable cgroup's lock to another consumer.
    while True:
        try:
            if drained(discover(),cgroups):return
        except Exception:pass
        time.sleep(5)

def write_terminal(out,record):
    out.mkdir(parents=True,exist_ok=True)
    save(out/'complete.json',record)
    with (out/'complete.json').open('rb') as f:os.fsync(f.fileno())
    fd=os.open(out,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)

def child_args(plan,t0,fd,e):
    ap=['systemd-run','--user','--wait','--pipe','--unit='+UNIT.removesuffix('.service'),
        '--service-type=exec','-p','CPUQuota=200%','-p','Nice=10','-p','IOWeight=25',
        '-p','RuntimeMaxSec=339','-p','TimeoutStopSec=5','-p','KillMode=control-group',
        '-p','OOMPolicy=kill','-p','Restart=no','-p','SendSIGKILL=yes','-p','FinalKillSignal=SIGKILL',
        '-p','UMask=0077','-p','WorkingDirectory='+str(HERE)]
    for v in shared.property_args(plan):ap+=['-p',v]
    for k,v in e.items():ap+=['--setenv='+k+'='+v]
    return ap+[str(PY),'-Bu',str(HERE/'launch_a.py'),'--supervise',REF]

def run():
    with contextlib.ExitStack() as safeguard:
        return run_locked(safeguard)

def run_locked(safeguard):
    t0=time.monotonic()
    approved=gpu_authorization()
    fd=int(os.environ['MMD_GPU_LOCK_FD'])
    assert os.path.samefile(f'/proc/self/fd/{fd}',LOCK)
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    e=dict(MMD_CODINO_DISPATCH_PID=str(os.getpid()),MMD_CODINO_DISPATCH_FD=str(fd),
           MMD_CODINO_DISPATCH_TICKS=startticks(os.getpid()), MMD_CODINO_AUTH=REF,
           MMD_CODINO_DISTINCT_GPU_APPROVAL=approved,
           MMD_CODINO_GPU_T0=str(t0),CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',
           OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    os.environ.update(e)
    lease()
    prior=ROOT/'runs/research/astra-codino-frozen-transfer-20261218a/result/complete.json'
    assert sha(prior)==PRIOR_RECEIPT_SHA256
    prior_obj=json.loads(prior.read_text())
    assert prior_obj['cumulative_lock_s']==PRIOR_GPU_SECONDS and prior_obj['independent_task_may_continue']
    pre=None
    p=None
    high=maximum=swap=None
    memory_adjustments=[]
    memory_guard_events=[]
    runtime=RuntimeMemory(memory_guard_events.append)
    launched=False; timed=False; pressure=False; rc=None; error=None; blocked=False; recovered=None; inner=None
    cgroups=set()
    def discover():
        x=unitstat()
        if x.get('ControlGroup'):cgroups.add(x['ControlGroup'])
        marker=OUT/'worker-cgroup.json'
        try:cgroups.add(json.loads(marker.read_text())['cgroup'])
        except (OSError,ValueError,KeyError):pass
        return x
    try:
        if OUT.exists():raise RuntimeError('one attempt only; pre-existing output')
        # Require a clean starting baseline and bind recovery to the same GPU.
        until=min(t0+8,time.monotonic()+8)
        while time.monotonic()<until:
            pre=gpu_snapshot()
            if not pre['compute_apps']:break
            time.sleep(.5)
        assert pre and not pre['compute_apps'],'device was not free at entry'
        st=discover()
        assert drained(st,cgroups),st
        safeguard.enter_context(shared.one_recovery_lease())
        # Original FIFO holds its own GPU lease before entry. The stability
        # samples are BEFORE the CUDA service (and charged to its lock budget);
        # do not split scheduling or run preparatory CUDA.
        plan=startup_plan(lease,memory_guard_events.append)
        high,maximum,swap=(plan[k] for k in ('memory_high','memory_max','swap_max'))
        initial=(high,maximum,swap)
        p=subprocess.Popen(child_args(plan,t0,fd,e))
        launched=True
        tune_at=time.monotonic()+30
        runtime.check()
        while True:
            left=t0+WORK_SECONDS-time.monotonic()
            if left<=0:raise subprocess.TimeoutExpired('Co-DINO isolated service',WORK_SECONDS)
            try:
                rc=p.wait(timeout=min(5,left));break
            except subprocess.TimeoutExpired:
                if time.monotonic()>=t0+WORK_SECONDS:raise
            measured=runtime.check()
            if measured is not None and time.monotonic()>=tune_at:
                tune_at=time.monotonic()+30
                sample,rate=measured
                state=discover()
                cp=state.get('ControlGroup')
                if not cp or state.get('ActiveState')!='active':continue
                try:current=int((Path('/sys/fs/cgroup')/cp.lstrip('/')/'memory.current').read_text())
                except (OSError,ValueError):continue
                target=large_after(maximum,current,sample,rate)
                if target>maximum:
                    newhigh=bounded_high(max(MIN_RAM,target-GIB),target)
                    cmd=call('systemctl','--user','set-property','--runtime',UNIT,
                             'MemoryHigh='+str(newhigh),'MemoryMax='+str(target),ok=False)
                    memory_adjustments.append(dict(seconds=time.monotonic()-t0,mem_current=current,
                      sample=sample,rates_mib_s=rate,requested_high=newhigh,requested_max=target,rc=cmd.returncode))
                    if cmd.returncode==0:high,maximum=newhigh,target
    except subprocess.TimeoutExpired as ex:
        timed=True;error=str(ex)
    except shared.HostPressure as ex:
        pressure=True;error=repr(ex)
    except Exception as ex:
        error=repr(ex)
    finally:
        st={}
        try:
            try:st=discover()
            except Exception:st={}
            if launched and not drained(st,cgroups):
                call('systemctl','--user','stop','--no-block',UNIT,ok=False)
                call('systemctl','--user','kill','--kill-whom=all','--signal=SIGKILL',UNIT,ok=False)
            if p is not None and p.poll() is None:
                try:p.wait(timeout=3)
                except subprocess.TimeoutExpired:p.kill();p.wait()
            # Keep the worker-owned lock until cgroup empty and the GPU and host
            # demonstrably usable; a driver fault must not release the next job.
            until=min(t0+GPU_SECONDS-3,time.monotonic()+15)
            while time.monotonic()<until:
                st=discover()
                if drained(st,cgroups):
                    try:
                        snap=gpu_snapshot()
                        if healthy_again(pre,snap):recovered=snap;break
                    except Exception as ex:
                        error=repr(ex) if error is None else error
                time.sleep(.7)
            blocked=recovered is None
        except Exception as ex:
            blocked=True;error=repr(ex) if error is None else error
        innerpath=OUT/'service-result.json'
        try:inner=json.loads(innerpath.read_text())
        except (OSError,ValueError):pass
        try:attempts=json.loads((OUT/'attempts.json').read_text())
        except (OSError,ValueError):attempts=[]
        quarantine=launched and not drained(st,cgroups)
        if blocked:code,kind=1,'DRIVER_OR_RESOURCE_UNVERIFIED'
        elif rc==0 and inner and inner.get('outcome')=='ADMITTED_NOT_LONG_TRAIN':
            code,kind=0,'ADMITTED'
        elif rc==0 and inner and inner.get('outcome')=='A_BENCHMARK_INCOMPLETE':
            code,kind=0,'BENCHMARK_INCOMPLETE'
        else:code,kind=0,reason(rc,st,timed,inner,attempts,pressure)
        result=dict(outcome='COMPLETE' if kind=='ADMITTED' else ('ENGINEERING_INCOMPLETE' if kind=='BENCHMARK_INCOMPLETE' else 'ENGINEERING_FAILURE'),outcome_scope='GPU_ADMISSION_ONLY',
               exit_code=0 if kind=='ADMITTED' else 1,dispatch_exit_code=code,failure_reason=None if kind=='ADMITTED' else kind,
               service_result=st,service_returncode=rc,service_receipt=inner,probe_attempts=attempts,error=error,
               cgroups=sorted(cgroups),memory_high=high,memory_max=maximum,swap_max=swap,
               initial_memory_limits=initial if launched else None,memory_adjustments=memory_adjustments,
               memory_hard_ceiling=HARD_RAM,swap_hard_ceiling=HARD_SWAP,swap_requested_bytes=SWAP_REQUEST,
               shared_policy_sha256=SHARED_POLICY_SHA,host_reserve_bytes=shared.FLOOR,
               emergency_floor_bytes=shared.EMERGENCY,memory_guard_events=memory_guard_events,
               gpu_entry=pre,gpu_recovered=recovered,independent_task_may_continue=not blocked,
               lock_held_for_unverified_cgroup=quarantine,
               actual_lock_s=time.monotonic()-t0,hard_cap_s=GPU_SECONDS,previous_lock_s=PRIOR_GPU_SECONDS,
               cumulative_lock_s=PRIOR_GPU_SECONDS+time.monotonic()-t0,cumulative_hard_cap_s=600,
               historical_receipt_sha256=PRIOR_RECEIPT_SHA256,original_authorization=REF,recovery_authorization=approved,
               preparation_instructions=list(PREP_AUTHORIZATIONS),test1000_read=False,h600_read=False)
        write_terminal(OUT,result)
        if quarantine:
            retain_until_empty(discover,cgroups)
            result.update(lock_held_for_unverified_cgroup=False,actual_lock_s=time.monotonic()-t0,
                          cumulative_lock_s=PRIOR_GPU_SECONDS+time.monotonic()-t0)
            write_terminal(OUT,result)
    return code

if __name__=='__main__':
    assert sys.argv[1:]==[gpu_authorization()]
    sys.exit(run())
