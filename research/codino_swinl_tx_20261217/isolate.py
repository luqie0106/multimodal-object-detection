"""Co-DINO only: dispatch/cgroup failure gate outside capped systemd service."""
import fcntl,json,os,signal,subprocess,sys,time
from pathlib import Path
from fit import ROOT,HERE,REF,save,sha

LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
RUN=ROOT/'runs/research/astra-codino-admission-20261217a'
OUT=RUN/'result'
UNIT='mmd-'+RUN.name+'.service'
PY=ROOT/'.r45-envs/ltdetr/bin/python'
GIB=1<<30
GPU_SECONDS=600
WORK_SECONDS=565

def call(*argv,timeout=2,ok=True):
    x=subprocess.run(argv,timeout=timeout,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    if ok and x.returncode:raise RuntimeError(f'{argv[0]} rc={x.returncode}: {x.stderr[-340:]}')
    return x

def memavail():
    return int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024

def caps(available):
    # Cgroup total is bounded by both approved ceiling and present headroom.
    lim=min(10*GIB,available-2*GIB)
    assert lim>=5*GIB,('insufficient host MemAvailable for safe probe',available,lim)
    return min(8*GIB,lim-512*(1<<20)),lim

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
    return dict(uuid=u.strip(),gpu_used_MiB=int(m),compute_apps=apps,MemAvailable_bytes=memavail())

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

def reason(rc,st,timed,inner,attempts):
    if st.get('Result') in ('oom-kill','oom'):return 'CGROUP_OOM'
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

def child_args(high,maximum,t0,fd,e):
    ap=['systemd-run','--user','--wait','--pipe','--unit='+UNIT.removesuffix('.service'),
        '--service-type=exec','-p','MemoryHigh='+str(high),'-p','MemoryMax='+str(maximum),
        '-p','MemorySwapMax=0','-p','CPUQuota=200%','-p','Nice=10','-p','IOWeight=25',
        '-p','RuntimeMaxSec=560','-p','TimeoutStopSec=5','-p','KillMode=control-group',
        '-p','OOMPolicy=kill','-p','Restart=no','-p','SendSIGKILL=yes','-p','FinalKillSignal=SIGKILL',
        '-p','UMask=0077','-p','WorkingDirectory='+str(HERE)]
    for k,v in e.items():ap+=['--setenv='+k+'='+v]
    return ap+[str(PY),'-Bu',str(HERE/'launch.py'),'--supervise',REF]

def run():
    t0=time.monotonic()
    fd=int(os.environ['MMD_GPU_LOCK_FD'])
    assert os.path.samefile(f'/proc/self/fd/{fd}',LOCK)
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    e=dict(MMD_CODINO_DISPATCH_PID=str(os.getpid()),MMD_CODINO_DISPATCH_FD=str(fd),
           MMD_CODINO_DISPATCH_TICKS=startticks(os.getpid()), MMD_CODINO_AUTH=REF,
           MMD_CODINO_GPU_T0=str(t0),CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',
           OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    os.environ.update(e)
    lease()
    pre=None
    p=None
    high=maximum=None
    launched=False; timed=False; rc=None; error=None; blocked=False; recovered=None; inner=None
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
        high,maximum=caps(pre['MemAvailable_bytes'])
        p=subprocess.Popen(child_args(high,maximum,t0,fd,e))
        launched=True
        rc=p.wait(timeout=max(.1,t0+WORK_SECONDS-time.monotonic()))
    except subprocess.TimeoutExpired as ex:
        timed=True;error=str(ex)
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
        else:code,kind=0,reason(rc,st,timed,inner,attempts)
        result=dict(outcome='COMPLETE' if kind=='ADMITTED' else 'ENGINEERING_FAILURE',outcome_scope='GPU_ADMISSION_ONLY',
               exit_code=0 if kind=='ADMITTED' else 1,dispatch_exit_code=code,failure_reason=None if kind=='ADMITTED' else kind,
               service_result=st,service_returncode=rc,service_receipt=inner,probe_attempts=attempts,error=error,
               cgroups=sorted(cgroups),memory_high=high,memory_max=maximum,swap_max=0,
               gpu_entry=pre,gpu_recovered=recovered,independent_task_may_continue=not blocked,
               lock_held_for_unverified_cgroup=quarantine,
               actual_lock_s=time.monotonic()-t0,hard_cap_s=GPU_SECONDS,test1000_read=False,h600_read=False)
        write_terminal(OUT,result)
        if quarantine:
            retain_until_empty(discover,cgroups)
            result.update(lock_held_for_unverified_cgroup=False,actual_lock_s=time.monotonic()-t0)
            write_terminal(OUT,result)
    return code

if __name__=='__main__':
    assert sys.argv[1:]==[REF]
    sys.exit(run())
