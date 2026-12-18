"""Existing single FIFO/systemd bridge; no CLI path starts training."""
import fcntl,json,os,signal,subprocess,sys,time
from pathlib import Path
from extension import ROOT,RUN,THIS,OUT,PREP,AUTHOR,LOCK,put,read,sha
ID=RUN.name
UNIT='mmd-'+ID
GPU=360.
CPU=840.
WALL=1500.
DISK=int(.35*(1<<30))
PY=ROOT/'.r45-envs/ltdetr/bin/python'
PROD=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
CPU_LOCK=ROOT/'runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock'

def spec():
    return dict(id=ID,authorized=True,authorization=AUTHOR,cwd=str(ROOT),gpu=False,
        directory=str(RUN/'fifo'),terminal_receipt='result/complete.json',
        stages=[dict(name='native_reserve_extension_and_mature_s0',
         argv=['/usr/bin/systemd-run','--user','--wait','--pipe','--collect','--unit='+UNIT,
           '--service-type=exec','-p','MemoryMax=6G','-p','MemorySwapMax=0','-p','CPUQuota=100%',
           '-p','Nice=10','-p','IOWeight=28','-p','RuntimeMaxSec=1480','-p','TimeoutStopSec=6',
           '-p','KillMode=control-group','-p','OOMPolicy=kill','-p','UMask=0077','-p','WorkingDirectory='+str(ROOT),
           str(PY),'-Bu',str(THIS/'control.py'),'service',AUTHOR])])

def gpu_state_free():
    v=subprocess.check_output(['/usr/bin/nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],
                               text=True,timeout=3)
    return not v.strip()

def service():
    assert __debug__ and sys.argv[2:]==[AUTHOR] and Path.cwd()==ROOT
    for x in (THIS/'SHA256SUMS').read_text().splitlines():
        h,p=x.split(maxsplit=1);assert h==sha(THIS/p),p
    group=Path('/proc/self/cgroup').read_text().strip().split('::')[-1].lstrip('/')
    cg=Path('/sys/fs/cgroup')/group
    assert cg.name==UNIT+'.service' and (cg/'memory.swap.max').read_text().strip()=='0'
    assert int((cg/'memory.max').read_text())==6*(1<<30)
    a=time.monotonic()
    OUT.mkdir(mode=0o700,parents=True,exist_ok=False)
    prep=read(PREP/'complete.json')
    pc=prep['cpu_s']+prep['original_audit_measured_cpu_s']; pw=prep['wall_s']+prep['original_audit_measured_wall_s']
    def cpu():
        x=dict(s.split() for s in (cg/'cpu.stat').read_text().splitlines())
        return int(x['usage_usec'])/1e6
    initial=cpu()
    def cost():
        return dict(cpu_s=cpu()-initial,wall_s=time.monotonic()-a,
            mem_peak_bytes=int((cg/'memory.peak').read_text()),new_disk_bytes=sum(f.stat().st_size for root in (OUT,PREP) for f in root.rglob('*') if f.is_file()))
    def guard():
        c=cost()
        if c['wall_s']+pw>=WALL-10 or c['cpu_s']+pc>=CPU-4 or c['new_disk_bytes']>=DISK-4*(1<<20):
            raise RuntimeError(('frozen resource cap',c))
    r=dict(outcome='ENGINEERING_STOP',stage='init',exit_code=1,approval=AUTHOR,
           gpu_lock_s=0.,Test1000_read=False,training=False,h600_fit=False,stages=[],gpu_clean_proved=False)
    def child(label,python,args,fd=None,deadline=None):
        b=time.monotonic(); c=cpu(); err=None
        e={**os.environ,'CUDA_VISIBLE_DEVICES':'0' if fd is not None else '',
           'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1',
           'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONPATH':str(ROOT)}
        if fd is not None:e.update(MMD_GPU_LOCK_FD=str(fd),MMD_B2_DEADLINE=str(deadline))
        cmd=[str(python),'-Bu',*map(str,args)]
        with (OUT/(label+'.log')).open('xb') as f:
            p=subprocess.Popen(cmd,cwd=ROOT,env=e,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,
                pass_fds=() if fd is None else (fd,))
            try:
                while p.poll() is None:
                    guard()
                    if deadline and time.monotonic()>=deadline-2:raise TimeoutError('GPU deadline')
                    time.sleep(.3)
                if p.returncode:raise RuntimeError(f'{label} exit {p.returncode}; see stage log')
            except BaseException as ex:
                err=repr(ex)
                raise
            finally:
                if p.poll() is None:
                    os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(timeout=1.5)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                r['stages'].append(dict(stage=label,exit_code=p.returncode,wall_s=time.monotonic()-b,cpu_s=cpu()-c,error=err))
    try:
        r['stage']='locked_forward'
        fd=os.open(LOCK,os.O_RDWR)
        try:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            gg=time.monotonic()
            assert gpu_state_free(),'shared GPU not clean at acquisition'
            try:
                deadline=gg+GPU-5
                child('D-A-original-H229',PY,(THIS/'extension.py','D',AUTHOR),fd,deadline)
                child('Dense-B2-guidance-H229',PY,(THIS/'extension.py','reserve',AUTHOR),fd,deadline)
            finally:
                r['gpu_lock_s']=time.monotonic()-gg
                r['gpu_clean_proved']=gpu_state_free()
                r['gpu_lock_s']=time.monotonic()-gg
                assert r['gpu_clean_proved'],'CUDA exit not established'
        finally:os.close(fd)
        assert r['gpu_lock_s']<=GPU
        r['stage']='sealed_cpu_s0'
        cpu_fd=os.open(CPU_LOCK,os.O_RDWR|os.O_CREAT,0o600)
        try:
            while True:
                try:fcntl.flock(cpu_fd,fcntl.LOCK_EX|fcntl.LOCK_NB); break
                except BlockingIOError:guard();time.sleep(3)
            os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
            child('mature-S0-four-plus-REF',PROD,(THIS/'score.py',AUTHOR))
        finally:os.close(cpu_fd)
        assert read(OUT/'metrics.json')['outcome']=='FORMAL_COMPLETE'
        r.update(outcome='FORMAL_COMPLETE',stage='complete',exit_code=0,metrics_sha=sha(OUT/'metrics.json'))
    except BaseException as ex:
        r['error']=repr(ex)
    finally:
        r.update(cost())
        r['cpu_s_cumulative']=r['cpu_s']+pc;r['wall_s_cumulative']=r['wall_s']+pw
        r['prep_cpu_s']=pc;r['prep_wall_s']=pw
        # An ordinary research stop is not a successful AP result. Only the
        # dispatcher can advance independently once GPU exit actually proved.
        r['transport_exit_code']=0 if r['gpu_clean_proved'] else 1
        put(OUT/'complete.json',r)
    return r['transport_exit_code']
if __name__=='__main__':
    assert __debug__ and sys.argv[2:]==[AUTHOR]
    if sys.argv[1]=='spec':print(json.dumps(spec(),indent=2))
    elif sys.argv[1]=='service':sys.exit(service())
    else:raise SystemExit('unrecognized or unauthorized CLI')
