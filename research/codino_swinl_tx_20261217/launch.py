"""Single original persistent FIFO entry; authorization scoped to 600s admission."""
import json,sys,os,subprocess,signal,time
from pathlib import Path
from fit import ROOT,HERE,REF,sha,save
PY=ROOT/'.r45-envs/ltdetr/bin/python'
RUN=ROOT/'runs/research/astra-codino-admission-20261217a'
OUT=RUN/'result'
UNIT='mmd-'+RUN.name
def spec(yes):
    return dict(id=RUN.name,authorized=yes,authorization=REF if yes else 'HOLD',cwd=str(HERE),gpu=False,
       directory=str(RUN/'fifo'),terminal_receipt='result/complete.json',
       stages=[dict(name='admission',argv=['/usr/bin/systemd-run','--user','--wait','--pipe','--collect',
       '--unit='+UNIT,'--service-type=exec','-p','MemoryMax=9G','-p','MemoryHigh=7G','-p','MemorySwapMax=0',
       '-p','CPUQuota=200%','-p','Nice=10','-p','IOWeight=25','-p','RuntimeMaxSec=680',
       '-p','TimeoutStopSec=10','-p','UMask=0077','-p','WorkingDirectory='+str(HERE),str(PY),'-Bu',
       str(HERE/'launch.py'),'--supervise',REF if yes else 'HOLD'])])
def superv():
    sys.path.insert(0,str(ROOT/'runs/research/astra-dense1400-20261217a'))
    from train_admission import acquire_gpu_lock
    cg=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::')[-1].lstrip('/')
    assert cg.name.startswith(UNIT)
    admission=json.loads((HERE/'cpu-admission.json').read_text())
    assert admission['status']=='PASS' and admission['cuda_initialized'] is False
    # Verify the actual staged code, not a conventional external wheel.
    for n in ('fit.py','launch.py','probe.py','ops_bridge.py'):
        s=next(x.split()[0] for x in (HERE/'SHA256SUMS').read_text().splitlines() if x.split()[-1]==n)
        assert sha(HERE/n)==s
    a=time.monotonic()
    OUT.mkdir(exist_ok=False,parents=True)
    r=dict(outcome='ENGINEERING_STOP',approval=REF,test1000_read=False,h600_read=False,exit_code=1)
    def cost():
        x=dict(s.split() for s in (cg/'cpu.stat').read_text().splitlines())
        return dict(cpu_s=int(x['usage_usec'])/1e6,wall_s=time.monotonic()-a,
           mem_peak=int((cg/'memory.peak').read_text()),
           disk_bytes=sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()))
    try:
        lock,_=acquire_gpu_lock()
        g=time.monotonic()
        try:
            env={**os.environ,'CUDA_VISIBLE_DEVICES':'0','MMD_CODINO_GPU_T0':str(g),'MMD_CODINO_AUTH':REF,
               **dict.fromkeys(('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'),'1'),
               'HF_HUB_OFFLINE':'1'}
            p=subprocess.Popen([str(PY),'-Bu',str(HERE/'probe.py'),str(OUT),str(lock)],env=env,pass_fds=(lock,),start_new_session=True)
            try:
                while p.poll() is None:
                    m=cost()
                    if time.monotonic()-g>=587 or m['cpu_s']>=1150 or m['wall_s']>=665 or m['disk_bytes']>=2*(1<<30):
                        raise RuntimeError(('cumulative hard guard',m))
                    time.sleep(.5)
                if p.returncode:raise RuntimeError('probe process exit '+str(p.returncode))
            finally:
                if p.poll() is None:
                    os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(timeout=4)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
        finally:
            os.close(lock)
            r['actual_gpu_hold_s']=time.monotonic()-g
        result=json.loads((OUT/'probe.json').read_text())
        assert result['outcome']=='ADMITTED_NOT_LONG_TRAIN' and sha(OUT/'admission-model.pth')==result['probe_only_sha256']
        r.update(**result,exit_code=0)
    except Exception as e:
        r['error']=repr(e)
        raise
    finally:
        r.update(cost());save(OUT/'complete.json',r)
if __name__=='__main__':
    q=sys.argv[1:]
    if q==['--draft']:print(json.dumps(spec(False),indent=2))
    elif q==['--release-spec',REF]:print(json.dumps(spec(True),indent=2))
    elif q==['--supervise',REF] and __debug__:superv()
    else:raise SystemExit('Expected release for 10-minute admission only')
