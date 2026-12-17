"""Release through existing durable FIFO and shared GPU lock."""
import json,os,sys,subprocess,time,signal
from pathlib import Path
from run import ROOT,DENSE,read,save
HERE=ROOT/'runs/research/astra-edge-memory-prep-20261217a/v1'
RUN=ROOT/'runs/research/astra-edge-memory-20261217a'
OUT=RUN/'result'
PY=ROOT/'.r45-envs/ltdetr/bin/python'
PROD=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
REF='Sentinel_60f6b27a7f848191b86f170896e36389'
UNIT='mmd-'+RUN.name

def job(active):
    return dict(id=RUN.name,cwd=str(HERE),gpu=False,
                directory=str(RUN/'fifo'),terminal_receipt='result/complete.json',
                authorized=active,authorization=REF if active else 'HOLD',
                stages=[dict(name='paired',argv=['/usr/bin/systemd-run','--user','--wait','--pipe','--collect',
                '--unit='+UNIT,'--service-type=exec','-p','MemoryMax=10G','-p','MemorySwapMax=0',
                '-p','CPUQuota=200%','-p','Nice=10','-p','IOWeight=25','-p','RuntimeMaxSec=4500',
                '-p','TimeoutStopSec=10','-p','UMask=0077','-p','WorkingDirectory='+str(HERE),
                str(PY),'-Bu',str(HERE/'launch.py'),'--supervise',REF if active else 'HOLD'])])

def supervise():
    sys.path.insert(0,str(DENSE))
    from train_admission import acquire_gpu_lock
    t0=time.monotonic()
    cg=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::')[-1].lstrip('/')
    assert cg.name.startswith(UNIT), 'requires dedicated FIFO service'
    OUT.mkdir(parents=True,exist_ok=False)
    env={**os.environ,**{k:'1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
                                          'NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS')},
         'HF_HUB_OFFLINE':'1','MMD_EDGE_RELEASE':REF}
    r=dict(outcome='ENGINEERING_STOP',approval=REF,gpu_s=0.,exit_code=1,test1000_read=False)
    def resources():
        st=dict(line.split() for line in (cg/'cpu.stat').read_text().splitlines())
        return dict(cpu_s=int(st['usage_usec'])/1e6,wall_s=time.monotonic()-t0,
                    ram_bytes=int((cg/'memory.peak').read_text()),
                    disk_bytes=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()))
    def call(args,g=None,fd=None):
        p=subprocess.Popen(list(map(str,args)),start_new_session=True,
                           env={**env,'CUDA_VISIBLE_DEVICES':'0' if fd is not None else ''},
                           pass_fds=(fd,) if fd is not None else ())
        try:
            while p.poll() is None:
                rr=resources()
                if ((g is not None and time.monotonic()-g>=2088) or
                    rr['wall_s']>=4485 or rr['cpu_s']>=5385 or rr['disk_bytes']>=4*(1<<30)):
                    raise RuntimeError('budget stop '+str(rr))
                time.sleep(.5)
            if p.returncode!=0:raise RuntimeError(f'{r["stage"]} exit {p.returncode}')
        finally:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGTERM)
                try:p.wait(timeout=4)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
    try:
        r['stage']='gpu_pair'
        fd,_=acquire_gpu_lock()
        start=time.monotonic()
        try:call([PY,'-Bu',HERE/'run.py','gpu',OUT,str(fd)],start,fd)
        finally:os.close(fd);r['gpu_s']=time.monotonic()-start
        r['stage']='e05_cpu'
        call([PY,'-Bu',HERE/'run.py','score',OUT])
        native=read(OUT/'native_scores.json')
        endpoints={}
        for mode in ('T','L'):
            r['stage']='cpu_pool:'+mode
            stage=OUT/mode
            pool=stage/'fixed_pool'
            call([PROD,'-Bu',DENSE/'fixed_pool.py','--root',ROOT,'--input-run',stage,'--out',pool,'--workers','1'])
            endpoints[mode]=read(pool/'complete.json')['pools']
        vals={}
        for key in ('P2E2','P13E2'):
            vals[key]={mode:endpoints[mode][key]['dense_pct']['mAP50-95'] for mode in ('T','L')}
            p=endpoints['T'][key]['reference_pct']['mAP50-95']
            assert p==endpoints['L'][key]['reference_pct']['mAP50-95']
            vals[key]['parent']=p
            vals[key]['vs_parent_pp']=vals[key]['T']-p
            vals[key]['vs_L_pp']=vals[key]['T']-vals[key]['L']
        r.update(outcome='COMPLETE',exit_code=0,stage='complete',
                 native_ap_pct=native,pools_mAP_pct=vals,
                 observation='PRODUCTION_REVIEW' if all(v['vs_parent_pp']>0 and v['vs_L_pp']>0 for v in vals.values()) else 'NO_DUAL_POOL_INCREMENT')
    except Exception as e:
        r['error']=repr(e)
        raise
    finally:
        r.update(resources())
        save(OUT/'complete.json',r)

if __name__=='__main__':
    a=sys.argv[1:]
    if a==['--draft']:print(json.dumps(job(False),indent=2))
    elif a==['--release-spec',REF]:print(json.dumps(job(True),indent=2))
    elif a==['--supervise',REF] and __debug__:supervise()
    else:raise SystemExit('No recovery spec without owner approval')
