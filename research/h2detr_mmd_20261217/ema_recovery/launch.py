"""Original durable TX FIFO + shared GPU lock, fixed 120 minute aggregate ceiling."""
import json,os,sys,subprocess,time,signal,math
from pathlib import Path
from fit import ROOT,HERE,sha,save_json
OUT=ROOT/'runs/research/astra-h2detr-ema-recovery-20261217a/result'
PRIOR=ROOT/'runs/research/astra-h2detr-20261217a/result/complete.json'
PRIOR_SHA='1a8aa64dca99474ec7885b4d089d0d82e5784c3c60c826884cddd8bfeaf00ceb'

def spent():
    assert sha(PRIOR)==PRIOR_SHA
    source=json.loads(PRIOR.read_text())
    assert source['outcome']=='ENGINEERING_STOP' and source['stage']=='gpu_admission_training'
    return {k:source[k] for k in ('gpu_s','cpu_s','wall_s','disk_bytes')}
PY=ROOT/'.r45-envs/ltdetr/bin/python'
DENSE=ROOT/'runs/research/astra-dense1400-20261217a'
RUN=OUT.parent
REF='Sentinel_5fa7eece7e6c81918e95e0325ec9c3f8'
UNIT='mmd-'+RUN.name

def spec(release):
    return dict(id=RUN.name,authorized=release,authorization=REF if release else 'HOLD',
      cwd=str(HERE),gpu=False,directory=str(RUN/'fifo'),terminal_receipt='result/complete.json',
      stages=[dict(name='train',argv=['/usr/bin/systemd-run','--user','--wait','--pipe','--collect','--unit='+UNIT,
             '--service-type=exec','-p','MemoryMax=10G','-p','MemorySwapMax=0','-p','CPUQuota=200%',
             '-p','Nice=8','-p','IOWeight=35','-p','RuntimeMaxSec='+str(int(7500-spent()['wall_s'])),'-p','TimeoutStopSec=10',
             '-p','UMask=0077','-p','WorkingDirectory='+str(HERE),str(PY),'-Bu',str(HERE/'launch.py'),
             '--supervise',REF if release else 'HOLD'])])

def run():
    sys.path.insert(0,str(DENSE))
    from train_admission import acquire_gpu_lock
    cg=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::')[-1].lstrip('/')
    assert cg.name.startswith(UNIT)
    cpu=json.loads((HERE/'cpu-admission.json').read_text())
    assert cpu['variant']=='M' and cpu['status']=='PASS'
    typ=json.loads((HERE/'ema-regression.json').read_text())
    assert typ['status']=='PASS' and typ['parent_sha256']==cpu['parent_sha256']
    assert typ['native_nonfloat_parameters']==['decoder.reg_scale'] and not typ['cuda_initialized']
    for name in ['fit.py','train.py','launch.py','ema-regression.json','upstream/engine/h2detr/criterion.py','upstream/engine/h2detr/matcher.py']:
        dig=next(v.split()[0] for v in (HERE/'SHA256SUMS').read_text().splitlines() if v.split()[-1]==name)
        assert sha(HERE/name)==dig
    old=spent()
    start=time.monotonic()
    OUT.mkdir(exist_ok=False,parents=True)
    r=dict(outcome='ENGINEERING_STOP',stage='gpu_admission_training',approval=REF,exit_code=1,gpu_s=0.,
        h600_read=False,test1000_read=False,prior_consumption=old,prior_receipt_sha256=PRIOR_SHA)
    def cost():
        cs=dict(s.split() for s in (cg/'cpu.stat').read_text().splitlines())
        return dict(cpu_s=int(cs['usage_usec'])/1e6,wall_s=time.monotonic()-start,
               mem_peak_bytes=int((cg/'memory.peak').read_text()),
               disk_bytes=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()))
    try:
        fd,_=acquire_gpu_lock()
        gt=time.monotonic()
        try:
            env={**os.environ,'CUDA_VISIBLE_DEVICES':'0','MMD_H2_AUTH':REF,
              'MMD_H2_LOCK_START':str(gt),'MMD_H2_GPU_CAP_SECONDS':str(7200-old['gpu_s']),'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
              'OPENBLAS_NUM_THREADS':'1','HF_HUB_OFFLINE':'1','NUMEXPR_NUM_THREADS':'1'}
            p=subprocess.Popen([str(PY),'-Bu',str(HERE/'train.py'),str(OUT),str(fd)],
                               start_new_session=True,pass_fds=(fd,),env=env)
            try:
                while p.poll() is None:
                    m=cost()
                    if (time.monotonic()-gt+old['gpu_s']>=7188 or m['wall_s']+old['wall_s']>=7480
                        or m['cpu_s']+old['cpu_s']>=10780 or m['disk_bytes']+old['disk_bytes']>=4*(1<<30)):
                        raise RuntimeError('cumulative resource stop '+str(m))
                    time.sleep(.5)
                if p.returncode:raise RuntimeError('train.py exit '+str(p.returncode))
            finally:
                if p.poll() is None:
                    os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(timeout=4)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
        finally:
            os.close(fd)
            r['gpu_s']=time.monotonic()-gt
        m=json.loads((OUT/'train_complete.json').read_text())
        assert sha(OUT/'final_ema.pth')==m['final_ema_sha256']
        assert m['outcome']=='TRAIN_ASSET_READY'
        r.update(**m,stage='complete',exit_code=0)
    except Exception as exc:
        r['error']=repr(exc)
        raise
    finally:
        r.update(cost())
        r['cumulative']={k:r[k]+old[k] for k in old}
        save_json(OUT/'complete.json',r)
if __name__=='__main__':
    a=sys.argv[1:]
    if a==['--draft']:print(json.dumps(spec(False),indent=2))
    elif a==['--release-spec',REF]:print(json.dumps(spec(True),indent=2))
    elif a==['--supervise',REF] and __debug__:run()
    else:raise SystemExit('expected owner release')
