"""One approved evaluation task. Reuse the installed queue and its actual GPU lock."""
import fcntl, json, os, resource, shutil, signal, subprocess, sys, time
from pathlib import Path
from h2_h600 import WEIGHT, j, put, sha

APPROVAL='Sentinel_3831bc3d4f2081918d3d96b678c44a28'
ID='astra-h2detr-h600-eval-20261218a'
ROOT=Path('/home/luqie/projects/mmd')
HERE=Path(__file__).resolve().parent
RUN=ROOT/'runs/research'/ID
OUT=RUN/'result'
PY=ROOT/'.r45-envs/ltdetr/bin/python'
PROD=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
GPU=300
CPU=1500
WALL=2100
RESERVED=5
DISK=512*(1<<20)
PREP=53.21 # 10.05 synthetic + 10.30 real-image + 32.86 scorer check
PREP_WALL=54.16 # 10.31 + 10.34 + 33.51

def spec():
    return dict(id=ID,authorized=True,authorization=APPROVAL,cwd=str(ROOT),gpu=False,directory=str(RUN/'fifo'),
        terminal_receipt='result/complete.json',stages=[dict(name='h600-native-fixed-c3',
        argv=['/usr/bin/systemd-run','--user','--wait','--pipe','--collect','--unit=mmd-'+ID,
              '--service-type=exec','-p','MemoryMax=7G','-p','MemorySwapMax=0','-p','CPUQuota=100%',
              '-p','Nice=10','-p','IOWeight=35','-p','RuntimeMaxSec=2040','-p','TimeoutStopSec=5','-p','UMask=0077',
              '-p','WorkingDirectory='+str(ROOT),str(PY),'-Bu',str(HERE/'dispatch.py'),'run',APPROVAL])])

def main():
    assert __debug__ and sys.argv[2]==APPROVAL and Path.cwd()==ROOT
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    cg=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().split('::')[1].strip().lstrip('/')
    assert cg.name=='mmd-'+ID+'.service'
    assert int((cg/'memory.max').read_text())==7*(1<<30) and (cg/'memory.swap.max').read_text().strip()=='0'
    for row in (HERE/'runtime.SHA256SUMS').read_text().splitlines():
        d,p=row.split(maxsplit=1);assert sha(HERE/p)==d,p
    a=time.monotonic()
    OUT.mkdir(mode=0o700,exist_ok=False,parents=True)
    for n in ('upstream.seal.json','native.spec.json','cpu-smoke.json','scorer-probe.json'):
        shutil.copyfile(HERE/'train-image-smoke'/n,OUT/n)
    r=dict(outcome='ENGINEERING_STOP',stage='init',exit_code=1,approval=APPROVAL,weights_sha256=WEIGHT,
           gpu_seconds=0.,cpu_preflight_seconds=PREP,wall_preflight_seconds=PREP_WALL,
           GPU_lock_released=False,Test1000_read=False)
    cpu0=int(dict(s.split() for s in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
    def costs():
        cu=int(dict(s.split() for s in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6-cpu0
        return dict(cpu_seconds=cu,wall_seconds=time.monotonic()-a,
            mem_peak_bytes=int((cg/'memory.peak').read_text()),
            disk_bytes=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()))
    def child(interp,mode,args=(),fd=None,stop=None):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='0' if fd is not None else '',
           OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
           HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
        cmd=[str(interp),'-Bu',str(HERE/'h2_h600.py'),mode,'--out',str(OUT),*args]
        with (OUT/(mode+'.log')).open('xb') as log:
            p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
                 pass_fds=() if fd is None else (fd,),start_new_session=True)
            try:
                while p.poll() is None:
                    c=costs()
                    if (stop is not None and time.monotonic()>=stop) or c['cpu_seconds']+PREP>=CPU-3 or \
                         c['wall_seconds']+PREP_WALL>=WALL-8 or c['disk_bytes']>=DISK-8*(1<<20):
                        raise RuntimeError(('frozen resource limit',mode,c))
                    time.sleep(.3)
                if p.returncode:raise RuntimeError(f'{mode} exit {p.returncode}, see distinct log')
            finally:
                if p.poll() is None:
                    os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(timeout=2)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
    try:
        r['stage']='native-export'
        p=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
        fd=os.open(p,os.O_RDWR)
        try:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            gt=time.monotonic()
            try:
                child(PY,'export',('--gpu-fd',str(fd),'--deadline',str(gt+GPU-7),'--reserved-gib',str(RESERVED)),
                    fd=fd,stop=gt+GPU-4)
                nc=j(OUT/'native.receipt.json')
                assert nc['weights']==WEIGHT and nc['images']==600 and sha(OUT/'native.json.gz')==nc['raw_sha256']
                assert time.monotonic()-gt<GPU-1
            finally:
                r['gpu_seconds']=time.monotonic()-gt
        finally:
            os.close(fd)
            r['GPU_lock_released']=True
        r['stage']='locked-h600-fixed-scoring'
        child(PROD,'score')
        r['score_sha256']=sha(OUT/'metrics.json')
        assert j(OUT/'metrics.json')['outcome']=='FORMAL_COMPLETE'
        r.update(outcome='FORMAL_COMPLETE',exit_code=0,stage='complete')
    except Exception as e:
        r['error']=repr(e)
        raise
    finally:
        r.update(costs())
        r['cumulative_cpu_seconds']=r['cpu_seconds']+PREP
        r['cumulative_wall_seconds']=r['wall_seconds']+PREP_WALL
        put(OUT/'complete.json',r)

if __name__=='__main__':
    if sys.argv[1:]==['spec',APPROVAL]:
        print(json.dumps(spec(),indent=2))
    elif sys.argv[1:]==['run',APPROVAL]:
        main()
    else:
        raise SystemExit('expected exact approved action')
