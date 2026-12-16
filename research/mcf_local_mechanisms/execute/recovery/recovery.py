"""One CPU-only recovery from sealed outputs, cumulative original DC-R budget."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import time

SRC=Path(__file__).resolve().parent
JOB=SRC.parent
ROOT=Path.cwd().resolve()
Q=ROOT/'runs/ops/training-queue/state.json'
OLD=ROOT/'runs/research/mcf-dcr-20261216a'
DEP='k-ecdet1400-realhs-20261216a-receipt-resume'
UNIT='mmd-mcf-dcr-score-recovery-20261216a.service'
PY=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
AUTH='Sentinel_a602ad6ac1cc8191bb63e30afda8c0ef'
OLD_RE='124d9899a9571796e00b4454e534816ea89183a031e04c06a7a8f10435f90918'
FROZEN_SCORE='9cdc1b226f0bce6ed90efdf6ee0d17db8c58a47473c859c9a7ec3ceef41beb90'
MEM=7<<30
DISK=1<<30
# Deliberately charge unmetered read-only diagnostic/staging conservatively; not a measurement.
RESERVE_CPU,RESERVE_WALL=60,120
CPU, WALL=1500.,2280.

def j(p):return json.loads(p.read_text())
def sha(p):
    d=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):d.update(b)
    return d.hexdigest()
def write(p,d):
    q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');q.replace(p)
def charge():
    old=OLD/'complete.json'
    assert sha(old)==OLD_RE
    d=j(old)
    assert d['status']=='ENGINEERING_STOP' and d['failed_stage']=='score'
    caps=(CPU-float(d['cpu_core_s'])-RESERVE_CPU,WALL-float(d['wall_s'])-RESERVE_WALL)
    assert min(caps)>10
    return d,caps
def ready():
    r=j(SRC/'source.json')
    assert r['authorization']==AUTH
    for n,s in r['files'].items():assert sha(SRC/n)==s,n
    assert sha(SRC/'score.py')==sha(OLD/'source/score.py')==FROZEN_SCORE
    return r['impl']
def inputs():
    out={}
    for k in ('D','V'):
        here=JOB/k
        assert here.resolve()==OLD/k
        got=j(here/'complete.json')
        cp=sha(here/'final-ema.pth')
        rows=sha(here/'native.json.gz')
        train=j(here/'train.json')
        assert train['updates']==700 and train['ema']==700 and got['images']==700 and got['exit_code']==0
        assert rows==got['sha'] and cp==got['checkpoint_sha']==train['sha']
        out[k]=dict(checkpoint=cp,rows=rows,count=got['rows'])
    return out
def sysstate():
    rec=sp.check_output(['systemctl','--user','show',UNIT,'-p','ActiveState','-p','Result','-p','ExecMainStatus',
                          '-p','CPUUsageNSec','-p','MemoryPeak','-p','MemoryMax','-p','MemorySwapMax'],text=True,timeout=6)
    return dict(z.split('=',1) for z in rec.splitlines() if '=' in z)
def dispatch():
    impl=ready();prev,caps=charge()
    q=j(Q)
    tasks={t['spec']['id']:t['status'] for t in q['tasks']}
    assert tasks.get(DEP) in ('done','skipped','cancelled'),(DEP,tasks.get(DEP))
    assert tasks['mcf-dcr-20261216a']=='done'
    if (JOB/'invoked').exists():
        st=sysstate()
        if st.get('ActiveState') in ('active','activating','deactivating'):raise RuntimeError('existing service active; do not duplicate')
        assert (JOB/'gate.json').exists() or (JOB/'complete.json').exists(),'interrupted; no auto-retry'
        return
    with (JOB/'invoked').open('x') as f:f.write(AUTH+' '+impl+'\n')
    cmd=['systemd-run','--user','--wait','--unit='+UNIT,
         '--working-directory='+str(ROOT),'--property=Type=exec',f'--property=RuntimeMaxSec={int(caps[1])-2}',
         '--property=MemoryMax=7G','--property=MemorySwapMax=0','--property=CPUAffinity=2',
         '--property=CPUQuota=100%','--property=Restart=no','--property=Nice=19','--property=IOSchedulingClass=idle',
         '--property=TimeoutStopSec=2','--property=KillMode=control-group','--property=UMask=0077',
         '--property=StandardOutput=append:'+str(JOB/'service.log'),'--property=StandardError=append:'+str(JOB/'service.log'),
         '--setenv=CUDA_VISIBLE_DEVICES=','--setenv=PYTHONDONTWRITEBYTECODE=1',
         '/usr/bin/python3','-Bu',str(SRC/'recovery.py'),'run']
    try:
        code=sp.run(cmd,timeout=caps[1]+7).returncode
        st=sysstate()
        assert st.get('ActiveState') not in ('active','activating','deactivating')
        p=JOB/'complete.json'
        info=j(p) if p.exists() else {}
        write(JOB/'gate.json',dict(returncode=code,service=st,complete_sha=sha(p) if p.exists() else None,
            status=info.get('status','ENGINEERING_STOP'),verdict=info.get('verdict')))
    except Exception as e:
        st=sysstate()
        write(JOB/'gate.json',dict(status='ENGINEERING_STOP',reason=repr(e),service=st))
        if st.get('ActiveState') in ('active','activating','deactivating'):raise
    print((JOB/'gate.json').read_text(),flush=True)
def run():
    start=time.monotonic(); impl=ready(); old,caps=charge()
    cg=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::')[1].lstrip('/')
    def num(p):return int((cg/p).read_text().strip())
    def cores():return int(dict(x.split() for x in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
    def disk():return sum(max(x.stat().st_size,x.stat().st_blocks*512) for base in (OLD,JOB)
                          for x in base.rglob('*') if x.is_file() and not x.is_symlink())
    def guard():
        assert cores()<caps[0]-2,'cumulative CPU hard cap'
        assert time.monotonic()-start<caps[1]-2,'cumulative service wall cap'
        assert disk()<DISK-2**20,'cumulative disk cap'
    with (JOB/'attempt').open('x') as f:f.write(impl+'\n')
    assert num('memory.max')==MEM and num('memory.swap.max')==0
    progress=[]; state='ENGINEERING_STOP'; error=None; verdict=None
    inp=inputs()
    try:
        env=os.environ.copy()
        env.update({k:'1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS')})
        env.update(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',NUMBA_CACHE_DIR=str(JOB/'cache'))
        for script in ('anchor','score'):
            guard()
            if script=='score':assert j(JOB/'anchor.json')['passed']
            mark=dict(step=script,start=time.monotonic()-start,cpu_start=cores())
            nums=[str(PY),'-Bu',str(SRC/(script+'.py'))]
            with (JOB/(script+'.log')).open('xb') as f:
                p=sp.Popen(nums,stdout=f,stderr=sp.STDOUT,env=env,start_new_session=True)
                try:
                    while p.poll() is None:
                        guard();time.sleep(.2)
                finally:
                    if p.poll() is None:
                        os.killpg(p.pid,signal.SIGTERM)
                        try:p.wait(.25)
                        except sp.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait(1)
                    mark.update(rc=p.returncode,elapsed=time.monotonic()-start,cpu=cores())
                    progress.append(mark);write(JOB/'stages.json',progress)
            assert p.returncode==0,(script,p.returncode)
        assert inp==inputs()
        guard()
        verdict=j(JOB/'result.json')['verdict']
        assert verdict in ('STOP','REQUEST_INDEPENDENT_CONFIRMATION')
        state='COMPLETE'
    except BaseException as e:
        error=repr(e)
    finally:
        u=cores(); w=time.monotonic()-start; mem=num('memory.peak')
        rece=dict(status=state,reason=error,verdict=verdict,first_attempt_sha=OLD_RE,source=impl,
             recovery_cpu_core_s=u,recovery_wall_s=w,recovery_gpu_s=0,
             total_cpu_measured=old['cpu_core_s']+u,total_wall_measured=old['wall_s']+w,
             total_cpu_charged=old['cpu_core_s']+u+RESERVE_CPU,total_wall_charged=old['wall_s']+w+RESERVE_WALL,
             total_gpu_lock_s=old['gpu_lock_s'],ram_peak=max(mem,old['memory_peak']),
             swap_peak=num('memory.swap.peak'),disk_bytes=disk(),stages=progress,sealed=inp)
        write(JOB/'complete.json',rece);print(rece,flush=True)
    return 0 if state=='COMPLETE' else 1
if __name__=='__main__':sys.exit({'dispatch':dispatch,'run':run}[sys.argv[1]]())
