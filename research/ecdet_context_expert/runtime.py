"""Sealed, non-enrolling adapter to the existing native FIFO and CPU guard."""
import argparse
import fcntl
from importlib import util
import json,os,shutil,signal,subprocess as sp,sys,time
from pathlib import Path
from checkpoint import publish,sha
from fit import ARM,contract,PARENT,PROJECT_LOCK,check_assets

SOURCE=Path(__file__).resolve().parent
ROOT=Path.home()/'projects/mmd'
RUN_ID='ecdet-x-context-paired-20261219a'
OUT=ROOT/'runs/research'/RUN_ID
Q=ROOT/'runs/ops/training-queue/state.json'
GUARD=ROOT/'runs/ops/cpu-sidecar-guard-20261217a'
HOST=ROOT/'runs/ops/recovery-memory-v1-20261218a/admission.py'
CPUENV=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
GPUENV=ROOT/'.r45-envs/ltdetr/bin/python'
AUTH='Sentinel_e7a7762dcd6c8191807674b0af9cf0a5'
GPUUNIT='mmd-'+RUN_ID+'-gpu.service'
SCOREUNIT='mmd-'+RUN_ID+'-score.service'
LIMIT=contract()['proposed_hard_limit']
HIST=ROOT/'runs/research/astra-codetr-l6-b10-append-dual-20261218a'
CORE=ROOT/'runs/research/mature-replay-20261217a/joint/core.py'
G=1<<30


def rd(p):return json.loads(p.read_text())
def must(ok,reason):
    if not ok:raise RuntimeError(reason)
def checked(p,h):
    must(p.is_file() and sha(p)==h,'hash mismatch: '+str(p));return p
def mod(path,name):
    s=util.spec_from_file_location(name,path);m=util.module_from_spec(s);s.loader.exec_module(m);return m
def cout(*args,timeout=7):
    return sp.check_output(args,text=True,timeout=timeout)
def cg(pid='self'):
    return Path('/sys/fs/cgroup')/next(l[3:].lstrip('/') for l in Path(f'/proc/{pid}/cgroup').read_text().splitlines() if l.startswith('0::'))
def cgres(c):
    return dict(cpu_s=int(dict(x.split() for x in (c/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6,
                memory_peak=int((c/'memory.peak').read_text()),swap=int((c/'memory.swap.current').read_text()))
def size():
    seen={}
    for p in OUT.rglob('*'):
        if p.is_symlink() or not p.is_file():continue
        try:s=p.stat()
        except FileNotFoundError:continue
        seen[(s.st_dev,s.st_ino)]=s.st_size
    return sum(seen.values())
def checked_ready(tag):
    z=rd(checked(OUT/'ready.json',tag))
    must(z['approval']==AUTH and z['budget']==LIMIT and SOURCE==OUT/'source','wrong approved scope or deployment')
    for name,h in z['files'].items():checked(SOURCE/name,h)
    for name,h in z['asset_checks'].items():checked(ROOT/name,h)
    for name,h in z['cold_receipts'].items():checked(OUT/name,h)
    return z
def live_gpu():
    q=rd(Q)
    z=[r for r in q['tasks'] if r['spec']['id']==RUN_ID and r['status']=='running' and r['run_token']==os.environ.get('MMD_QUEUE_RUN_TOKEN')]
    f=q.get('release_fence') or {}
    must(len(z)==1 and f.get('id')==RUN_ID and f.get('token')==z[0]['run_token'] and
         z[0]['spec'].get('authorization')==AUTH,'not live approved exact native queue task')
    return z[0]
def gpu_child(root,out):
    unit=os.environ.get('MMD_EXPERT_GPUUNIT')
    must(root==ROOT and out==OUT and unit in (GPUUNIT,GPUUNIT.replace('.service','-r1.service'))
         and cg().name==unit and os.getenv('CUDA_VISIBLE_DEVICES')=='0',
         'outside exact service/GPU')
    r=live_gpu()
    fd=int(os.environ['MMD_EXPERT_PARENT_FD']); p=Path(f"/proc/{r['pid']}/fd/{fd}")
    must(os.path.samestat(p.stat(),(ROOT/PROJECT_LOCK).stat()) and
         int((cg()/'memory.max').read_text())<=LIMIT['memory_bytes']
         and int((cg()/'memory.swap.max').read_text())==0,'not the protected native lease')
def parent_verified(root,out):
    p=root/PARENT/'formal-final-20261209a/final.pth';s=p.stat()
    z=rd(out/'initialization-check.json')
    must(z['sha256']==contract()['initialization_file_sha256'] and z['bytes']==s.st_size and
         z['mtime_ns']==s.st_mtime_ns and z['inode']==s.st_ino and z['dev']==s.st_dev,'parent changed after full SHA')
    return z
def sha_init():
    check_assets(ROOT)
    p=ROOT/PARENT/'formal-final-20261209a/final.pth';a=p.stat();h=sha(p);b=p.stat()
    must(h==contract()['initialization_file_sha256'] and
         (a.st_size,a.st_ino,a.st_mtime_ns,a.st_dev)==(b.st_size,b.st_ino,b.st_mtime_ns,b.st_dev),'wrong initialization bytes')
    data=dict(sha256=h,bytes=b.st_size,inode=b.st_ino,mtime_ns=b.st_mtime_ns,dev=b.st_dev,full_sha=True,no_cuda=True)
    if (OUT/'initialization-check.json').exists():must(parent_verified(ROOT,OUT)==data,'stale initialization receipt')
    else:publish(OUT/'initialization-check.json',data)
    return data
def prep_debit():
    total=dict(active_wall_s=0.,cpu_core_s=0.)
    for f in OUT.glob('predeploy-*.json'):
        z=rd(f)
        total['active_wall_s']+=float(z['wall_s'])
        total['cpu_core_s']+=float(z['cpu_core_s'])
    return total
def accounted_cpu(unit_props, fallback):
    v=str(unit_props.get('CPUUsageNSec',''))
    return max(fallback,float(v)/1e9) if v.isdecimal() else fallback
def recover_debit():
    approval=rd(OUT/'gpu-recovery-approved.json')
    old=OUT/'gpu-terminal.json'
    d=rd(checked(old,approval['prior_terminal_sha']))
    # Native operator explicitly releases only a known recoverable software/IO
    # fault. No authorization here for nonfinites, OOM, budget or data drift.
    must(approval['authorization']==AUTH and approval['resume_scope']==RUN_ID
         and approval['failure_class']=='REPAIRABLE_ENTRY_OR_EXPORT_NOT_DATA_OR_BUDGET'
         and d['outcome']=='ENGINEERING_STOP' and d['gpu_release_safe']
         and d.get('measured_cpu_s') is not None,'not a recoverable released and charged native attempt')
    assert d['gpu_lock_s']>=0 and d['measured_cpu_s']>=0
    prior=OUT/'gpu-terminal-prior.json'
    os.link(old,prior);old.unlink()
    return dict(gpu=d['gpu_lock_s'],cpu=d['measured_cpu_s'],wall=d['active_wall_s']-d.get('prep_wall_s',0.))
def spec(tag):
    return dict(id=RUN_ID,directory=str(OUT/'fifo'),cwd=str(ROOT),gpu=True,authorized=True,authorization=AUTH,
        terminal_receipt=str(OUT/'gpu-terminal.json'),
        stages=[dict(name='paired_exact_ECDet_fit_and_native_exports',
                     argv=['/usr/bin/python3','-Bu',str(SOURCE/'runtime.py'),'gpu',tag],
                     resume_argv=['/usr/bin/python3','-Bu',str(SOURCE/'runtime.py'),'gpu-resume',tag])],
        env=dict(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'))
def properties(unit):
    p=sp.run(['systemctl','--user','show',unit,'-pActiveState','-pMainPID','-pControlPID','-pControlGroup',
      '-pCPUUsageNSec','-pExecMainStatus','-pResult'],capture_output=True,text=True,timeout=6)
    return dict(l.split('=',1) for l in p.stdout.splitlines() if '=' in l)
def drained(s):
    c=s.get('ControlGroup')
    e=(Path('/sys/fs/cgroup')/c.lstrip('/')/'cgroup.events') if c else None
    return (s.get('ActiveState') in ('inactive','failed') and s.get('MainPID')==s.get('ControlPID')=='0'
            and (e is None or not e.exists() or 'populated 0' in e.read_text().splitlines()))
def driver():
    return cout('nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits').split()
def svc(unit,env,props,python,action,args):
    a=['systemd-run','--user','--unit='+unit.removesuffix('.service'),'--working-directory='+str(ROOT)]
    if action=='gpu-inner':a+=['--wait','--pipe']
    defaults=['Type=exec','Nice=19','IOSchedulingClass=idle','UMask=0077','MemoryAccounting=yes',
              'CPUAccounting=yes','MemorySwapMax=0','KillMode=control-group','TimeoutStopSec=5s',
              'OOMPolicy=kill','Restart=no','TasksMax=32']
    ee=dict(PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',HF_HUB_OFFLINE='1',
            OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',NUMBA_NUM_THREADS='1',**env)
    return [*a,*['-p'+x for x in defaults+props],*['--setenv='+k+'='+str(v) for k,v in ee.items()],
            str(python),'-Bu',str(SOURCE/'runtime.py'),action,*args]

def gpu(tag,resuming=False):
    begin=time.monotonic()
    z=live_gpu();lock_seconds=max(0.,time.time()-z['started'])
    fd=int(os.environ['MMD_GPU_LOCK_FD'])
    must(z['spec']==spec(tag) and os.path.samestat(os.fstat(fd),(ROOT/PROJECT_LOCK).stat()) and not driver(),
         'unexpected spec or device occupied')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pdeb=prep_debit()
    rd0=checked_ready(tag);parent_verified(ROOT,OUT)
    audit=rd(OUT/'independent-review.json')
    must(audit['outcome']=='INDEPENDENT_PASS_ECDET_PAIRED_NATIVE_PRECHECK'
         and audit['source']==rd0['source'] and audit['ready_sha256']==tag
         and audit['fifo_spec_sha256']==sha(OUT/'fifo-spec.json'),'no independent exact precheck pass')
    d=recover_debit() if resuming else dict(gpu=0.,cpu=0.,wall=0.)
    unit=GPUUNIT.replace('.service','-r1.service') if resuming else GPUUNIT
    stop=begin+min(LIMIT['gpu_seconds']-d['gpu']-lock_seconds,LIMIT['wall_seconds']-d['wall']-pdeb['active_wall_s'])-12
    cpu_left=LIMIT['cpu_core_seconds']-pdeb['cpu_core_s']-d['cpu']
    rv=None;err=None
    try:
        host=mod(HOST,'same_recovery_host')
        with host.one_recovery_lease():
            host.await_low_pressure(check=lambda:must(time.monotonic()+120<stop,'no safe lease left'),
                receipt=lambda x:print('HOST',x,flush=True),timeout=15,memory_limit=9*G,minimum_memory=9*G,
                minimum_available=10*G,swap_limit=0,requested_swap=0)
            left=int(stop-time.monotonic())
            command=svc(unit,dict(CUDA_VISIBLE_DEVICES=0,MMD_QUEUE_RUN_TOKEN=z['run_token'],MMD_EXPERT_GPUUNIT=unit,
                MMD_EXPERT_PARENT_FD=fd,MMD_EXPERT_CUMULATIVE_DEADLINE=stop,MMD_EXPERT_CPU_LEFT=cpu_left),
                ['MemoryMax=9G','CPUQuota=200%','CPUAffinity=2 3',
                 'RuntimeMaxSec='+str(left),'LimitFSIZE='+str(2*G)],
                GPUENV,'gpu-inner',[tag])
            rv=sp.run(command,timeout=left+4).returncode
    except Exception as e:err=repr(e)
    finally:
        s=properties(unit)
        if not drained(s):
            sp.run(['systemctl','--user','stop',unit],timeout=7,check=False)
            s=properties(unit)
        safe=drained(s) and not driver()
        elapsed=time.monotonic()-begin+lock_seconds+d['gpu']
        cv=str(s.get('CPUUsageNSec',''))
        # If systemd could not seal CPU for a failed cgroup, no blind
        # recovery; the original failed attempt can still close honestly.
        actual_cpu=d['cpu']+float(cv)/1e9 if cv.isdecimal() else None
        rc=0 if rv==0 and safe and (OUT/'export-seal.json').is_file() and elapsed<=LIMIT['gpu_seconds'] else 1
        p=OUT/'gpu-terminal.json'
        publish(p,dict(outcome='COMPLETE' if rc==0 else 'ENGINEERING_STOP',exit_code=rc,service_exit=rv,
            error=err,gpu_lock_s=elapsed,gpu_release_safe=safe,cpu_service_properties=s,
            seal_sha=sha(OUT/'export-seal.json') if rc==0 else None,measured_cpu_s=actual_cpu,
            prior_cpu_s=d['cpu'],prep_cpu_s=pdeb['cpu_core_s'],prep_wall_s=pdeb['active_wall_s'],
            active_wall_s=elapsed-d['gpu']+d['wall']+pdeb['active_wall_s']))
    return rc if safe else 77

def gpu_inner(tag):
    from export_native import export
    gpu_child(ROOT,OUT);d=checked_ready(tag); cpu_start=time.monotonic()
    time_end=float(os.environ['MMD_EXPERT_CUMULATIVE_DEADLINE'])
    c=cg()
    # A real reserve remains for CPU scoring; consume no more than 55 core-min total.
    hard_cpu=float(os.environ['MMD_EXPERT_CPU_LEFT'])-540
    os.mkdir(OUT/'arms',mode=0o700) if not (OUT/'arms').exists() else None
    def guard():
        r=cgres(c)
        must(not r['swap'] and r['cpu_s']<hard_cpu-3 and time.monotonic()+8<time_end
             and size()<LIMIT['new_disk_bytes'],'combined GPU-stage CPU/time/storage budget')
        return r
    terminal={}
    def bounded(command,why):
        child=sp.Popen(command)
        try:
            while child.poll() is None:guard();time.sleep(4)
            must(child.wait()==0,why)
        finally:
            if child.poll() is None:child.terminate();child.wait(timeout=8)
    for arm in ARM:
        guard()
        p=OUT/f'permit-{arm}.json';out=OUT/'arms'/arm
        data=dict(arm=arm,scope=contract()['scope'],contract_sha256=d['files']['train_contract.json'],
            context_source_sha256=d['files']['context.py'],fit_source_sha256=d['files']['fit.py'],
            owner_approval=AUTH,output=str(out),fit_seconds=LIMIT['gpu_seconds'],explicit_gpu_authorization=True,
            expected_unit=GPUUNIT)
        if not p.exists():publish(p,data)
        else:must(rd(p)==data,'incorrect prior arm permit')
        if not (out/'complete.json').exists():
            command=[sys.executable,'-Bu',str(SOURCE/'fit.py'),'fit',str(ROOT),arm,str(out),str(p)]
            bounded(command,'fit failed; preserve rolling checkpoint')
        else:
            tr=rd(out/'complete.json')
            must(tr['fit_arm']==arm and tr['updates']==tr['ema']==1400 and tr['exit_code']==0
                and sha(out/'epoch-2.pth')==tr['checkpoint_sha256'],'not the exact already sealed endpoint')
    # Both arms' E2 endpoints survive even if either export later breaks.
    export_errors={}
    for arm in ARM:
        guard()
        out=OUT/'arms'/arm
        try:
            bounded([sys.executable,'-Bu',str(SOURCE/'export_native.py'),arm],
                    'native export failed; preserve checkpoint and completed export chunks')
            terminal[arm]=sha(out/'export.json')
        except Exception as e:
            guard()
            export_errors[arm]=repr(e)
    must(not export_errors,repr(export_errors))
    r=guard()
    publish(OUT/'export-seal.json',dict(outcome='TWO_TRUE_E2_H600_BANKS_SEALED',arms=terminal,
         resource=r,active_wall_s=time.monotonic()-cpu_start,updates=[1400,1400],ema_updates=[1400,1400],
         no_test1000=True,h600_labels_read=False))
    return 0

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('init-sha','spec','gpu','gpu-resume','gpu-inner','score-start','score-inner','score-resume','score-inner-resume'));p.add_argument('tag',nargs='?')
    a=p.parse_args()
    if a.mode=='init-sha':print(json.dumps(sha_init()));return 0
    if a.mode=='spec':checked_ready(a.tag); print(json.dumps(spec(a.tag),indent=2));return 0
    if a.mode in ('gpu','gpu-resume'):return gpu(a.tag,a.mode=='gpu-resume')
    if a.mode=='gpu-inner':return gpu_inner(a.tag)
    from score import score_start,score_inner
    if a.mode in ('score-start','score-resume'):return score_start(a.tag,a.mode=='score-resume')
    return score_inner(a.tag,a.mode=='score-inner-resume')
if __name__=='__main__':raise SystemExit(main())
