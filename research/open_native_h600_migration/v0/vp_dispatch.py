"""One V0 export in the existing GPU FIFO, and one read-only guarded CPU 2x2 tail."""
import fcntl,os,signal,subprocess as sp,sys,time
from pathlib import Path
from vp_v0 import ROOT,RUN,OWL,LOCK,AUTH,OWL_AUTH,RECIPE,V0_ROWS,sha,read,save,cg

SIDE=ROOT/'runs/ops/cpu-sidecar-guard-20261217a'
STATE=ROOT/'runs/ops/training-queue/state.json'
PYG=ROOT/'.r45-envs/ltdetr/bin/python'
PYC=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
ID=RUN.name
G=1<<30
CAP=dict(export=dict(gpu_s=120,cpu_s=180,wall_s=300,ram=4*G,reserved=int(3.5*G),disk=int(.15*G),swap=0),
         joint=dict(gpu_s=0,cpu_s=1020,wall_s=1320,ram=int(4.5*G),reserved=0,disk=int(.5*G),swap=0))

def seal(tag):
    p=RUN/'authorized.json'
    assert sha(p)==tag
    d=read(p);assert (d['authorization'],d['proposal'],d['caps'],d['queue_id'])==(AUTH,RECIPE,CAP,ID)
    assert all(sha(RUN/n)==h for n,h in d['files'].items())
    assert (RUN/'prep.log').read_text().startswith('PASS:')
    return d

def unit(mode):return 'mmd-'+ID+('-joint' if mode=='joint' else '')+'.service'
def running():return [x['spec']['id'] for x in read(STATE)['tasks'] if x['status']=='running']
def active(mode):
    return sp.run(['/usr/bin/systemctl','--user','is-active','--quiet',unit(mode)]).returncode==0
def launch(mode,tag):
    c=CAP[mode]
    a=['/usr/bin/systemd-run','--user','--wait' if mode=='export' else '--no-block','--unit='+unit(mode),
       '--service-type=exec','-p',f'RuntimeMaxSec={c["wall_s"]-3}s','-p','MemoryMax='+str(c['ram']),
       '-p','MemorySwapMax=0','-p','CPUQuota=100%','-p','TimeoutStopSec=3s','-p','KillMode=control-group','-p','Restart=no',
       '-p','UMask=0077','-p','Nice=19','-p','CPUWeight=20','-p','IOWeight=20','-p','IOSchedulingClass=idle',
       '-p','StandardOutput=append:'+str(RUN/(mode+'.service.log')),
       '-p','StandardError=append:'+str(RUN/(mode+'.service.log')),
       '--working-directory='+str(ROOT),'--setenv=CUDA_VISIBLE_DEVICES=',sys.executable,'-Bu',str(RUN/'vp_dispatch.py'),mode,tag]
    if mode=='joint':a[5:5]=['-p','AllowedCPUs=6']
    p=sp.run(a,capture_output=True,text=True)
    save(RUN/(mode+'-systemd.json'),dict(unit=unit(mode),code=p.returncode,stdout=p.stdout,stderr=p.stderr))
    return p.returncode

def prereq(mode):
    if mode=='export':return
    r=read(RUN/'export-complete.json')
    assert r['experiment_exit_code']==0 and r['assets']['native-v0.json']==sha(RUN/'native-v0.json')
    q=read(OWL/'complete.json');p=OWL/'native.json'
    assert q['approval']==OWL_AUTH and q['assets']['native.json']==sha(p) and q['charges']['infer']['exit_code']==0
    assert read(p)['images']==600
def dispatch(tag):
    assert running()==[ID]
    seal(tag)
    r=RUN/'export-complete.json';j=RUN/'joint-complete.json'
    if not r.exists():
        if (RUN/'export-claimed').exists():
            deadline=time.monotonic()+302
            while active('export') and time.monotonic()<deadline:time.sleep(2)
            if active('export'):return 1
        else:
            (RUN/'export-claimed').open('x').close()
            if launch('export',tag) and active('export'):return 1
        if not r.exists():save(r,dict(outcome='ENGINEERING_STOP_NO_RECEIPT',experiment_exit_code=1,authorization=AUTH))
    if not j.exists() and not (RUN/'joint-claimed').exists():
        try:prereq('joint')
        except Exception as e:
            save(j,dict(outcome='NOT_RUN_PREREQUISITE',authorization=AUTH,error=repr(e),gpu_s=0))
        else:
            (RUN/'joint-claimed').open('x').close()
            if launch('joint',tag):
                save(j,dict(outcome='ENGINEERING_STOP_NO_SERVICE',authorization=AUTH,gpu_s=0))
    # CPU joint service is explicitly separate and low-priority; never holds GPU/FIFO slot.
    return 0

def execute(mode,tag):
    assert mode in CAP
    c=CAP[mode];t0=time.monotonic();end=t0+c['wall_s'];g=0.;phases={}
    root=cg();disk0=0
    def cpu():return int(dict(l.split() for l in (root/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
    def disk():return sum(x.stat().st_size for x in RUN.iterdir() if x.is_file())
    cpu0=cpu();disk0=disk();prep=3. if mode=='export' else 0.
    error=None;status='ENGINEERING_STOP'
    env=dict(os.environ,VP12_APPROVAL=AUTH,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',
             PYTHONPATH=str(ROOT),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
             HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false', HF_HUB_DISABLE_TELEMETRY='1')
    def check(d):
        assert cpu()-cpu0+prep<c['cpu_s']-4,'CPU budget'
        assert time.monotonic()<min(end,d)-3,'wall/lock budget'
        assert disk()-disk0<c['disk']-(2<<20),'disk budget'
    def stage(n,args,deadline,fd=None,xtra=None):
        p=None;s=time.monotonic();z=cpu()
        try:
            with (RUN/(n+'.log')).open('xb') as f:
                p=sp.Popen(list(map(str,args)),cwd=ROOT,env={**env,**(xtra or {})},stdout=f,stderr=sp.STDOUT,
                           pass_fds=(fd,) if fd is not None else (),start_new_session=True)
                while p.poll() is None:check(deadline);time.sleep(.4)
            assert p.returncode==0,(n,p.returncode)
        finally:
            if p is not None and p.poll() is None:
                os.killpg(p.pid,signal.SIGTERM)
                try:p.wait(timeout=.7)
                except sp.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=1.)
            phases[n]=dict(exit_code=None if p is None else p.returncode,cpu_s=cpu()-z,wall_s=time.monotonic()-s)
    def stop(*_):raise InterruptedError('safety termination')
    signal.signal(signal.SIGTERM,stop)
    try:
        d=seal(tag)
        assert (int((root/'memory.max').read_text()),int((root/'memory.swap.max').read_text()))==(c['ram'],0)
        assert os.environ['CUDA_VISIBLE_DEVICES']==''
        if mode=='export':
            assert running()==[ID]
            stage('export-preflight',[sys.executable,'-Bu',RUN/'asset_sha_preflight.py','--root',ROOT,'--manifest',
                  RUN/'assets.json','--manifest-sha256',d['files']['assets.json'],'--max-total-bytes','74000000'],end)
            with LOCK.open('a+') as f:
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                t=time.monotonic();dl=t+c['gpu_s']
                try:
                    assert '5050' in sp.check_output(['nvidia-smi','--id=0','--query-gpu=name','--format=csv,noheader'],text=True,timeout=3)
                    assert not sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,timeout=3).strip()
                    stage('v0-infer',[PYG,'-Bu',RUN/'vp_v0.py'],dl,f.fileno(),
                          dict(CUDA_VISIBLE_DEVICES='0',GPU_DEADLINE=str(dl),MMD_GPU_LOCK_FD=str(f.fileno())))
                finally:g=time.monotonic()-t
            assert (RUN/'native-v0.json').is_file() and g<=c['gpu_s']
            status='NATIVE_COMPLETE'
        else:
            prereq(mode)
            # Wait only for the existing replay reservation; release shared lease on a rejected
            # resource check. No fallback affinity and no lock overriding prior sidecars.
            held=None;stopwait=t0+155
            try:
                with (RUN/'joint-guard.log').open('xb') as log:
                    while time.monotonic()<stopwait:
                        check(end)
                        f=(SIDE/'replay-heavy.lock').open('a+')
                        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        except BlockingIOError:f.close();time.sleep(8);continue
                        p=sp.run([sys.executable,'-Bu',str(SIDE/'control.py'),'reserve',unit('joint'),'2','6','4608','0'],
                                 stdout=log,stderr=sp.STDOUT,timeout=8)
                        if p.returncode==0:
                            held=f;break
                        f.close();time.sleep(8)
                if held is None:
                    status='NOT_RUN_SHARED_RESOURCE_GUARD'
                    raise RuntimeError('shared CPU reservation was not available at unchanged admission limits')
                stage('four-arm',[PYC,'-Bu',RUN/'vp_joint.py'],end,xtra=dict(CPU_DEADLINE=str(end)))
                assert (RUN/'joint-result.json').is_file()
            finally:
                if held is not None:held.close()
            status='COMPLETE_REVIEW_REQUIRED'
        check(end)
    except BaseException as e:error=repr(e);print(error,flush=True)
    finally:
        peak=root/'memory.swap.peak'
        targets=('native-v0.json','admission32.json') if mode=='export' else ('joint-result.json','joint-e05.npz')
        save(RUN/(mode+'-complete.json'),dict(outcome=status,error=error,authorization=AUTH,experiment_exit_code=int(error is not None),
             assets={n:sha(RUN/n) for n in targets if (RUN/n).is_file()},gpu_s=g,cpu_core_s=cpu()-cpu0+prep,
             wall_s=time.monotonic()-t0,memory_peak=int((root/'memory.peak').read_text()),
             swap_peak=int(peak.read_text()) if peak.exists() else None, disk_delta_bytes=disk()-disk0,
             charges=phases,limits=c,production=False,test1000=False))
    return int(error is not None)
if __name__=='__main__':
    mode,tag=sys.argv[1:]
    sys.exit(dispatch(tag) if mode=='dispatch' else execute(mode,tag))
