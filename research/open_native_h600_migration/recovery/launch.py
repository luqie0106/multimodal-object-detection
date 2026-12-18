"""One CPU-only recovery in the original scorer environment and shared admission."""
import fcntl,hashlib,json,os,signal,subprocess as sp,sys,time
from pathlib import Path

ROOT=Path('/home/luqie/projects/mmd')
RUN=Path(__file__).resolve().parent
OLD=ROOT/'runs/research'
V0=OLD/'vp12-v0-h600-owl-joint-20261218a'
OWL=OLD/'owlv2-h600-20261218a'
CORE=OLD/'mature-replay-20261217a/joint/core.py'
SIDE=ROOT/'runs/ops/cpu-sidecar-guard-20261217a'
PYC=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
UNIT='mmd-owl-v0-h600-replay-20261218b.service'
RECOVERY='Sentinel_e683a8d943d48191bb9b651c7ffb5c6f'
VP_AUTH='Sentinel_3d9fddaf57748191892f799db707e540'
H=dict(v0_authorization='48531b009e143a7532429f4d19fc9af58c26c222e936c58d24e182cfc63b4ccb',
       owl_authorization='e3f0a03eaca083e76493cc7aa1a89490115078d712467722abfd3797fbb0ed7f',
       v0='21e6b82ffdb2bf57a33117f0b31d608b9057e8bda411287b585d0a39717004c8',
       owl='6cdea670b0ba960465632f1fa6934655b3a96895b62b879a5c37c9f407a1a678',
       core='59890746152df9d25786f367b4cd44c51ad08b572ca02e684729448d17a5ebea')
# Prior failures retained and charged; fixture/prep allowance charged conservatively.
G=1<<30
CPU=1020.;WALL=1320.;RAM=int(4.5*G);DISK=int(.5*G);PREP=3.

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,v):
    t=p.with_suffix('.tmp')
    with t.open('x') as f:json.dump(v,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
    assert not p.exists();t.rename(p)
def contract():
    q=[]
    for r,tag,source,receipt,native,key,data in (
     (OWL,'owl_authorization','execute.py','complete.json','native.json','owl','H600-native.jsonl.gz'),
     (V0,'v0_authorization','vp_v0.py','export-complete.json','native-v0.json','v0','V0-H600.jsonl.gz')):
        a=r/'authorized.json';assert sha(a)==H[tag],a
        assert sha(r/source)==read(a)['files'][source],source
        prior=read(r/receipt)
        assert sha(r/native)==prior['assets'][native],native
        m=read(r/native);assert m['candidate_sha256']==H[key] and m['images']==600
        assert prior['charges']['infer' if key=='owl' else 'v0-infer']['exit_code']==0
        p=r/data
        assert p.is_file() and not p.is_symlink(),p
        q.append((p,H[key]))
    assert sha(CORE)==H['core'],CORE
    return q
def historical():
    prior=read(OWL/'complete.json')['charges']['score']
    attempt=read(V0/'joint-complete.json')
    assert prior['exit_code']==1 and attempt['experiment_exit_code']==1
    return dict(cpu_s=prior['cpu_s']+attempt['cpu_core_s'],wall_s=prior['wall_s']+attempt['wall_s'])
def service(tag):
    assert sha(RUN/'recovery-freeze.json')==tag
    a=read(RUN/'recovery-freeze.json')
    assert a['authorization']==RECOVERY and all(sha(RUN/n)==h for n,h in a['files'].items())
    t=time.monotonic()
    cg=Path('/sys/fs/cgroup')/next(x[3:].lstrip('/') for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
    assert int((cg/'memory.max').read_text())==RAM and int((cg/'memory.swap.max').read_text())==0
    def cpu():return int(dict(l.split() for l in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
    def disk():return sum(p.stat().st_size for p in RUN.iterdir() if p.is_file())
    c0=cpu();d0=disk();prior=historical();end=t+WALL-prior['wall_s']-PREP
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='',VP12_APPROVAL=VP_AUTH,
      VP12_RECOVERY_APPROVAL=RECOVERY,CPU_DEADLINE=str(end),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
      MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    def check():
        assert cpu()-c0+prior['cpu_s']+PREP<CPU-3,'cumulative CPU ceiling'
        assert time.monotonic()<end-4,'cumulative wall ceiling'
        assert disk()-d0<DISK-(2<<20),'disk ceiling'
    def sig(*args):raise InterruptedError('systemd/host guard termination')
    signal.signal(signal.SIGTERM,sig)
    p=None;status='ENGINEERING_STOP';error=None;before_compute=None
    try:
        assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
        assert os.sched_getaffinity(0)=={6},('transport actual affinity',sorted(os.sched_getaffinity(0)))
        assert sp.run(['/usr/bin/systemctl','--user','is-active','--quiet','mmd-cpu-sidecar-guard-20261217a.service']).returncode==0
        with (SIDE/'replay-heavy.lock').open('a+') as lock:
            status='NOT_RUN_SHARED_RESOURCE_GUARD'
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with (RUN/'guard.log').open('xb') as log:
                assert sp.run([sys.executable,'-Bu',str(SIDE/'control.py'),'reserve',UNIT,'2','6','4608','0'],
                        stdout=log,stderr=sp.STDOUT,timeout=12).returncode==0
            status='ENGINEERING_STOP'
            for candidate,h in contract():
                check();assert sha(candidate)==h,candidate
            with (RUN/'score.log').open('xb') as log:
                p=sp.Popen(['/usr/bin/taskset','-c','6',str(PYC),'-Bu',str(RUN/'replay.py')],cwd=ROOT,
                    env=env,stdout=log,stderr=sp.STDOUT,start_new_session=True)
                try:
                    before_compute=cpu()
                    while p.poll() is None:
                        check();time.sleep(.65)
                    assert p.returncode==0,('replay exit',p.returncode)
                    check()
                    assert (RUN/'joint-result.json').is_file()
                    status='COMPLETE_REVIEW_REQUIRED'
                finally:
                    if p is not None and p.poll() is None:
                        os.killpg(p.pid,signal.SIGTERM)
                        try:p.wait(timeout=.75)
                        except sp.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait(1)
    except BaseException as e:error=repr(e);print(error,flush=True)
    finally:
        sw=cg/'memory.swap.peak'
        save(RUN/'complete.json',dict(authorization=RECOVERY,outcome=status,error=error,exit_code=int(error is not None),
            recovery_exit=None if p is None else p.returncode, score_core_s=None if before_compute is None else cpu()-before_compute,
            recovery_cpu_s=cpu()-c0,recovery_wall_s=time.monotonic()-t, prior_failed_score=prior, prep_reserved_s=PREP,
            cumulative_cpu_s=cpu()-c0+prior['cpu_s']+PREP,cumulative_wall_s=time.monotonic()-t+prior['wall_s']+PREP,
            ram_peak=int((cg/'memory.peak').read_text()),swap_peak=int(sw.read_text()) if sw.exists() else None,
            new_disk_bytes=disk()-d0,gpu_s=0,limits=dict(cpu_s=CPU,wall_s=WALL,ram=RAM,disk=DISK,swap=0),
            frozen_banks={'owl':H['owl'],'v0':H['v0']},artifacts={x:sha(RUN/x) for x in
              ('joint-result.json','joint-e05.npz','joint-S0.json.gz') if (RUN/x).is_file()}))
    return int(error is not None)

if __name__=='__main__':sys.exit(service(sys.argv[1]))
