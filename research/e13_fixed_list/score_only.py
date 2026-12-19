"""Score the already sealed E13 outputs exactly once. No selection or replay."""
from pathlib import Path
import argparse, fcntl, importlib.util, json, os, signal, sys, time

ROOT=Path.home()/'projects/mmd'
RUN=ROOT/'runs/research'
BASE=RUN/'e13-fixed-list-20261219a'
BANK=BASE/'result'
GUARD=ROOT/'runs/ops/cpu-sidecar-guard-20261217a'
Q=ROOT/'runs/ops/training-queue/state.json'
UNIT='mmd-e13-fixed-list-score-recovery-20261219a.service'
SEAL='3c63c5e7038623968f2a80870f7a793b711b1a0fd72d2e4586a6e6aba5cc63c5'
OLD_TERM='13593bdbc07c71bde4cf8a4f0e564c148f36d85fee0ef005b49f441add8270a1'
CPU_DEBIT=16.019383
WALL_DEBIT=16.223
OLD_PEAK=517980160
PIN={
 BASE/'permit.json':'1bdeb503a93bb37ec04234df7c0e5b8deb52f208f3db1a06fe7d78f5db4e3a52',
 BASE/'source/assets.py':'4cef65d4c5d34270ddc2af7c3b1251e5fff5ec7bd0b4f004d265f78fb9f035ff',
 BASE/'source/mechanism.py':'3bfd594b145f88a29d99e8fc7f731c801a63c7ba80231410deefe6ec30a4ceaa',
 BASE/'source/run_e13.py':'6d154445a27dc7763f7d904c560c794f19ff77e109fa1fd6fe1c14021062bdd1',
}
AP=RUN/'ap-preservation-a-20261216a'
LEG=RUN/'r20-lgf-20261215a/src'
BACKEND={
 AP/'assess.py':'8489724d31cfff6d7f11cfc85e6493d5e01022a5043123bc7076363b7b1cf94d',
 AP/'decode.py':'feb6d4d3e99fc09edd5342af2744eac5fd8a711c390e93fdf5e0fa16869b1d3c',
 LEG/'clusters.py':'8bdc5434914083740df6e766058772a17040cb89521f6e5103d5ab2c24e3005f',
 LEG/'single.py':'46481b697bce31316ec2984a5a7f6d3a6c4710091cdf4e118bff45d3dc10c66d',
 LEG/'assets.py':'88117c1532bcf8980f4cf1577d0b30ac5e8b2c68314832f3e89801f318f91bcc',
 LEG/'w3_coverage_ablation.py':'bbb0b50b4842cce636a9b9b70ba6e52dad4c06a449770b2aa61b7feeab76bdd2',
 ROOT/'r38_r39_evaluate.py':'61e0d885e80a6ce34c42b11be99423a449147b0a2c64ecc4449d32614eaf3f40',
 RUN/'r22-kiro-20261215/r22.py':'504c311eebdf382b5457b1387f3d33f57c569bb4062c7eee6789a03e2cd996db',
}
START=time.monotonic()

def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def digest(p):
    import hashlib
    h=hashlib.sha256()
    require(p.is_file() and not p.is_symlink(),'not the original regular asset: '+str(p))
    with p.open('rb') as f:
        for x in iter(lambda:f.read(1<<20),b''):h.update(x)
    return h.hexdigest()
def check(p,h):
    require(digest(p)==h,'exact existing input changed: '+str(p))
    return p
def read(p):return json.loads(p.read_bytes())
def fsdir(p):
    fd=os.open(p,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)

def score_modules():
    """Load frozen E13 functions without colliding with the reviewer assets."""
    for p,h in (PIN|BACKEND).items():check(p,h)
    require('assets' not in sys.modules and 'mechanism' not in sys.modules and 'assess' not in sys.modules,
            'must use the original clean scorer process')
    prev=list(sys.path)
    sys.path[:0]=[str(BASE/'source'),str(ROOT)]
    p=BASE/'source/run_e13.py'
    x=importlib.util.spec_from_file_location('e13_frozen_score_only',p)
    E=importlib.util.module_from_spec(x)
    try:
        x.loader.exec_module(E)
        for n in ('assets','mechanism'):
            require(Path(sys.modules[n].__file__).resolve()==BASE/'source'/f'{n}.py','unexpected E13 local module '+n)
    finally:
        for n in ('assets','mechanism'):
            if n in sys.modules and Path(sys.modules[n].__file__).resolve()==BASE/'source'/f'{n}.py':
                del sys.modules[n]
        sys.path[:]=prev
    E.verify(ROOT/'e05_competition_eval.py',E.E05_SHA)
    E.verify(ROOT/'postproc_eval.py',E.SUBMIT_SHA)
    sys.path[:0]=[str(AP),str(ROOT)]
    import assess
    import assets
    import e05_competition_eval
    import r38_r39_evaluate
    require(Path(assess.__file__).resolve()==AP/'assess.py' and Path(assets.__file__).resolve()==LEG/'assets.py'
         and Path(e05_competition_eval.__file__).resolve()==ROOT/'e05_competition_eval.py'
         and Path(r38_r39_evaluate.__file__).resolve()==ROOT/'r38_r39_evaluate.py'
         and callable(assess.assess_arm),'wrong mature scoring/legacy assets identity')
    return E,assess

def clean_entry():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and Path.cwd()==ROOT
            and 'MMD_QUEUE_RUN_TOKEN' not in os.environ and 'MMD_GPU_LOCK_FD' not in os.environ,
            'separate CUDA-hidden E13 score process only')

def cold():
    clean_entry()
    def deny(event,args):
        if event!='open' or not args or not isinstance(args[0],(str,bytes,os.PathLike)):return
        s=os.fsdecode(args[0])
        if s.endswith(('.gz','.npz','.npy','.pkl','.joblib','.pth','.jpg','.png')) or '/datasets/' in s or '/runs/data/' in s:
            raise RuntimeError('cold scorer import attempted payload read: '+s)
    sys.addaudithook(deny)
    _,S=score_modules()
    print(json.dumps(dict(outcome='ACTUAL_TX_E13_SCORE_IMPORT_NO_DATA',scorer=str(S.__file__),
        legacy_assets=str(sys.modules['assets'].__file__),gpu=False,ap=False,python=sys.executable)))

def meter(E):
    c=Path('/sys/fs/cgroup')/next(x.split('::',1)[1].lstrip('/') for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
    require(c.name==UNIT and os.sched_getaffinity(0)=={6} and bool(os.getenv('INVOCATION_ID'))
        and (c/'memory.max').read_text().strip()==str(4<<30) and (c/'memory.swap.max').read_text().strip()=='0',
        'real same original 4GiB/1CPU/zero-swap bounded service required')
    m=read(GUARD/'state.json')['units'][UNIT]
    require((m['cpus'],m['memory_ceiling'],m['swap_ceiling'])==([6],4<<30,0),'original real sidecar reservation')
    r=E.py_module(E.verify(E.HOST,E.HOST_SHA),'e13_score_only_host').RuntimeGuard(lambda q:print(json.dumps(q),flush=True))
    def measure(guard=True):
        q=read(Q);cpu=int(dict(l.split() for l in (c/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
        wall=time.monotonic()-START
        z=dict(cpu_s=CPU_DEBIT+cpu,wall_s=WALL_DEBIT+wall,
            mem_peak=max(OLD_PEAK,int((c/'memory.peak').read_text())),
            swap=int((c/'memory.swap.current').read_text()),
            disk=sum(p.stat().st_size for p in BANK.rglob('*') if p.is_file()),
            previous_cpu_s=CPU_DEBIT,previous_wall_s=WALL_DEBIT,increment_cpu_s=cpu,increment_wall_s=wall)
        if guard:
            require(q['paused'] and not q.get('release_fence') and not any(x['status']=='running' for x in q['tasks']),
                'hold before original isolated score stage')
            r.check()
            require(z['cpu_s']<590 and z['wall_s']<830 and z['mem_peak']<=4<<30 and not z['swap']
                    and z['disk']<(192-8)<<20,'cumulative original E13 resource bound')
        return z
    return measure

def recover():
    clean_entry()
    E,_=score_modules()
    with (GUARD/'replay-heavy.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        m=meter(E);m()
        term=BANK/'terminal.json';report=BANK/'report.json'
        first=read(check(term,OLD_TERM));s=read(check(BANK/'label-free-seal.json',SEAL))
        require(first['error']=="NameError(\"name 'sys' is not defined\")" and first['label_free_sealed'] and
            s['scope']==E.SCOPE and not s['read_labels_prior'] and s['rows_per_pool']==600 and
            set(s['sha'])==set(E.POOLS) and s['source_bank']==E.KNOWN and not report.exists(),
            'must recover the original unscored label-free packet')
        for pool in E.POOLS:check(BANK/f'{pool}-sealed.jsonl.gz',s['sha'][pool]['sha256'])
        for ss in (signal.SIGXCPU,signal.SIGTERM):
            signal.signal(ss,lambda *_:(_ for _ in ()).throw(InterruptedError('original bounded E13 score service stopped')))
        try:
            sc,stems=E.canonical()
            r=E.evaluate(BANK,sc,stems,s['sha'],s['action_census'],m)
            prior=BANK/'first-attempt-terminal.json'
            require(not prior.exists() and not report.exists() and digest(term)==OLD_TERM,'other attempt changed E13 outputs')
            os.link(term,prior,follow_symlinks=False);fsdir(BANK)
            require(digest(prior)==OLD_TERM,'failed terminal preservation')
            E.write(report,dict(outcome='COMPLETE_E1_E3',pool=r,resources=m(),no_Test1000=True,no_GPU=True,
                no_refit=True,scope=E.SCOPE,seal_sha256=SEAL,score_only_recovery=True,
                prior_attempt_terminal_sha256=OLD_TERM,replayed_input=False))
            fresh=BANK/'score-recovery-terminal.json'
            E.write(fresh,dict(outcome='COMPLETE',report_sha256=digest(report),resources=m(False),
                first_attempt_terminal_sha256=OLD_TERM,existing_seal_sha256=SEAL,scope=E.SCOPE))
            idx=BANK/'terminal.score-only-ready'
            os.link(fresh,idx,follow_symlinks=False);fsdir(BANK)
            os.replace(idx,term);fsdir(BANK)
        except BaseException as e:
            E.write(BANK/'score-recovery-error.json',dict(outcome='ENGINEERING_OR_RESOURCE_STOP',
                error=repr(e),resources=m(False),existing_seal_sha256=SEAL,no_effect_conclusion=True))
            raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['cold-import','score'])
    a=p.parse_args();cold() if a.action=='cold-import' else recover()
