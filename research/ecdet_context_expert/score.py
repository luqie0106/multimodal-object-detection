"""CUDA-hidden frozen 25-route S0 replay + one identical-protocol x2 expert flow."""
import fcntl,gzip,json,math,os,signal,subprocess as sp,sys,time
from pathlib import Path
from checkpoint import publish,sha
from preflight import ANN,ANN_SHA,SCENE,SCENE_SHA,read_exact
from fit import ARM
from export_native import gzip_commit,load_bank
from project_candidates import project
from runtime import (ROOT,OUT,Q,GUARD,HIST,CORE,HOST,LIMIT,RUN_ID,SCOREUNIT,CPUENV,G,AUTH,accounted_cpu,
         cg,cgres,checked,checked_ready,cout,drained,driver,mod,must,properties,rd,size,svc)

MODES=('all12','target3')
NAMES=('REF',*(a+'-'+m for a in ARM for m in MODES))


def gpu_past():
    g=rd(OUT/'gpu-terminal.json')
    z=[r for r in rd(Q)['tasks'] if r['spec']['id']==RUN_ID]
    must(len(z)==1 and z[0]['status']=='done' and z[0]['release_proof']['safe']
         and z[0]['formal_terminal']['sha256']==sha(OUT/'gpu-terminal.json') and g['outcome']=='COMPLETE'
         and g['gpu_release_safe'] and g['gpu_lock_s']<LIMIT['gpu_seconds'],'no proven completed native GPU release')
    f=rd(checked(OUT/'export-seal.json',g['seal_sha']))
    must(f['outcome']=='TWO_TRUE_E2_H600_BANKS_SEALED' and not f['h600_labels_read']
         and f['updates']==f['ema_updates']==[1400,1400],'unsealed trained pair')
    for arm,h in f['arms'].items():checked(OUT/'arms'/arm/'export.json',h)
    v=g.get('measured_cpu_s') or 0
    # Final in-cgroup reading is sealed; include transport/teardown margin
    # when systemd does not retain cumulative CPU accounting.
    c0=float(g['prep_cpu_s'])+max(float(g['prior_cpu_s'])+f['resource']['cpu_s']+6,float(v))
    return g,f,c0

def budget(g,c0):
    return int(min(LIMIT['wall_seconds']-g['active_wall_s'],LIMIT['cpu_core_seconds']-c0)), int(LIMIT['cpu_core_seconds']-c0)

def cpu_resumed(resuming,g,c0):
    if not resuming:return g,c0,SCOREUNIT
    z=rd(OUT/'score-recovery-approved.json')
    f=rd(checked(OUT/'score-terminal.json',z['prior_terminal_sha']))
    must(z['authorization']==AUTH and z['failure_class']=='REPAIRABLE_SCORE_ONLY'
         and f['outcome']=='ENGINEERING_STOP' and f['gpu_seal']==g['seal_sha']
         and drained(properties(SCOREUNIT)),'no recoverable released CPU failure')
    actual=accounted_cpu(properties(SCOREUNIT),float(f['score_resource']['cpu_s'])+3)
    return dict(g,active_wall_s=f['cumulative_active_wall_s']+3),c0+actual,SCOREUNIT.replace('.service','-r1.service')

def score_start(tag,resuming=False):
    checked_ready(tag);g,seal,c0=gpu_past()
    g,c0,unit=cpu_resumed(resuming,g,c0)
    start='score-start-r1.json' if resuming else 'score-start.json'
    must(drained(properties(unit)) and not driver() and not rd(Q).get('release_fence')
         and not any(t['status']=='running' for t in rd(Q)['tasks'])
         and not (OUT/start).exists(),'not exclusive CPU replay window, or scorer was already submitted')
    w,c=budget(g,c0)
    must(w>=180 and c>=180,'remaining approved resources insufficient for the frozen two-pool scoring')
    must(cout('systemctl','--user','is-active','mmd-cpu-sidecar-guard-20261217a.service').strip()=='active','original CPU guard unavailable')
    with (GUARD/'replay-heavy.lock').open('r+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard=cout('/usr/bin/python3',str(GUARD/'control.py'),'reserve',unit,'4','6','5120','0',timeout=12)
    props=['MemoryMax=5G','CPUQuota=100%','CPUAffinity=6','AllowedCPUs=6',
           f'RuntimeMaxSec={w}',f'LimitCPU={c}','LimitFSIZE='+str(1*G),
           'StandardOutput=append:'+str(OUT/('cpu-score-r1.log' if resuming else 'cpu-score.log')),'StandardError=append:'+str(OUT/('cpu-score-r1.log' if resuming else 'cpu-score.log'))]
    text=cout(*svc(unit,dict(CUDA_VISIBLE_DEVICES='',NUMBA_CACHE_DIR=str(OUT/'numba-cache')),
                   props,CPUENV,'score-inner-resume' if resuming else 'score-inner',[tag]),timeout=10)
    publish(OUT/start,dict(outcome='SYSTEMD_ACCEPTED',guard=json.loads(guard),gpu_seal=g['seal_sha'],
         unit=unit,stdout=text,remaining_cpu_core_s=c,remaining_active_wall_s=w,swap=0))
    print(text)

def score_inner(tag,resuming=False):
    checked_ready(tag);g,f,c0=gpu_past();g,c0,unit=cpu_resumed(resuming,g,c0);w,c=budget(g,c0)
    cc=cg();began=time.monotonic();err=None;ok=False
    must(cc.name==unit and os.sched_getaffinity(0)=={6} and os.getenv('CUDA_VISIBLE_DEVICES')==''
         and 'MMD_GPU_LOCK_FD' not in os.environ and int((cc/'memory.swap.max').read_text())==0
         and int((cc/'memory.max').read_text())==5*G,'not actual fixed protected CPU scorer')
    def stop(*_):raise InterruptedError('CPU scoring stopped; preserve both sealed banks')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGXCPU,stop)
    try:
        with (GUARD/'replay-heavy.lock').open('r+b') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            p=mod(HOST,'frozen_existing_score_guard')
            h=p.RuntimeGuard(lambda x:print(json.dumps(x),flush=True))
            def guard():
                h.check();r=cgres(cc)
                must(not r['swap'] and r['cpu_s']+8<c and time.monotonic()-began+10<w
                     and size()<LIMIT['new_disk_bytes'],'CPU / cumulative wall / disk hard stop')
            run(g,f,guard);ok=(OUT/'score-result.json').is_file()
    except BaseException as e:err=repr(e)
    r=cgres(cc)
    publish(OUT/('score-terminal-r1.json' if resuming else 'score-terminal.json'),dict(outcome='COMPLETE' if ok else 'ENGINEERING_STOP',exit_code=0 if ok else 1,
             error=err,cumulative_cpu_core_s=c0+r['cpu_s'],cumulative_active_wall_s=g['active_wall_s']+time.monotonic()-began,
             gpu_lock_s=g['gpu_lock_s'],gpu_banks_preserved=True,gpu_seal=g['seal_sha'],score_resource=r,
             sha=sha(OUT/'score-result.json') if ok else None))
    return 0 if ok else 1

def plain(z):
    return json.loads(json.dumps(z,default=lambda a:a.tolist(),allow_nan=False))

def run(g,f,guard):
    guard();sys.path[:0]=[str(ROOT),str(HIST)]
    from e05_competition_eval import score_competition
    core=mod(CORE,'ecdet_pair_exact_mature_core')
    S,gt,Ws,cnt,keys=core.evaluation()
    assert list(gt)==core.stems and len(core.stems)==600
    gttrain=json.loads(read_exact(ROOT/ANN,ANN_SHA))['images']
    grp=json.loads(read_exact(ROOT/SCENE,SCENE_SHA))['scene_groups']
    groups={grp[Path(x['file_name']).stem] for x in gttrain if Path(x['file_name']).stem in grp}
    h145=[s for s in core.stems if s in grp and grp[s] not in groups]
    # H145 is diagnostic only; mismatch is explicit, not a new fit or block.
    diag=h145 if len(h145)==145 else None
    subset=lambda p:score_competition({s:gt[s] for s in diag},{s:p[s] for s in diag}) if diag else None
    def mstat(a):
        return dict(ap=a['ap'][0],per_class=a['per_class'],rows=a['lengths'].sum(),tp=a['tp'],fp=a['fp'])
    def existing(path,name):
        z=rd(path)
        must(z['gpu_seal']==g['seal_sha'] and z['name']==name,'stale score result or replay block')
        return z
    out=OUT/'scoring';out.mkdir(exist_ok=True)
    native={}; arms={}
    for a in ARM:
        guard()
        b=load_bank(OUT/'arms'/a,ROOT)
        k=out/f'native-{a}.json'
        native_pred=core.take(b['native'])
        if not k.exists():publish(k,plain(dict(gpu_seal=g['seal_sha'],name=a,
               metrics=score_competition(gt,native_pred),held_scene_diagnostic=subset(native_pred))))
        native[a]=existing(k,a)
        for mode in MODES:
            # Project raw native rows before unmodified historical pool ingress.
            arms[a+'-'+mode]=core.take(project(b['raw'],mode),thr=.7,minp=.001)
        del b,native_pred
    results={}
    for n in ('P2E2','P13E2'):
        core.switch(n);w0=core.ww.copy()
        assert len(core.streams)==25 and core.labels.count('C3')==1 and w0[core.labels.index('C3')]==4
        assert float(w0.sum())==(38.5 if n=='P2E2' else 42.5)
        outcomes={};numbers={}; ref=core.refs[n]
        for name in NAMES:
            guard();slug=n+'-'+name; receipt=out/(slug+'.json')
            latest=out/(slug+'.metrics.json')
            core.ww=w0.copy() if name=='REF' else core.np.r_[w0,2.]
            predictions={}
            # Genuine reference calculated in the same replay. No candidate reranking/tuning.
            for j in range(0,600,30):
                block=out/f'{slug}-{j:03d}.json.gz';stems=core.stems[j:j+30];guard()
                if block.exists():
                    with gzip.open(block,'rt') as f0:z=json.load(f0)
                    assert z['gpu_seal']==g['seal_sha'] and sorted(z['rows'])==sorted(stems)
                    pp=core.E.unpack(z['rows'])
                else:
                    pp={}
                    for s in stems:
                        sources=[x[s] for _,x,_ in core.streams]
                        if name!='REF':sources.append(arms[name][s])
                        pp[s]=core.compose(sources,s,'REF')['REF']
                    gzip_commit(block,dict(gpu_seal=g['seal_sha'],
                        rows={s:[[b.category,*b.xywh,b.confidence] for b in pp[s]] for s in stems}))
                if name=='REF':
                    assert all(pp[s]==ref[s] for s in stems),'frozen pool row identity drift'
                predictions.update(pp)
            guard()
            if not receipt.exists():
                a=S.assess_arm(predictions,gt,core.stems,Ws,cnt,keys,None,slug)
                diagap=subset(predictions)
                if name=='REF':assert abs(a['ap'][0,0]-core.scope[n]['irx_pct']['mAP50-95'])<1e-8
                pair={}
                if name!='REF':
                    pair['vs_ref']=core.delta(a,numbers['REF'])
                if name.startswith('CONTEXT-'):
                    pair['vs_same_scope_ordinary']=core.delta(a,numbers[name.replace('CONTEXT','ORDINARY',1)])
                # Compact reusable exact per-arm ledgers for comparison, no full rescore on restart.
                payload=dict(name=slug,gpu_seal=g['seal_sha'],headline=mstat(a),paired=pair,
                             h145=diagap)
                arrays={k:a[k] for k in ('ap','winners','per_class')}
                if latest.exists():assert rd(latest)==plain(arrays),'existing per-arm ledger differs'
                else:publish(latest,plain(arrays))
                publish(receipt,plain(payload))
                numbers[name]=arrays
            else:
                data=rd(latest)
                numbers[name]={k:core.np.array(v) for k,v in data.items()}
            outcomes[name]=existing(receipt,slug);guard()
        results[n]=outcomes;core.ww=w0
    publish(OUT/'score-result.json',dict(outcome='EXACT_FROZEN_CONTEXT_EXPERT_PAIR_DUAL_S0',training=False,
        stage='pre-SAM mature; no production/no selection',target_ids=[4,5,8],
        h145_derived_image_count=len(h145),h145_scored=bool(diag),native=native,pools=results,gpu_seal=g['seal_sha']))
