"""Book and run one C3×4 replacement against both exact frozen mature REF banks."""
from pathlib import Path
from hashlib import sha256
import gzip,json,os,statistics,subprocess,sys,time

ROOT=Path.home()/'projects/mmd'; HERE=Path(__file__).resolve().parent; RUN=HERE.parent
HIST=ROOT/'runs/ops/ecdet-closeout-fusion-20261210/results'
PRE=ROOT/'runs/ops/rpsb-final60-pool-20261208/attempt-06/results/manifest.json'
BOOT=ROOT/'runs/ops/spatial-edge-20261207/inputs/source/dfine_bootstrap.py'
SIDE=ROOT/'runs/ops/cpu-sidecar-guard-20261217a/control.py'
PY=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
JOB='mmd-astra-codetr-swinb-b10-c3-dual-20261218a.service'
STATIC={'plan':'b3f1e2c04ea9a7668568f0d4c044a409b55fb6c191d7f91ec69fadd4760fd16c',
        'summary':'bb2aeeebcc23d47e8340f55213829afd39ac2ad9c9f8ffa76da5bbeebae19b5a',
        'bootstrap':'bd1ea3ae1b662d2c3c9cd127f511a9ace10d5cc6ac4d77a938825659c77eb581',
        'C3':'168e1c920eed4ef801ebb4ce8435debaf43f839ab4abf1fce173bd291466d9cc',
        'truth':'3594c504c0e639baf0ffa68aa3a1f0462392aa50733d4341759e8c129a2cc42d',
        'manifest':'eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa'}
TARGETS={'P2E2':('V38-dual22-control-ECDet2','bad2f3f74ac570b9d6f6c877d829e68394c411389bfee2fd4b675db6db89e52a',2),
         'P13E2':('V38-dual44-control-ECDet2','fc88e8a49c6ce3b41ea725a8a453f8d423f84f816babfd763a6b53c12d7986b1',4)}

def read(p):return json.loads(p.read_bytes())
def hash_file(p):
    h=sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def check(p,h):
    if hash_file(p)!=h:raise ValueError('historical identity mismatch: '+p.name)
    return p
def put(p,obj):
    with p.open('x') as f:
        json.dump(obj,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())

def preregister():
    for p,h in ((HIST/'plan.json',STATIC['plan']),(HIST/'summary.json',STATIC['summary']),(BOOT,STATIC['bootstrap'])):check(p,h)
    p=read(HIST/'plan.json');check(PRE,p['old_manifest_sha256'])
    source=read(PRE)
    if source['inputs']['C3']['sha256']!=STATIC['C3'] or str(PY)!=source['python']:raise ValueError('frozen C3 source role changed')
    for path,h in p['source_sha256'].items():check(ROOT/path,h)
    for name,(job,h,w) in TARGETS.items():
        recorded=read(HIST/job/'result.json')
        if recorded['prediction_sha256']!=h or recorded['job']['r45']!=[['R45Final',w],['R45Best',w]]:
            raise ValueError('original two frozen mature recipes changed: '+name)
    return dict(mode='NATIVE100_AND_FIXED_C3_X4_PENDING_REF_REPLAY',fit=False,c3_raw_sha256=STATIC['C3'],
         replaced_slot='C3 only ×4',references=TARGETS,ingress='old C3 class NMS0.70; WBF .75/.001; frozen RealCredit and budgets',
         strict_anchor='all600 exact rows, point-by-point classes/coordinates/scores/order in both, no tolerance',
         bootstrap=dict(seed=20261207,whole_scene=True,reps=600),test1000_read=False)


def enqueue_cpu_sidecar():
    try:
        q=subprocess.run(['/usr/bin/python3','-B',str(SIDE),'reserve',JOB,'2','6','5120','0'],
                         check=True,capture_output=True,text=True,timeout=8)
        put(RUN/'dual-pool-reserved.json',dict(existing_sidecar=q.stdout.strip(),cuda_hidden=True))
        cmd=['systemd-run','--user','--no-block','--service-type=exec','--unit='+JOB.removesuffix('.service')]
        for p in ('MemoryMax=5G','MemoryHigh=4G','MemorySwapMax=0','CPUQuota=100%','CPUAffinity=6','Nice=19',
                  'IOSchedulingClass=idle','KillMode=control-group','OOMPolicy=kill','Restart=no','TimeoutStopSec=3',
                  'RuntimeMaxSec=1185','WorkingDirectory='+str(ROOT),'UMask=0077'):
            cmd.extend(('-p',p))
        cmd.extend(['--setenv=CUDA_VISIBLE_DEVICES=','--setenv=OMP_NUM_THREADS=1','--setenv=OPENBLAS_NUM_THREADS=1',
                    '--setenv=MKL_NUM_THREADS=1','--setenv=NUMBA_NUM_THREADS=1','--setenv=NUMEXPR_NUM_THREADS=1',
                    str(PY),'-B',str(Path(__file__).resolve()),'score'])
        subprocess.run(cmd,check=True,timeout=8)
    except Exception as e:
        put(RUN/'dual-pool-stop.json',dict(outcome='NATIVE_ONLY_DUAL_POOL_HANDOFF_STOP',error=repr(e),no_gpu=True))


def qualified_dependencies_only():
    from importlib.metadata import version
    plan=read(check(HIST/'plan.json',STATIC['plan']))
    if {k:version(k) for k in plan['environment']}!=plan['environment']:
        raise ValueError('not the historical evaluator environment')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU scope only')
    return plan


def event_sets(truth,rows):
    from e05_competition_eval import iou,top_predictions
    thresholds=(.5,.75,.9,.95)
    out=[set() for _ in thresholds]
    for stem,v in rows.items():
        targets=truth[stem]
        for k,thr in enumerate(thresholds):
            seen=set()
            for b in top_predictions(v):
                cand=[(iou(b.xyxy,g.xyxy),i) for i,g in enumerate(targets) if g.category==b.category and i not in seen]
                m=max(cand,key=lambda x:(x[0],-x[1]),default=(0,None))
                if m[0]>=thr:
                    seen.add(m[1]);out[k].add((stem,m[1]))
    return out


def score():
    begin=time.monotonic();c0=time.process_time()
    if not os.environ.get('INVOCATION_ID'):raise ValueError('isolated CPU service required')
    if read(RUN/'score.json')['outcome']!='SCORED_NATIVE_ONLY':raise ValueError('preserve completed original native100 first')
    exp=read(RUN/'export-release.json');prep=read(RUN/'preflight.json')
    if exp['outcome']!='PHASE_PASS' or not exp['raw300_sha256']:raise ValueError('no sealed same-forward raw300')
    check(RUN/'comparison-lock.json',prep['comparison_sha256'])
    if read(RUN/'comparison-lock.json')!=json.loads(json.dumps(preregister())):raise ValueError('comparison release drift')
    plan=qualified_dependencies_only()
    sys.path[:0]=[str(ROOT),str(BOOT.parent)]
    import gc,joblib,numpy as np
    import r15_score as P
    import r38_r39_evaluate as E
    from research.r45 import evaluate as Ev
    from research import rpsb_final60_pool as C
    from dfine_bootstrap import Prepared
    from r9_cpu.d2_rt_duplicates_lib import nms
    from e05_competition_eval import score_competition,valid_box,Box
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)
    spec=P.read(ROOT/'mmd_r38_r39_v16.json')
    if spec['manifest']['sha256']!=STATIC['manifest'] or spec['truth']['sha256']!=STATIC['truth']:raise ValueError('wrong official H600 source')
    recipes,_=Ev.frozen_assets(ROOT)
    stems=[p.stem for p in Ev.validation_images(Ev.checked(ROOT,spec['manifest']),ROOT)]
    folds=P.read(Ev.checked(ROOT,spec['folds']))['folds'];fold={r['stem']:i for i,f in enumerate(folds) for r in f}
    scene={r['stem']:r['scene'] for f in folds for r in f}
    if len(stems)!=600 or len(set(stems))!=600 or set(fold)!=set(stems):raise ValueError('H600 fold identity')
    raw=read(check(RUN/'export'/'fusion-raw300.json',exp['raw300_sha256']))
    if raw['endpoint']!=read(RUN/'fit-release.json')['endpoint_sha256'] or set(raw['rows'])!=set(stems):
        raise ValueError('raw300 not the same fixed epoch10 endpoint')
    candidate={}
    for s in stems:
        source=raw['rows'][s]
        if len(source)!=300 or len({(r[6],r[0]) for r in source})!=300 or any(r[6] not in range(300) or r[0] not in range(12) for r in source):
            raise ValueError('invalid candidate lineage')
        rows=[Box(int(r[0]),tuple(r[1:5]),float(r[5])) for r in source]
        if not all(map(valid_box,rows)) or any(prev.confidence<nxt.confidence for prev,nxt in zip(rows,rows[1:])):
            raise ValueError('not original ordered legal raw candidate export')
        candidate[s]=nms(rows,.7)
    del raw
    inputs=P.read(check(PRE,plan['old_manifest_sha256']))['inputs']
    ec=ROOT/'runs/research/ecdet_x_migration_20261209/formal-final-20261209a/final_export/final_ema_h600_raw_top300.json'
    d=E.unpack(P.read(check(ec,plan['ecdet_raw_sha256']))['rows'])
    cand={'ECDet':{s:nms([b for b in d[s] if b.confidence>=.001],.7) for s in stems},'SwinB':candidate}
    del d
    streams=[(r['name'],Ev.load_bank(ROOT,r,stems),float(r['weight'])) for r in Ev.source_records(ROOT,spec)[0]]
    context,method=C.CTX['V38']; cfg=recipes['contexts'][context]
    if method!='TransferExpanded' or cfg['additions']['C3']!=4 or inputs['C3']['sha256']!=STATIC['C3']:raise ValueError('wrong assembly')
    for n,w in cfg['additions'].items():
        d=Ev.load_bank(ROOT,inputs[n],stems)
        streams.append((n,{s:nms(d[s],cfg['c4_nms'] if n=='C4' else .7) for s in stems},float(w)))
        if n=='C4':c4={s:nms(d[s],.9) for s in stems}
        if n=='Best':best=streams[-1][1]
        del d
    for n in ('R45Final','R45Best'):
        p=ROOT/f'runs/ops/r45-joint-production-20261207/attempt-02/results/prepared/{n}-nms70.json.gz'
        cand[n]=E.unpack(P.read(check(p,inputs[n]['cache_sha256'])))
    names=[r[0] for r in streams]
    if names.count('C3')!=1 or names.index('C3') in (names.index('R6'),names.index('R7')):
        raise ValueError('replace exactly one direct C3 slot, no witness')
    C.STATE.update(streams=streams,candidates=cand,method=method,best_weight=cfg['best_weight'],c4=c4,best=best,
        r6=names.index('R6'),r7=names.index('R7'),heads=[joblib.load(Ev.checked(ROOT,r)) for r in spec['heads']],fold=fold)
    jobs={};old={};arm={}
    for pool,(job,h,w) in TARGETS.items():
        v=P.read(HIST/job/'result.json')['job']
        if v['replace_c3'] or v['family']!=[['ECDet',2.]] or v['tau']!=.001 or v['r45']!=[['R45Final',w],['R45Best',w]]:
            raise ValueError('historical fixed recipe contract drift')
        jobs[pool]=v
        old[pool]=E.unpack(P.read(check(HIST/job/'predictions.json.gz',h)))
        arm[pool]={}
    def guard(extra=0):
        if time.process_time()-c0+extra>1175 or time.monotonic()-begin+extra>1470:raise TimeoutError('dual-pool CPU/wall cap')
    def check_ref(s,pool):
        st,out=C.predict((s,jobs[pool]))
        if st!=s or out!=old[pool][s]:raise ValueError('pointwise exact frozen REF failed: '+pool)
    # Qualify via the true output rows before reading the GT or computing AP.
    r0=time.process_time()
    for s in stems[:32]:
        for pool in TARGETS:check_ref(s,pool)
    # Both additional arms use identical work shapes. Leave explicit bootstrap margin.
    guard(1.20*(time.process_time()-r0)*(4*600-64)/64+160)
    for i,s in enumerate(stems[32:],32):
        for pool in TARGETS:check_ref(s,pool)
        if i%32==0:guard()
    put(RUN/'dual-pool-anchor.json',dict(outcome='POINTWISE_EXACT_BOTH_FROZEN_ANCHORS',images=600,
        heads_fitted=0,outputs=TARGETS,raw300_sha256=exp['raw300_sha256']))
    # Keep ECDet×2; change C3 bank exactly in situ; do not use replace_c3 job flag
    # because that historical convenience flag also controls appended families.
    j=names.index('C3'); n,_,w=C.STATE['streams'][j]
    if w!=4.:raise ValueError('C3 weight drift')
    C.STATE['streams'][j]=(n,candidate,w)
    for pool in TARGETS:
        for i,s in enumerate(stems):
            st,out=C.predict((s,jobs[pool]));arm[pool][st]=out
            if i%32==0:guard()
    del C.STATE['streams'];gc.collect()
    truth,_=E.truth_inputs(ROOT,spec,stems)
    scen=sorted(set(scene.values()));sid=np.asarray([scen.index(scene[s]) for s in stems])
    draw=np.random.default_rng(20261207).multinomial(len(scen),np.full(len(scen),1/len(scen)),size=600)[:,sid]
    result={}
    for pool in TARGETS:
        x,y=old[pool],arm[pool]
        a,b=score_competition(truth,x),score_competition(truth,y)
        pa,pb=Prepared(x,truth,stems),Prepared(y,truth,stems)
        all_=np.ones(len(stems),dtype=int)
        for prep,metrics in ((pa,a),(pb,b)):
            if np.max(np.abs(prep.evaluate(all_)-np.asarray(list(metrics['by_iou'].values()))))>1e-9:
                raise ValueError('bootstrap/official point mismatch')
        ds=[]
        for i,u in enumerate(draw):
            ds.append(100*float((pb.evaluate(u)-pa.evaluate(u)).mean()))
            if i%20==0:guard()
        hit0,hit1=event_sets(truth,x),event_sets(truth,y)
        result[pool]=dict(ref=a,replacement=b,delta_map_pp=100*(b['mAP50-95']-a['mAP50-95']),
            scene_paired_95pp=np.quantile(ds,[.025,.975]).tolist(),
            new_lost={str(t):dict(gain=len(n-o),loss=len(o-n)) for t,o,n in zip((.5,.75,.9,.95),hit0,hit1)})
    put(RUN/'dual-pool-score.json',dict(outcome='SCORED_EXACT_C3_X4_REPLACEMENT',pools=result,cpu_seconds=time.process_time()-c0,
        wall_seconds=time.monotonic()-begin,test1000_read=False,production_started=False,raw300_sha256=exp['raw300_sha256']))

if __name__=='__main__':
    if sys.argv[1:]==['dependency-only']:
        print(json.dumps(qualified_dependencies_only()['environment']))
    elif sys.argv[1:]==['score']:
        try:score()
        except Exception as e:
            put(RUN/'dual-pool-stop.json',dict(outcome='NATIVE_ONLY_DUAL_POOL_STOP',error=repr(e),no_gpu=True))
            raise
    else:raise SystemExit(2)
