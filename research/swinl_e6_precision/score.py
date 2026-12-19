"""Separate CUDA-hidden formal H600 metrics, two unchanged IRX mature S0 pools."""
from common import *
import gzip,math,signal,subprocess,time
from importlib.metadata import version

NEW=ARMS[1:]

def check_resources(c,t0,guard,d=0):
    guard.check()
    r=resources(c)
    req(not r['swap_now'] and r['cpu_s']+d<CPU_S-4 and time.monotonic()-t0+d<CPU_WALL-6 and size()<DISK,
        'scoped elapsed CPU/wall/storage exceeded; retain sealed input/arms')

def px_rows(y,w,h):
    req(set(y)=={'boxes','labels','scores'} and len(y['boxes'])==len(y['labels'])==len(y['scores'])<=1000,
        'invalid serialized native decoded row alignment')
    out=[]
    for (x,y2,u,v),k,p in zip(y['boxes'],y['labels'],y['scores']):
        req(type(k)==int and 0<=k<12 and math.isfinite(p) and 0<=p<=1 and all(map(math.isfinite,(x,y2,u,v))),
            'box/class/score infeasible')
        if p<.001:continue
        x=max(x,0);y2=max(y2,0);u=min(u,w);v=min(v,h)
        if x<u and y2<v:out.append([k,(x+u)/(2*w),(y2+v)/(2*h),(u-x)/w,(v-y2)/h,p])
    return out

def sealed():
    g=rd(OUT/'complete.json');s=rd(ck(OUT/'export-seal.json',g['export_seal_sha']))
    q=rd(QUEUE);row=[x for x in q['tasks'] if x['spec']['id']==RUN_ID]
    req(len(row)==1 and row[0]['status']=='done' and row[0]['release_proof']['safe']
       and row[0]['formal_terminal']['sha256']==sha(OUT/'complete.json') and g['verified_gpu_release']
       and g['outcome']=='COMPLETE' and s['outcome']=='TRUE_L_E6_FIVE_ARMS_H600_SEALED'
       and s['checkpoint_sha256']==CP and s['prior_native_sha256']==OLD_NATIVE
       and s['arms']==list(ARMS) and s['images']==s['native_equal_images']==600 and s['updates']==0,
       'not the real neutral sealed 600-image output with certified device release')
    ds=ck(OUT/'five-arms.jsonl.gz',s['bank_sha256'])
    req(ds.stat().st_size==s['bytes'],'sealed bank byte length mismatch')
    return s,ds,q

def run(tag):
    t0=time.monotonic();c=cg()
    p=ready(tag);seal,d,q=sealed()
    for f,h in POOL_ASSET.items():ck(f,h)
    req(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 'MMD_GPU_LOCK_FD' not in os.environ
        and os.sched_getaffinity(0)=={6} and int((c/'memory.max').read_text())==CPURAM
        and int((c/'memory.swap.max').read_text())==0,'scoring only under original CUDA-hidden single-core budget')
    sys.path[:0]=[str(HIST),str(ROOT)]
    import numpy as np
    import e6_mature_replay as old
    import lb_frozen_mature_replay as lb
    from e05_competition_eval import score_competition
    Gd=module(HOST,'verified_runtime_guard')
    guard=Gd.RuntimeGuard(lambda x:print(json.dumps(x),flush=True))
    def ckres(d=0):check_resources(c,t0,guard,d)
    ckres()
    e=old.read(old.MANIFEST)['environment']
    req({k:version(k) for k in e}==e and sha(CORE)==old.CORE_SHA and sha(ROOT/old.read(old.MANIFEST)['inputs']['C3']['path'])==old.C3_SHA,
        'historical E05/pool/class bank identity mismatch')
    core=old.mod(CORE,'frozen_dual_s0_identity')
    S,gt,_,_,_=core.evaluation()
    b=lb.swb(core)
    m=rd(MANIFEST)['images'];plain={a:{} for a in ARMS}
    with gzip.open(d,'rt') as f,NATIVE.open() as oldrows:
        for r,l in zip(m,f,strict=True):
            z=json.loads(l);s=Path(r['file_name']).stem
            req((z['image_id'],z['image'],z['width'],z['height'])==(r['id'],r['file_name'],r['width'],r['height'])
              and set(z['arms'])==set(ARMS) and json.loads(next(oldrows))==dict(image=r['file_name'],image_id=r['id'],**z['arms']['NATIVE']),
              'exact order/native comparator mismatch in re-opened file')
            for a in ARMS:plain[a][s]=px_rows(z['arms'][a],r['width'],r['height'])
        req(not oldrows.read(),'old native parity at readback')
    p=OUT/'scoring'
    p.mkdir(exist_ok=True)
    core.OUT=p
    def write_new(f,z):
        if not f.is_file():publish(f,z)
        else:req(rd(f)==z,'scoring receipt already written yet not equal')
    # Standalone competition evaluator directly on decoded outputs. Pool
    # ingress (including original fixed NMS .70) is evaluated separately.
    native={}
    for a in ARMS:
        one=OUT/f'native-{a.lower()}.json'
        if one.exists():
            j=rd(one);req(j['source_bank_sha256']==seal['bank_sha256'] and j['arm']==a,'stale existing standalone receipt')
        else:
            ckres()
            j=dict(arm=a,source_bank_sha256=seal['bank_sha256'],metrics=score_competition(gt,core.take(plain[a])))
            publish(one,j)
        native[a]=j['metrics']['mAP50-95']
    req(abs(native['NATIVE']-rd(E6/'native-score.json')['native']['mAP50-95'])<1e-8,
        'formal unchanged standalone E05 differs from sealed historical native ledger')
    converted={a:core.take(plain[a],thr=.7,minp=.001) for a in ARMS}
    del plain
    old_l,_=old.bank(core)
    req(all(old_l[s]==converted['NATIVE'][s] for s in core.stems),'exact old same L fusion ingress bank mismatch')
    prev=old.read(old.PRECEDENT)
    results={}
    for pool,(prior,total,refsha) in old.ANCHORS.items():
        core.switch(pool)
        req(len(core.labels)==25 and core.labels.count('C3')==1 and core.ww[core.labels.index('C3')]==4
           and core.ww.sum()==total and core.scope[pool]['recipe']==prev[prior]['job']
           and not prev[prior]['job']['replace_c3'],'frozen 25-route pool identity changed')
        ck(core.DATA/'fixed_pool'/pool/'predictions.json.gz',refsha)
        with np.load(HIST/'ledger'/f'{pool}-LB.npz',allow_pickle=False) as f:
            req(list(f['stems'])==core.stems,'old LB duplicate/different stem ledger')
            base=dict(f)
        baseline=float(base['ap'][0,0])
        initial=core.ww.copy()
        results[pool]=dict(native_LB_baseline_pct=baseline,arms={})
        for a in NEW:
            k=pool+'-'+a
            done=p/(k+'-result.json')
            if done.exists():
                r=rd(done)
                req(r['source_bank_sha256']==seal['bank_sha256'] and r['scope']==k,'stale emitted arm')
                results[pool]['arms'][a]=r;continue
            qref={}
            core.ww=np.r_[initial,2.,2.]
            try:
                tc=time.monotonic();cc=resources(c)['cpu_s']
                for j in range(0,600,30):
                    block=p/f'{k}-{j:03}.json.gz'
                    stems=core.stems[j:j+30]
                    if block.exists():
                        x=rd(block.with_suffix('.seal.json'))
                        req(x['source_bank_sha256']==seal['bank_sha256'] and x['scope']==k and x['stems']==stems
                             and sha(block)==x['sha256'],'stale replay block')
                        with gzip.open(block,'rt') as src:z=json.load(src)
                        req(list(z)==stems,'block ordered image scope')
                        qref.update(core.E.unpack(z))
                        continue
                    block_doc={}
                    for s in stems:
                        sources=[x[s] for _,x,_ in core.streams]+[converted[a][s],b[s]]
                        pred=core.compose(sources,s,'REF')['REF']
                        block_doc[s]=[[t.category,*t.xywh,t.confidence] for t in pred];qref[s]=pred
                    tmp=block.with_name('.'+block.name+'.pending')
                    with tmp.open('xb') as f:
                        f.write(gzip.compress(json.dumps(block_doc,allow_nan=False,separators=(',',':')).encode(),
                                              compresslevel=1,mtime=0))
                        f.flush();os.fsync(f.fileno())
                    commit(tmp,block)
                    write_new(block.with_suffix('.seal.json'),dict(scope=k,source_bank_sha256=seal['bank_sha256'],
                                                                  stems=stems,sha256=sha(block)))
                    ckres()
                    if pool=='P2E2' and a=='OFFSET' and len(qref)==30:
                        cost=max(time.monotonic()-tc,resources(c)['cpu_s']-cc)
                        if not (OUT/'cpu-prefix30.json').exists():
                            proj=1.12*cost*(4800-30)/30+150
                            publish(OUT/'cpu-prefix30.json',dict(images=30,kept=True,projected_remaining=max(0,proj),
                                                                 usable=proj<CPU_S-resources(c)['cpu_s']))
                            ckres(proj)
                ckres()
                aa=core.evaluate(qref,k)
                inc=core.delta(aa,base)
                r=dict(scope=k,source_bank_sha256=seal['bank_sha256'],**core.stat(aa),paired_vs_own_native=inc)
                publish(done,r)
                results[pool]['arms'][a]=rd(done)
                print(k,baseline,aa['ap'][0,0],inc['delta'][0],flush=True)
            finally:core.ww=initial.copy()
    ckres()
    publish(OUT/'score-result.json',dict(outcome='FORMAL_L_E6_FIVE_ARMS_AND_TWO_MATCHED_MATURE_POOLS',source_revision=rd(OUT/'ready.json')['source'],
          checkpoint_sha256=CP,comparison_stage='H600 E05 (standalone) and matched IRX S0 before SAM (mature)',
          phase_resource_total=resources(c),scoring_wall_s=time.monotonic()-t0,native=native,pools=results,
          source_bank_sha256=seal['bank_sha256'],gpu=False,training=False,no_test1000=True,selection=False))
if __name__=='__main__':
    run(sys.argv[1])
