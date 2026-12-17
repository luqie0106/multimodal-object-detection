import os,sys,time,hashlib,json
from pathlib import Path
from importlib.metadata import version
from collections import Counter
from dataclasses import replace
import numpy as np
import joblib
ROOT=Path.cwd(); OUT=Path(__file__).parent
R=ROOT/'runs/research'; src=R/'irx-real-k-pair-20261217a/source'
sys.path[:0]=[str(ROOT),str(src)]
from contract import DATA,F as IRX,REF_P,REF_SHA,PROTECTED
from research.r45 import evaluate as Ev
from research import rpsb_final60_pool as C
import r38_r39_evaluate as E
import r15_score as P
from r9_cpu.d2_rt_duplicates_lib import nms
from e05_competition_eval import Box
from postproc_eval import fuse,submit,CUTOFF
from research.r44_production.fusion import make_pool,pool_features
import ensemble_boxes.ensemble_boxes_wbf as W
assert not os.environ['CUDA_VISIBLE_DEVICES'] and os.sched_getaffinity(0)=={6}
oldm=P.read(ROOT/'runs/ops/rpsb-final60-pool-20261208/attempt-06/results/manifest.json')
assert {k:version(k) for k in oldm['environment']}==oldm['environment']
for k,v in oldm['source_sha256'].items():assert C.sha(ROOT/k)==v,k
recipe,_=Ev.frozen_assets(ROOT);spec=P.read(ROOT/'mmd_r38_r39_v16.json')
allstem=[p.stem for p in Ev.validation_images(Ev.checked(ROOT,spec['manifest']),ROOT)]
assert len(allstem)==len(set(allstem))==600
chosen=set(allstem)
stems=[s for s in allstem if s in chosen]
fold={r['stem']:i for i,x in enumerate(P.read(Ev.checked(ROOT,spec['folds']))['folds']) for r in x}
heads=[joblib.load(Ev.checked(ROOT,r)) for r in spec['heads']];assert all(m.n_features_in_==32 for m in heads)
def take(doc,selector='',thr=None,minp=.001):
    for k in selector.replace('\\','.').split('.'):
        if k:doc=doc[k]
    assert set(doc)==set(allstem)
    rows=E.unpack({s:doc[s] for s in stems})
    if thr is not None:return {s:nms([b for b in rows[s] if b.confidence>=minp],thr) for s in stems}
    return rows
def bank(r):return take(P.read(Ev.checked(ROOT,r)),r.get('selector',''),r.get('nms'),0.)
records,_=Ev.source_records(ROOT,spec)
streams=[(r['name'],bank(r),float(r['weight'])) for r in records]
native={n:bank(oldm['inputs'][n]) for n in ('C3','C4','Best')}
cfg=recipe['contexts'][C.CTX['V38'][0]]
for n,w in cfg['additions'].items():
    streams.append((n,{s:nms(native[n][s],cfg['c4_nms'] if n=='C4' else .7) for s in stems},float(w)))
jr=ROOT/'runs/ops/r45-joint-production-20261207/attempt-02/results/prepared'
job=P.read(DATA/'fixed_pool/summary.json')['P13E2']['recipe']
assert job==P.read(ROOT/'runs/ops/ecdet-closeout-fusion-20261210/results/summary.json')['V38-dual44-control-ECDet2']['job']
assert job['family']==[['ECDet',2.]] and job['version']=='V38' and job['tau']==.001 and not job['replace_c3']
for n,w in job['r45']:
    q=jr/f'{n}-nms70.json.gz';assert C.sha(q)==oldm['inputs'][n]['cache_sha256']
    streams.append((n,take(P.read(q)),float(w)))
assert C.sha(IRX)==PROTECTED[IRX] and C.sha(REF_P)==REF_SHA
streams.append(('ECDet',take(P.read(IRX),'rows',.7),2.))
exact=take(P.read(REF_P))
labels=[n for n,_,_ in streams];ww=np.array([w for _,_,w in streams]);print('SLOTS',labels,ww,sum(ww),flush=True)
ix={n:labels.index(n) for n in ('XFinal','ECDet','R6','R7')}
assert len(labels)==len(set(labels))==25 and abs(sum(ww)-42.5)<1e-12 and ww[ix['ECDet']]==2 and ww[ix['XFinal']]==4
c4={s:nms(native['C4'][s],.9) for s in stems};best={s:nms(native['Best'][s],.7) for s in stems}
def trace(per,thr):
    corners=[[[max(0.,min(1.,v)) for v in b.xyxy] for b in xs] for xs in per]
    rs=W.prefilter_boxes(corners,[[b.confidence for b in r] for r in per],[[b.category for b in r] for r in per],ww,.001)
    clusters=[];joined=[]
    for ls in rs.values():
        m=[]; weighted=np.empty((0,8))
        for r in ls:
            j,_=W.find_matching_box_fast(weighted,r,thr)
            if j<0:m.append([r.copy()]);weighted=np.vstack((weighted,r.copy()))
            else:m[j].append(r);weighted[j]=W.get_weighted_box(m[j],'avg')
        for j,c in enumerate(m):weighted[j,1]=weighted[j,1]*min(len(ww),len(c))/ww.sum()
        clusters.extend(m);joined.extend(weighted)
    order=np.asarray(joined)[:,1].argsort()[::-1]
    boxes=[]
    for j in order:
        row=joined[j];x,y,X,Y=row[4:]
        boxes.append(Box(int(row[0]),((x+X)/2,(y+Y)/2,X-x,Y-y),min(float(row[1]),1.)))
    return boxes,[clusters[j] for j in order]
import gzip,pickle,math,gc
from e05_competition_eval import valid_box
def publish(path,x):
    (OUT/path).write_text(json.dumps(x,indent=2,allow_nan=False,default=lambda a:a.tolist()))
def note(*a):
    print(*a,'cpu_s',round(time.process_time(),3),'wall_s',round(time.monotonic()-t0,3),flush=True)
def memcheck():
    mem=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))
    if mem<1400*1024: raise RuntimeError(('mem-pressure',mem))
def cap(v):
    if len(v)<=200:return v
    idx=set(sorted(range(len(v)),key=lambda i:-v[i].confidence)[:200])
    return [b for j,b in enumerate(v) if j in idx]
ix['RF']=labels.index('RF-native-Final')
trio={ix['RF'],ix['XFinal'],ix['ECDet']}
def compose(pp,s,mode):
    if mode=='P200':
        per=[cap(v) for v in pp]
    elif mode=='FD05':
        per=pp.copy()
        for i in (ix['ECDet'],ix['XFinal']):per[i]=[b for b in per[i] if b.confidence>=.05]
    elif mode=='K':
        per=pp.copy();per[ix['ECDet']]=kjoined[s]
    else:
        per=pp
    thr=.70 if mode=='W70' else .75
    if mode in ('REF','K'):
        fused=fuse(per,thr,ww.tolist())
    else:
        fused,cl=trace(per,thr)
    pool,kinds=make_pool(fused,c4[s],best[s],sum(ww),cfg['best_weight'])
    rc=np.clip(heads[fold[s]].predict(pool_features(pool,pp[ix['R6']],pp[ix['R7']],kinds,'TransferExpanded')),.001,1.)
    def post(utility):
        ranked=[replace(b,confidence=float(np.sqrt(b.confidence*v))) for b,v in zip(pool,utility)]
        return submit(nms(ranked,.9),0)
    z={mode:post(rc)}
    if mode in ('REF','K'):return z
    lookup={id(b):j for j,b in enumerate(fused[:200])}
    sub=rc.copy()
    for i in np.flatnonzero(kinds==0):
        j=lookup.get(id(pool[i]))
        if j is None:
            j=next(t for t,b in enumerate(fused) if b is pool[i])
        m=cl[j]
        marks=[r for r in m if int(r[3]) in trio]
        if marks:
            peak=max(r[1]/r[2] for r in marks)
            u=len(set(int(r[3]) for r in marks))
            sub[i]=peak*math.sqrt(u/3)
            hits['members_'+str(u)]+=1
    hits['WBF_eligible']+=int((kinds==0).sum())
    hits['pool']+=len(pool);hits['before']+=sum(map(len,pp));hits['after']+=sum(map(len,per))
    z[mode+'-parallel']=post((rc+sub)*.5)
    z[mode+'-substitute']=post(sub)
    return z
def evaluation():
    sys.path.insert(0,str(R/'ap-preservation-a-20261216a'))
    import assess as S
    S.ledger.Counter=Counter
    gt,_=E.truth_inputs(ROOT,spec,stems)
    assert list(gt)==stems and sum(map(len,gt.values()))==4028
    fdoc=P.read(Ev.checked(ROOT,spec['folds']))['folds']
    group={r['stem']:str(r['scene']) for fold in fdoc for r in fold}
    gs=sorted(set(group.values()))
    assert len(gs)==364
    gm={g:i for i,g in enumerate(gs)}
    gids=np.array([gm[group[x]] for x in stems])
    draw=np.random.default_rng(20261207).multinomial(len(gs),np.full(len(gs),1/len(gs)),size=600)[:,gids]
    ws=np.vstack([np.ones(600,dtype=int),draw,*[np.array([int(fold[s]==k) for s in stems]) for k in range(5)]])
    cnt=np.array([np.bincount([b.category for b in gt[s]],minlength=12) for s in stems])
    keys={(s,j):i for i,(s,j) in enumerate((s,j) for s in stems for j in range(len(gt[s])))}
    return S,gt,ws,cnt,keys
def delta(a,r):
    u,v=a['winners']>=0,r['winners']>=0
    de=a['ap']-r['ap']
    return dict(delta=de[0],ci95=np.quantile(de[1:601],(.025,.975),axis=0),fold=de[601:,0],new=(u&~v).sum(0),loss=(v&~u).sum(0),old=v.sum(0),class_delta=(a['per_class']-r['per_class']).mean(1))
def stat(p):
    return dict(ap=p['ap'][0],per_class=p['per_class'],rows=p['lengths'].sum())
def evaluate(p,label):
    S,gt,ws,cnt,keys=evaluation()
    a=S.assess_arm(p,gt,stems,ws,cnt,keys,None,label)
    np.savez_compressed(OUT/(label+'.npz'),stems=stems,**{k:a[k] for k in ('ap','winners','per_class','lengths')})
    return a
def save(p,tag):
    path=OUT/(tag+'.pkl')
    with path.open('xb') as f:pickle.dump(p,f,5)
    note('SEALED',tag,C.sha(path))
    return C.sha(path)
t0=time.monotonic()
scope=P.read(DATA/'fixed_pool/summary.json')
frozen=P.read(ROOT/'runs/ops/ecdet-closeout-fusion-20261210/results/summary.json')
refs={}; old={}
prior=R/'compression-20261217a/adaptation/p13'
prior_sha=P.read(prior/'sealed-p13.json')['seal']
assert C.sha(prior/'sealed-p13.pkl')==prior_sha=='b6c4870e27f1bb0999c8843a5bdc55b2c522a5c8e6eb08cbac94e9f915093fb4'
with (prior/'sealed-p13.pkl').open('rb') as f:a0,admit=pickle.load(f)
assert a0==exact
del a0
for name,v in (('P2E2','dual22'),('P13E2','dual44')):
    record=scope[name]; prev=DATA/'fixed_pool'/name/'predictions.json.gz'
    assert record['recipe']==frozen[f'V38-{v}-control-ECDet2']['job']
    assert C.sha(prev)==record['sha256']
    refs[name]=exact if name=='P13E2' else take(P.read(prev))
    assert record['sha256']==(REF_SHA if name=='P13E2' else '144c048edc8a3fc6a792388f67d4cee9efaa34fa4108efcb5139acd34e402388')
def switch(name):
    for label,w in scope[name]['recipe']['r45']:ww[labels.index(label)]=w
    assert ww.sum()==(38.5 if name=='P2E2' else 42.5)
def run(name,mode):
    global hits
    switch(name); hits=Counter();tag=name+'-'+mode
    preds={};note('BEGIN',tag)
    for i,s in enumerate(stems,1):
        if i%50==0:
            memcheck()
            if i%100==0:note('RUNNING',tag,i)
        pp=[v[s] for _,v,_ in streams]
        z=compose(pp,s,mode)
        if mode=='REF':assert refs[name][s]==z['REF'],('REF',name,s)
        if mode=='FD05' and name=='P13E2':
            assert admit[s]==z[mode],('FD05',name,s)
            del z[mode]
        for k,boxes in z.items():
            assert len(boxes)<=100 and all(valid_box(b) for b in boxes)
            preds.setdefault(k,{})[s]=boxes
    seal=save(preds,tag) if mode!='REF' else scope[name]['sha256']
    result=dict(source=C.sha(Path(__file__)),protocol=C.sha(OUT/'PROTOCOL.md'),seal=seal,weights=ww,slots=labels,stages=dict(hits),arms={})
    for k,p in preds.items():
        a=evaluate(p,name+'-'+k)
        if mode=='REF':
            assert abs(a['ap'][0,0]-scope[name]['irx_pct']['mAP50-95'])<1e-8
            old[name]=a
        d=delta(a,old[name]);result['arms'][k]=dict(**stat(a),**d)
        note('RESULT',name,k,a['ap'][0,0],d['delta'][0],d['ci95'][:,0],d['fold'])
        result['cpu_s']=time.process_time()
        publish(tag+'.json',result)
    del preds;gc.collect()
def join_k():
    fo=P.read(src.parent/'forward.json');p=src.parent/'crops.jsonl.gz'
    assert fo['whole_image_forwards']==0 and fo['crop_sha']==C.sha(p)
    raw=E.unpack(P.read(IRX)['rows']); out=dict(streams[ix['ECDet']][1])
    with gzip.open(p,'rt') as f:
        for row in f:
            s,r=json.loads(row)
            extra=E.unpack({s:[b for _,b,status in r if status=='kept' and b[5]>=.001]})[s]
            out[s]=nms([b for b in raw[s] if b.confidence>=.001]+extra,.7)
    return out
run('P2E2','REF')
run('P2E2','FD05')
# Reuse the archived complete P13E2 REF and bootstrap vectors; no duplicate scoring.
with np.load(prior/'ledger-ap.npz') as priorfile:
    assert list(priorfile['stems'])==stems
    old['P13E2']=dict(ap=priorfile['ref_ap'],winners=priorfile['ref'],per_class=np.array(P.read(prior/'result-ap.json')['ref_class']))
for mode in ('P200','W70','FD05'):
    for name in ('P13E2','P2E2'):
        if mode=='FD05' and name=='P2E2':continue
        run(name,mode)
kjoined=join_k()
run('P2E2','K')
note('FINISHED',time.process_time())
