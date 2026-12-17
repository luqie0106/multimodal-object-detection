"""MMD H600 two-pool hierarchy. Reuses 14e1e07 data contracts, scorer and exact matching."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import core as O
from core import (ROOT, OUT, R, submit, nms, make_pool, pool_features, Box, replace,
    ww, streams, labels, fold, heads, cfg, c4, best, ix, Counter, valid_box, CUTOFF,
    np, gc, pickle, time, hashlib, C, P, note, publish, W, os)
from hx250 import solve
from numba import njit

FAMILIES={'YOLO':list(range(12)), 'RT':[12], 'D-FINE':[13,16,21],
          'RF':[14], 'DEIMv2':[15,17,18,19,20], 'LT':[22,23], 'ECDet-IRX':[24]}
NAMES=('P2E2','P13E2')
ARMS=('H1','H2','H3','H4-W','H4-X','H2-EQ')
HIST=R/'mature-replay-20261217a/rank-hx'
assert labels[12:]==['RT1400-1024','DEIM-Native-Final','RF-native-Final','FullLocal-A',
    'R6','R7','XFinal','C3','Best','C4','R45Final','R45Best','ECDet']
view={v['id']:v['checkpoint_sha256'] for v in P.read(ROOT/'docs/MMD_R14_assets.json')['train1400_assets'] if v['id'].startswith('F1/')}
parents={}
for i,label in enumerate(labels):
    parents.setdefault(view[label] if i<12 else label,[]).append(i)
assert len(parents)==18 and [v for v in parents.values() if len(v)>1]==[[0,2,5],[1,11],[3,4],[7,8,9,10]]
def assignment(groups):
    assert sorted(i for g in groups.values() for i in g)==list(range(25))
    return np.array([next(j for j,g in enumerate(groups.values()) if i in g) for i in range(25)])
fam=assignment(FAMILIES); par=assignment(parents)
# H1 single-view checkpoints are left alone; H2 singleton families likewise.
multis=[np.bincount(m)[m]>1 for m in (par,fam)]
pilot=set(sorted(O.stems,key=lambda s:hashlib.sha256(s.encode()).digest())[:32])
order=[s for s in O.stems if s in pilot]+[s for s in O.stems if s not in pilot]
sys.path.insert(0,str(R/'ap-preservation-a-20261216a'))
import decode
assert C.sha(Path(decode.__file__))=='feb6d4d3e99fc09edd5342af2744eac5fd8a711c390e93fdf5e0fa16869b1d3c'
def sources(pp):
    # Native ID = original slot + index in its frozen post-native-NMS bank, per stem.
    rows=[]; ids=[]
    for i,boxes in enumerate(pp):
        for j,b in enumerate(boxes):
            if b.confidence < .001: continue
            a,b0,c,d=b.xyxy
            a,b0,c,d=max(a,0.),max(b0,0.),min(c,1.),min(d,1.)
            if c<=a or d<=b0:continue
            rows.append((b.category,b.confidence*ww[i],ww[i],i,a,b0,c,d))
            ids.append((i,j))
    return np.asarray(rows,np.float64),np.asarray(ids,dtype=np.int32)

@njit
def cluster(body, keys, order_idx, bypass, match):
    # Streaming FP32 sums exactly as ensemble_boxes 1.0.11 get_weighted_box,
    # except that unnormalized masses and leaf counts continue to the next layer.
    n=len(body)
    table=np.empty_like(body)
    sums=np.zeros((n,4),np.float32)
    owner=np.empty(n,np.int32)
    leader=np.empty(n,np.int32)
    k=0; start=0; prior=-1
    for j in order_idx:
        row=body[j]
        if keys[j]!=prior:
            start=k
            prior=keys[j]
        target=-1
        if k>start and not bypass[j]:
            q,v=match(table[start:k], row)
            if v>.75: target=q+start
        if target<0:
            target=k; k+=1
            table[target,:]=row
            leader[target]=j
        else:
            table[target,1]+=row[1]
            table[target,2]+=row[2]
        for d in range(4):
            sums[target,d]+=row[1]*row[d+4]
            if leader[target]!=j:
                table[target,d+4]=np.float32(sums[target,d]/table[target,1])
        owner[j]=target
    return table[:k].copy(), owner, leader[:k].copy()

def wbf(body, group, bypass):
    # Same IoU .75 as flat. Deterministic input order on exact mass ties.
    keys=group*12+body[:,0].astype(np.int64)
    order_idx=np.lexsort((-body[:,1],keys))
    return cluster(body,keys,order_idx,bypass,W.find_matching_box_fast._matching_box)

def inner(src,which):
    mapping=(par,fam)[which];slots=src[:,3].astype(np.int64)
    group=mapping[slots]
    z,m,l=wbf(src,group,~multis[which][slots])
    z[:,3]=group[l]
    count=np.bincount(m)
    return z,m,l,count

def cross(z,n,total):
    # Preserve original flat avg overflow policy on terminal leaf count, not group count.
    t,m,l=wbf(z,np.zeros(len(z),np.int64),np.zeros(len(z),np.bool_))
    leaf=np.bincount(m,weights=n)
    assert leaf.sum()==n.sum()
    conf=np.minimum(1.,t[:,1]*np.minimum(25.,leaf)/(leaf*total))
    ids=np.flatnonzero(conf>CUTOFF)
    ids=ids[np.argsort(-conf[ids],kind='stable')]
    shortlist=[]; picked=[]
    for j in ids:
        x,y,X,Y=t[j,4:]
        box=Box(int(t[j,0]),((x+X)/2,(y+Y)/2,X-x,Y-y),float(conf[j]))
        if valid_box(box):
            picked.append(j);shortlist.append(box)
            if len(picked)==200:break
    return shortlist, m, np.asarray(picked,dtype=np.int32)

def tail(s,pp,boxes):
    pool,kinds=make_pool(boxes,c4[s],best[s],sum(ww),cfg['best_weight'])
    x=pool_features(pool,pp[ix['R6']],pp[ix['R7']],kinds,'TransferExpanded')
    rc=np.clip(heads[fold[s]].predict(x),.001,1.)
    assert np.isfinite(rc).all()
    ranked=[replace(b,confidence=float(np.sqrt(b.confidence*v))) for b,v in zip(pool,rc)]
    final=submit(nms(ranked,.9),0)
    assert len(final)<=100 and all(valid_box(b) for b in final)
    # Positive indices identify main proposals; negative codes identify C4 and Best.
    bank={id(b):i for i,b in enumerate(boxes)}
    traces={id(v):bank.get(id(b),-int(k)) for b,v,k in zip(pool,ranked,kinds)}
    return final,np.asarray([traces[id(v)] for v in final],np.int16)

def decode_families(z,budget,pre,m,ids):
    # Cross-family observation bank Y: no flat boxes as votes, no top-k inside families.
    # Exact matching values on the stored binary64 mass. True family capacity one per
    # output per threshold. An absent leaf never contributes its configured weight.
    right={}; eligible={int(i):j for j,i in enumerate(ids)}
    avg={}; local={}; peaks=np.zeros(len(pre)); owner={}
    for j,q in enumerate(z):
        f=int(q[3]);x,y,X,Y=q[4:]
        key=(int(q[0]),max(0.,x),max(0.,y),min(1.,X),min(1.,Y))
        if key[3]<=key[1] or key[4]<=key[2]:continue
        mass=min(float(q[1]),float(budget[f]))
        k=(f,*key)
        if k not in right or right[k][0]<mass:right[k]=(mass,j)
        if m[j] in eligible:
            a=eligible[m[j]];pk=mass/budget[f]
            if pk>local.get(key,-1.):
                local[key]=pk; owner[key]=j
            peaks[a]=max(peaks[a],pk)
    for i,b in enumerate(pre):
        key=(b.category,*b.xyxy)
        if key not in avg or peaks[i]>avg[key][0]:avg[key]=(peaks[i],i)
    allx={key:t[0] for key,t in avg.items()};allx.update(local)
    L=sorted(allx,key=lambda k:(-allx[k],*k))
    Y=np.asarray([(*key[1:],v,key[0],j) for key,(v,j) in right.items()],float).reshape(-1,8)
    vals=[int(v*2**100) for v,_ in right.values()]
    denom=int(10*sum(ww)*2**100)
    edge=[{} for _ in L]
    for i,j,n in decode.sparse(np.asarray(L,float).reshape(-1,5),Y,decode.TS):
        first=int(Y[j,6])*10
        for g in range(first,first+n):edge[i].setdefault(g,[]).append(j)
    for row in edge:
        for q in row.values():q.sort(key=lambda j:-vals[j])
    Yid=Y[:,7].astype(np.int32)
    for arm in ('H4-W','H4-X'):
        idx=(list(range(len(L))) if arm=='H4-X' else
             sorted([i for i,k in enumerate(L) if k in avg],key=lambda i:(-avg[L[i]][0],*L[i])))
        sel,gains,_,_,_,terms,*_=solve([edge[i] for i in idx],vals,cap=200)
        boxes=[]; geom=[]
        for j,g in zip(sel,gains):
            key=L[idx[j]];score=g/denom
            if arm=='H4-X' and key in local:
                b=decode.C.box_at(Box(int(key[0]),(),score),key[1:])
                geom.append(-1-owner[key])
            else:
                b=replace(pre[avg[key][1]],confidence=score);geom.append(avg[key][1])
            boxes.append(b)
        a=np.asarray(terms,dtype=np.int32)[:,:70]
        r,c=np.nonzero(a>=0)
        lineage=np.column_stack((r,c,Yid[a[r,c]])).astype(np.int32)
        yield arm,boxes,(np.array(geom,np.int32),lineage)

def image(s,stats):
    pp=[bank[s] for _,bank,_ in streams]
    src,seq=sources(pp)
    details={'raw':seq}
    out={};total=sum(ww)
    def result(arm,boxes,route):
        out[arm],which=tail(s,pp,boxes)
        details[arm]=(route,which)
        stats[arm+'_head']+=len(boxes)
        stats[arm+'_C4']+=int((which==-1).sum());stats[arm+'_Best']+=int((which==-2).sum())
    stats['native']+=len(src)
    a,b,l,n=inner(src,0)
    details['parent']=(b,l)
    stats['parent']+=len(a)
    pre,m,ids=cross(a,n,total)
    result('H1',pre,(m,ids))
    z,b,l,n=inner(src,1)
    details['family']=(b,l)
    stats['family']+=len(z)
    budget=np.bincount(fam,weights=ww)
    assert np.allclose(z[:,1].sum(),src[:,1].sum(),rtol=1e-12,atol=1e-12)
    stats['family_above_budget']+=int((z[:,1]>budget[z[:,3].astype(np.int64)]).sum())
    pre,m,ids=cross(z,n,total)
    result('H2',pre,(m,ids))
    leader=z.copy();leader[:,4:]=src[l,4:]
    rep,mp,ip=cross(leader,n,total);result('H3',rep,(mp,ip))
    for arm,boxes,graph in decode_families(z,budget,pre,m,ids):
        result(arm,boxes,graph)
    equal=z.copy()
    equal[:,1:3]*=(total/7/budget[equal[:,3].astype(np.int64)])[:,None]
    rep,mp,ip=cross(equal,n,total);result('H2-EQ',rep,(mp,ip))
    return out,details

def geometry(x,y):
    def count(rows):return Counter((b.category,*b.xywh) for b in rows)
    common=sum(sum((count(x[s])&count(y[s])).values()) for s in O.stems)
    m,n=sum(map(len,x.values())),sum(map(len,y.values()))
    return dict(shared=common,lost=m-common,added=n-common,old=m,new=n)

def score(name,data,stats):
    a0=O.old[name]
    report=dict(pool=name,baseline=O.stat(a0),weights=ww.copy(),family_wa=np.bincount(fam,weights=ww),
                stages=dict(stats),arms={},comparisons={})
    scores={}
    for arm in ARMS:
        pred={s:data[arm][s] for s in O.stems}
        seal=O.save(pred,name+'-'+arm)
        a=O.evaluate(pred,name+'-'+arm);scores[arm]=a
        d=O.delta(a,a0)
        report['arms'][arm]=dict(**O.stat(a),**d,sha256=seal,geometry=geometry(pred,O.refs[name]))
        note('RESULT',name,arm,'mAP',a['ap'][0,0],'delta',d['delta'][0])
        publish(name+'-results.json',report)
    for arm,other in [('H2-EQ','H2'),('H3','H2'),('H4-W','H2'),('H4-X','H2'),('H4-X','H4-W'),('H2','H1')]:
        report['comparisons'][arm+' vs '+other]=O.delta(scores[arm],scores[other])
    for arm,flat in [('H4-W','W-only'),('H4-X','HX')]:
        with np.load(HIST/(name+'-'+flat+'.npz')) as q:
            assert list(q['stems'])==O.stems
            report['comparisons'][arm+' vs flat '+flat]=O.delta(scores[arm],q)
    publish(name+'-results.json',report)

def run():
    publish('inputs.json',dict(labels=labels,parents=parents,families=FAMILIES,stems=O.stems,fold=fold,
            first19=O.records,native={k:O.oldm['inputs'][k] for k in ('C3','Best','C4','R45Final','R45Best')},
            IRX=dict(path=str(O.IRX),sha=O.PROTECTED[O.IRX]),heads=O.spec['heads'],
            controls={k:O.scope[k]['sha256'] for k in NAMES}))
    for name in NAMES:
        O.run(name,'REF')   # H0: entire old path and exact per-image equality, not a rounded AP check
    note('H0_PASS',[(name,O.old[name]['ap'][0,0]) for name in NAMES])
    decode.sparse(np.zeros((1,5)),np.zeros((1,8)),decode.TS)
    # Compile once on a table of one trivially unmerged row; service time includes this.
    body=np.ones((1,8),float);wbf(body,np.array([0]),np.ones(1,np.bool_))
    for pos,name in enumerate(NAMES):
        O.switch(name);data={arm:{} for arm in ARMS};stats=Counter()
        t=time.process_time()
        with (OUT/(name+'-lineage.pkl')).open('xb') as f:
            for i,s in enumerate(order,1):
                if i%20==0: O.memcheck()
                result,rec=image(s,stats)
                pickle.dump((s,rec),f,5)
                for key in ARMS:data[key][s]=result[key]
                if i==32:
                    expected=(time.process_time()-t)/32*(568+600*(1-pos))*1.20+35
                    note('PILOT',name,i,'forecast_remaining_cpu_s',expected,'current',time.process_time(),dict(stats))
                if i%100==0:note('RUNNING',name,i,dict(stats))
        score(name,data,stats)
        del data;gc.collect()
    note('COMPLETE')
if __name__=='__main__':
    run()
