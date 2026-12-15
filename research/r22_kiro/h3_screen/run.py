"""H3 stage1 only. Existing H600 data, frozen shadow head and fixed HS seats."""
import os,sys,time,gc
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np

ROOT=Path.cwd()
OUT=ROOT/'runs/research/r22-r-h3-screen-20261215'
SRC=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(SRC/'h1'))
import transfer as H1
from r22 import sha,read,compact
import r15_score as P
from rank import C as T
from e05_competition_eval import Box,iou
from postproc_eval import submit
from r9_cpu.d2_rt_duplicates_lib import nms
from research.e0_round18 import e0 as E0
from research.r44_production import fusion as F

HOM=('RF-native-Final','XFinal')
H1DIR=ROOT/'runs/research/r22-r-h1-20261215'
H2DIR=ROOT/'runs/research/r22-r-h2-20261215'
XH=T.XH
EDGE=H2DIR/'XFinal-H-edge.pt'
IRX=ROOT/'runs/research/irx-r12-20261213a/train/final_export/final_ema_h600_raw_top300.json'
IRX_REF=IRX.parents[1]/'fixed_pool/P13E2/predictions.json.gz'
RF=ROOT/'runs/val/mmd-r12-rf-native/job-20261128-210723/result/candidates.json.gz'
G1=ROOT/'runs/research/sam-geometry-20261212'
HG=ROOT/'runs/research/kiro-hedge-hg1-20261213-01'
SCORE=ROOT/'runs/research/kiro-sam-n/scores/P13E2.json.gz'
sys.path.insert(0,str(HG/'research/kiro/hedge'))
import hedge as HG1

NAME='P13E2'
ARMS=('REF','parallel','replace')
W3=(2.,4.,4.)
PIN={'H1':'1138b6ca833474409d5caeedd767666436280b1978a738bc3fc8174873348e5f',
     'D':'130487c7593187563636cb9f7ebc6505fad82c10c9a620e40c8d42c2631e57b3',
     'R':'afc2e94e017b341907d0b561b46605389bbadae357856c92a29abfc5b83af895',
     'X-edge':'cf96d1c6742c1e2a70522d7fe8aad1ffd708bf6f3d4cfe54a8b74fb29252b47b',
     'IRX':'537443f994342e54f44e391e373c24bfd90bcdfe6d3e97ae30b917d902202fec',
     'IRX_REF':'21a645b25f94d324d23c1e4cb213c709d511d945eae00b23e01967a627876db2',
     'Agree20':'e16f3fa662eefbf264b108533b489066d9bb891e73cc7d00bd7df3ede7f4dca8'}
T0=time.monotonic()
def log(*v):print(*v,'core',round(time.process_time(),2),'wall',round(time.monotonic()-T0,2),flush=True)

def bounds(actual,ref):
    assert len(actual)==len(ref)
    if not actual:return 0.,0.
    assert all(a.category==b.category for a,b in zip(actual,ref))
    score=max(abs(a.confidence-b.confidence) for a,b in zip(actual,ref))
    geom=max(abs(a-b) for x,y in zip(actual,ref) for a,b in zip(x.xywh,y.xywh))
    return geom,score

def key_bank(rows,w):
    hit={}
    for j,b in enumerate(rows):
        q=(b.category,b.confidence*w,*np.clip(b.xyxy,0.,1.))
        hit[q]=j if q not in hit else None
    return hit

def signature(arr,mapping,owner):
    ids=[]
    for r in arr:
        k=int(r[3])
        if k in mapping:
            fam=mapping[k]
            j=owner[fam].get((int(r[0]),r[1],*r[4:]))
            if j is None:return 'ambiguous_native_id',()
            ids.append((fam,j))
    return ('no_shadow_family',()) if not ids else ('eligible',tuple(sorted(ids)))

def replay(st,d,triples,ref,layout):
    pp,sh,shrows,raw,joins,reasons,rcs,drift={},{},[],{},{},{},{},np.zeros(2)
    native_maps=tuple({src:i for i,src in enumerate(x)} for x in ((0,1,2),layout))
    for s in d.stems:
        trio=[b[s] for b in triples]
        per=[a[s] for _,a,_ in st['streams']]+[st['candidates'][k][s] for k in ('R45Final','R45Best')]+[trio[0]]
        ww=[w for _,_,w in st['streams']]+[4.,4.,2.]
        # E0's native banks apply NMS70 before WBF's strict reject s < .001.
        # Validate the usable candidate IDs; keep the actual historical inputs unchanged.
        assert per[layout[0]] is trio[0]
        assert all([b for b in per[o] if b.confidence>=.001]==trio[i] for i,o in enumerate(layout[1:],1)),s
        native=[key_bank(x,w) for x,w in zip(trio,W3)]
        small,sm,_=T.trace(trio,W3,False)
        sh[s]=small[:100]
        offs=len(shrows)
        shrows.extend(T.Cluster(s,i,r,False,m) for i,(r,m) in enumerate(zip(sh[s],sm)))
        match= {}
        for i,m in enumerate(sm[:100]):
            tag,sig=signature(m,native_maps[0],native)
            if tag=='eligible':
                k=(sh[s][i].category,sig)
                match[k]=i if k not in match else None
        fused,fm,_=T.trace(per,ww,False)
        m_by_id={id(b):m for b,m in zip(fused,fm)}
        pool,kinds=F.make_pool(fused,st['c4'][s],st['best'][s],sum(ww),st['best_weight'])
        u=np.clip(st['heads'][st['fold'][s]].predict(F.pool_features(pool,per[st['r6']],per[st['r7']],kinds,st['method'])),.001,1.)
        scored=[replace(b,confidence=float(np.sqrt(b.confidence*t))) for b,t in zip(pool,u)]
        by_id={id(b):i for i,b in enumerate(scored)}
        survivors=submit(nms(scored,.9),0)
        drift=np.maximum(drift,bounds(survivors,ref[s]))
        assert drift.max()<1e-9,(s,drift)
        idx=[by_id[id(b)] for b in survivors]
        raw[s]=np.asarray([pool[i].confidence for i in idx])
        rcs[s]=u[idx]
        pp[s]=survivors
        joins[s]=[]
        reasons[s]=[]
        for i in idx:
            j=-1
            if kinds[i]!=0:
                tag='native_supplement'
            else:
                r=pool[i]
                tag,sig=signature(m_by_id[id(r)],native_maps[1],native)
                if tag=='eligible':
                    k=(r.category,sig)
                    if k not in match:tag='no_exact_shadow_signature'
                    elif match[k] is None:tag='ambiguous_shadow_signature'
                    elif iou(r.xyxy,sh[s][match[k]].xyxy)<.90:tag='low_shadow_iou'
                    else:j=offs+match[k]
            joins[s].append(j)
            reasons[s].append(tag)
    D=H1.setup(SimpleNamespace(ref=sh,rows=shrows,stems=d.stems))
    # Reuse a score-independent, already finished forward of the identical H1 head.
    # Exact per-row equality binds the entire H2 shadow output, including native witness order.
    rec=read(H2DIR/'result.json')
    bank=H2DIR/'scores.npz'
    assert rec['phase']=='H2 only' and rec['model_sha']==PIN['H1']
    assert rec['H']['paths']=={str(p):h for p,h in zip((T.EH,RF,XH),
             (E0.manifest['ecdet_raw_sha'],PIN['R'],PIN['D']))}
    edge=rec['edge']
    assert edge['raw_sha']==PIN['X-edge']
    assert edge['joined']==sum((rr.a[:,3]==2).any() for rr in D.rows)
    assert sha(bank)==rec['scores_sha']=='67fed542aa220ef7ee0524a3f39e70f55be4268a9b07d408d1eadd1efa906bd2'
    with np.load(bank,allow_pickle=False) as fixed:
        assert np.array_equal(fixed['image'],np.asarray([rr.stem for rr in D.rows]))
        assert np.array_equal(fixed['box'],np.asarray([rr.ref.xywh for rr in D.rows]))
        assert np.array_equal(fixed['category'],D.cls) and np.array_equal(fixed['W0'],D.s)
        assert np.all(D.s>0)
        u=np.clip(np.square(fixed['R22-R'])/D.s,.001,1.)
        assert np.max(abs(np.sqrt(D.s*u)-fixed['R22-R']))<=2*np.finfo(float).eps
    return D,u,pp,raw,rcs,joins,reasons,edge,drift

def prepare(st,d,tr,ref,layout,rank_max):
    D,u,base,raw,rc,join,why,edge,drift=replay(st,d,tr,ref,layout)
    assert np.isfinite(u).all()
    score={}
    count=Counter(); classes={n:Counter() for n in H1.CLASSES}
    for s in d.stems:
        scores=[np.asarray([b.confidence for b in ref[s]]).copy() for _ in ARMS]
        for i,j in enumerate(join[s]):
            tag=why[s][i]
            if j>=0 and D.rank[j]>rank_max[str(D.cls[j])]:
                tag='outside_B_abs_rank';j=-1
            why[s][i]=tag
            count[tag]+=1; classes[H1.CLASSES[ref[s][i].category]][tag]+=1
            if j>=0:
                scores[1][i]=np.sqrt(raw[s][i]*(rc[s][i]+u[j])*.5)
                scores[2][i]=np.sqrt(raw[s][i]*u[j])
        score[s]=scores
    return score,why,dict(reasons=count,by_class=classes,parity_max=drift,edge=edge,shadow_rows=len(u))

def fixed_seats(G,prim,ev,size):
    alt=HG1.sam_alt(ev)
    # Reuse HG1 hypothesis builder; reproduce its vector validity mask solely to retain parent ordinals.
    w,h=size
    a=np.array(alt,float)
    a=np.stack([np.clip(a[:,0],0,w),np.clip(a[:,1],0,h),np.clip(a[:,2],0,w),np.clip(a[:,3],0,h)],1)
    ok=np.isfinite(a).all(1)&np.asarray([G.valid_box(b) for b in prim])
    ok&=(a[:,2]>a[:,0])&(a[:,3]>a[:,1])
    overlap=np.zeros(len(prim)); pixels=G.to_pixel(prim,size)
    if ok.any():overlap[ok]=HG1.pairwise_iou(pixels[ok],a[ok]).diagonal()
    idx=np.flatnonzero(ok&(overlap>=.5)&(overlap<.995))
    extra=HG1.hedges(prim,alt,size,.03,.5,.995)
    assert len(idx)==len(extra)
    parent={id(b):i for i,b in enumerate(prim)}
    for j,b in zip(idx,extra):
        assert b.category==prim[j].category and b.confidence==prim[j].confidence*.03
        assert b.xywh==G.to_box(a[j],size,prim[j]).xywh
        parent[id(b)]=int(j)
    seats,flags=HG1.assemble(prim,extra)
    return seats,flags,[parent[id(b)] for b in seats],len(extra)

def make_hs(G,L,B,d,dims,before,score,why):
    ev={s:G.read_evidence(G1/'evidence',s,{NAME:before},dims[s])[NAME] for s in d.stems}
    geometry={s:L.apply_rows(before[s],ev[s],dims[s],{'intensity':.33,'groups':'global'})[0] for s in d.stems}
    maps,basis=B.score_maps(geometry,before,T.E.unpack(P.read(SCORE)),d.stems)
    assert basis=='REF'
    prim=B.rescore(geometry,maps)
    arms={k:{} for k in ARMS}; counts=Counter(); affected=Counter(); classes={k:Counter() for k in H1.CLASSES}; changes=Counter(); drift=0.
    for s in d.stems:
        evidence=ev[s]
        q=G.iou_pairs(evidence['prompt'],evidence['sam'])
        q[evidence['area']==0]=1.
        q=np.clip(q,0.,1.)
        def agree(z):return z-.20*np.maximum(z-.001,0.)*(1-q)
        drift=max(drift,float(abs(agree(score[s][0])-maps[s]).max()))
        assert drift<1e-9,(s,drift)
        base,flag,idx,n=fixed_seats(G,prim[s],evidence,dims[s])
        counts.update(hedges_built=n,hedges_in_top100=sum(flag),primaries_displaced=len(prim[s])-len(base)+sum(flag),
                      primaries=len(prim[s]),rows_post_cap=len(base))
        arms['REF'][s]=base
        for j,b,f in zip(idx,base,flag):
            label=('HS:' if f else 'primary:')+why[s][j]
            affected[label]+=1;classes[H1.CLASSES[b.category]][label]+=1
        for k,z in zip(ARMS[1:],score[s][1:]):
            a=agree(z)
            out=[replace(b,confidence=float(a[j]*(.03 if f else 1.))) if why[s][j]=='eligible' else b for b,f,j in zip(base,flag,idx)]
            arms[k][s]=out
            changes[k]+=sum(old.confidence!=new.confidence for old,new in zip(base,out))
    return arms,dict(counts=counts,final_seat_reasons=affected,seat_class_reasons=classes,
                     changed_scores=changes,agree_max_drift=drift)

def summarize(d,arms,expected):
    W,ix,m,scenes=H1.weights(d)
    res={}
    for k,p in arms.items():
        for s in d.stems:
            assert len(p[s])==len(arms['REF'][s])
            assert all((a.category,a.xywh)==(b.category,b.xywh) for a,b in zip(p[s],arms['REF'][s]))
        res[k]=H1.assess(d,p,W,ix)
        log('AP',k,res[k][0][0].tolist())
        if k=='REF':
            assert abs(res[k][0][0,0]-expected)<1e-7,(expected,res[k][0][0,0])
    out={k:H1.compare(v,res['REF'],ix,scenes) for k,v in res.items()}
    for v in out.values():
        for k,b in m.items():v[k].update(images=int(b.sum()),scenes=len(set(scenes[b])))
    return out

def run():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    src=os.environ['H3_SOURCE']
    for tag,p in [('H1',H1DIR/'heads.joblib'),('D',XH),('R',RF),('X-edge',EDGE),('Agree20',SCORE)]:
        assert sha(p)==PIN[tag],tag
    G,V,L,B=HG1.setup(str(G1/'src/research/sam_geometry_20261212'))
    conf=G.load_protocol()
    spec,stems,_,dims,groups,fold=G.h600(ROOT,conf)
    assert len(stems)==600
    hg=read(HG/'hg1-h600/report.json')
    assert sha(Path(HG1.__file__))==hg['identity']['hedge_sha256']
    # Only context loading from E0, not any E0 oracle replay.
    E0.out=OUT
    assert sha(Path(E0.__file__))=='ed250d31566f987b7547abc25341c4004bf129c453a1a9ed5a53ae2cfa37f5ae'
    E0.setup()
    assert E0.stems==stems and set(E0.gt)==set(stems)
    _,scenes,draws,masks=T.partition(stems,E0.gt,'H')
    assert scenes==groups and fold==E0.C.STATE['fold']
    d=SimpleNamespace(stems=stems,gt=E0.gt,groups=scenes,draws=draws,masks=masks)
    st=E0.C.STATE
    names=[n for n,_,_ in st['streams']]
    layout=(len(names)+2,names.index(HOM[0]),names.index(HOM[1]))
    assert tuple(st['streams'][j][2] for j in layout[1:])==W3[1:]
    assert st['method']=='TransferExpanded' and all(q.n_features_in_==32 for q in st['heads'])
    r=T.candidates(RF,stems)
    x=T.candidates(XH,stems)
    f=E0.ec
    ref=G.load_source(ROOT,conf['sources'][NAME],stems)
    rank_max=read(H1DIR/'heads.json')['rank_max']
    heads=joblib.load(H1DIR/'heads.joblib')
    head=heads['R22-R'];assert head.n_features_in_==49
    expected_block=hg['sources'][NAME]['arms']['HS']
    expected=100*expected_block['metrics']['mAP50-95']
    compact(OUT/'admission.json',dict(source=src,pins=PIN,layout=layout,source_names=names,
           mature_scores_expected=expected,s0_bank=conf['sources'][NAME]['sha256'],
           historical_seat_receipt=expected_block['counts'],images=len(stems),gpu=0))
    log('signed sources ready',layout)
    s,w,audit=prepare(st,d,(f,r,x),ref,layout,rank_max)
    a,hs=make_hs(G,L,B,d,dims,ref,s,w)
    for k,v in hs['counts'].items():assert v==expected_block['counts'][k],(k,v,expected_block['counts'])
    log('primary seat provenance exact',audit,hs['changed_scores'])
    res=summarize(d,a,expected)
    q=res['parallel']['overall']['delta_pp']
    gate=dict(delta=bool(q[0]>=.10),AP50=bool(q[1]>=-.10))
    result=dict(source=src,metrics=H1.NAMES,classes=list(H1.CLASSES),primary=res,
                primary_audit={**audit,**hs},gate=gate,eligible_for_production_review=all(gate.values()),
                no_H600_selection=True)
    compact(OUT/'primary.json',result)
    del a,ref,s,w,res
    gc.collect()
    result['pressure']=dict(status='not_executed_budget',assets_ready=all(p.is_file() for p in (IRX,IRX_REF)),
                            reason='After the charged pre-effects attempts only the single H600 primary pass can fit; the IRX shadow has no fixed-score reuse.')
    compact(OUT/'result.json',result)
    log('H3-1 verdict',gate)

if __name__=='__main__':run()
