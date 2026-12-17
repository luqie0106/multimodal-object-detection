"""Owner-approved H600 A700 native-non-NMS replay; one native result for both mature pools."""
from __future__ import annotations
import importlib.util
from types import SimpleNamespace
from collections import defaultdict
import json, math, re, sys, time, gzip, pickle, os
from pathlib import Path
import numpy as np
import core as O
from dataclasses import replace
from e05_competition_eval import valid_box, top_predictions
from research.r45 import evaluate as Ev
from r9_cpu.d2_rt_duplicates_lib import nms
from postproc_eval import fuse, submit
from research.r44_production.fusion import make_pool,pool_features

ROOT=O.ROOT; OUT=Path(__file__).resolve().parent; R=ROOT/'runs/research'; ST=O.stems
X=OUT/'exports'; RES=OUT/'results'; RES.mkdir(exist_ok=True)
P2='P2E2'; P13='P13E2'; clean='A700-trio'
BASE=dict(F_A='F_A',RF0='RF0',RF1='RF1',DENSE='DENSE')
COL=['category','cx','cy','w','h','score']
PAIRS=R/'rf2-a-to-f-20261216a/src/s_pair.py'
A=R/'c3r-20261214a/A.json'; H=ROOT/'runs/data/mmd-r11-coco/val.json'
GROUPS={
'primary':['F_A','DENSE','RF0','RF1'],
'dcr':['DCR-REAL-A','DCR-V'],
'cmga':['CMGA-I','CMGA-R','CMGA-C'],
'q':['Q','Q-minus'],
'g':['G','G-C'],
'dense':['F_A','DENSE'],
'rf':['RF0','RF1'],
'deim':['D_A'],
}
need=GROUPS[sys.argv[1]]
def sha(p):return O.C.sha(p)
def publish(p,d):
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(d,indent=2,allow_nan=False,default=lambda a:a.tolist())+'\n'); t.replace(p)
def read(p):return O.P.read(p)
def stems(p):return {Path(z['file_name']).stem for z in read(p)['images']}
assert sha(A)=='69f8802e854f4fb58b7cc062e6b04bbb57aa93d2f27dcb5d9896e55c9f661665'
assert sha(H)=='0c57974a0a4e56f102a8da8deffcb10e99875bccddc73449291139133ade304d'
assert sha(O.ROOT/'runs/val/mmd-r4a-scene-reviewed.json')=='2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2'
assert len(stems(A))==700 and len(stems(H))==600 and stems(H)==set(ST) and not stems(A)&set(ST)
scenes=read(O.ROOT/'runs/val/mmd-r4a-scene-reviewed.json')['scene_groups']
train_scenes={str(scenes[s]) for s in stems(A)}
fresh=np.array([int(str(scenes[s]) not in train_scenes) for s in ST])
assert (fresh.sum()>0)
stem_dig=__import__('hashlib').sha256(('\n'.join(ST)+'\n').encode()).hexdigest()
def ingress(name):
    p=X/name/'native.json.gz'; meta=read(p.with_name('native.meta.json'))
    assert meta.get('native_sha256',meta.get('raw_sha256',meta.get('sha256')))==sha(p),name
    meta_ck=meta['checkpoint_sha256']
    assert re.fullmatch('[0-9a-f]{64}',meta_ck),name
    h=meta.get('H600',{})
    assert meta.get('phase',h.get('split'))=='H600' and meta.get('train_image_overlap',h.get('training_stems_overlap'))==0 and meta['images']==600, (name,meta)
    raw=read(p); assert set(raw)==set(ST),name
    for s in ST:
        rows=raw[s]
        assert len(rows)<=300 and all(len(r)==6 and all(math.isfinite(v) for v in r) and r[0]==int(r[0]) and 0<=r[0]<12 and min(r[3:5])>0. and 0.<=r[5]<=1. for r in rows),(name,s)
    table=O.E.unpack({s:raw[s] for s in ST})
    # Native row ordinal is captured before score cutoff, NMS or rounding.
    out={}
    for s in ST:
        b=table[s]
        ids={id(v):i for i,v in enumerate(b)}
        out[s]=[(v,((name,ids[id(v)]),)) for v in nms([v for v in b if v.confidence>=.001],.70)]
    print('INGRESS',name,meta_ck,sum(map(len,raw.values())),flush=True)
    return out,meta

bank={}; meta={}
wanted=set(need)
for side in ('F_A','RF0','D_A'):
    if (X/side/'native.meta.json').is_file():wanted.add(side)
if sys.argv[1]=='primary':wanted.update(('RF1','DENSE'))
for k in sorted(wanted):
    bank[k],meta[k]=ingress(k)

group=sys.argv[1]
if 'RF0' in need and 'RF1' in need:
    import importlib.util as U
    spec=U.spec_from_file_location('frozen_s_pair',PAIRS)
    sp=U.module_from_spec(spec);spec.loader.exec_module(sp)
    # Reuse the same-source pair/merge implementation; interaction doesn't treat seeds as extra WBF votes.
    def box_at(old,b):
        x,y,u,v=map(float,b)
        z=replace(old,xywh=((x+u)/2,(y+v)/2,u-x,v-y))
        if not valid_box(z):
            eps=2*np.finfo(np.float32).eps
            assert all(0<=t<=1+eps for t in (x,y,u,v)) and max(u,v)>1
            u,v=min(1.,u),min(1.,v);z=replace(old,xywh=((x+u)/2,(y+v)/2,u-x,v-y))
            assert valid_box(z)
        return z
    bank['RF01']={}; pairs={}
    for s in ST:
        bank['RF01'][s],pairs[s]=sp.fused(SimpleNamespace(c=SimpleNamespace(box_at=box_at,nms=nms)),bank['RF0'][s],bank['RF1'][s])
    publish(RES/f'{group}-rf-merge.json',dict(source_sha256=sha(PAIRS),aggregate={k:sum(d[k] for d in pairs.values()) for k in pairs[ST[0]]}))
    need=need+['RF01']
def coords(name,s):return [b for b,_ in bank[name][s]]
def atomic_pickle(p,d):
    t=p.with_suffix('.tmp')
    with t.open('wb') as f:pickle.dump(d,f,5)
    t.replace(p)
def seal(name,tag,pred):
    path=RES/(group+'-'+name+'-'+tag+'.pkl')
    assert len(pred)==600 and all(len(b)<=100 and all(valid_box(v) for v in b) for b in pred.values()),(name,tag)
    atomic_pickle(path,pred)
    print('SEALED',group,name,tag,sha(path),flush=True)
    return (name,tag,path,sha(path))
def mature(name,subF,subR):
    O.switch(name);out={}
    for s in ST:
        per=[v[s] for _,v,_ in O.streams]
        if subF:per[O.ix['ECDet']]=coords(subF,s)
        if subR:per[O.ix['RF']]=coords(subR,s)
        b=fuse(per,.75,O.ww)
        pool,kinds=make_pool(b,O.c4[s],O.best[s],float(O.ww.sum()),O.cfg['best_weight'])
        q=np.clip(O.heads[O.fold[s]].predict(pool_features(pool,per[O.ix['R6']],per[O.ix['R7']],kinds,'TransferExpanded')),.001,1.)
        out[s]=submit(nms([replace(x,confidence=float(np.sqrt(x.confidence*v))) for x,v in zip(pool,q)],.90),0)
    return out

arms=[]
for k in need:
    arms.append(seal('single',k,{s:top_predictions(coords(k,s)) for s in ST}))
if group=='primary':
    mature_plan=[('F_A','F_A',None),('DENSE','DENSE',None),('RF0',None,'RF0'),('RF1',None,'RF1'),('RF01',None,'RF01'),('DENSE+RF01','DENSE','RF01')]
    clean_plan=[('F_A+RF0','F_A','RF0'),('DENSE+RF0','DENSE','RF0'),
                ('F_A+RF1','F_A','RF1'),('F_A+RF01','F_A','RF01'),('DENSE+RF01','DENSE','RF01')]
elif group=='dense':
    mature_plan=[('F_A','F_A',None),('DENSE','DENSE',None)];clean_plan=[]
elif group=='rf':
    mature_plan=[('RF0',None,'RF0'),('RF1',None,'RF1'),('RF01',None,'RF01')];clean_plan=[]
elif group=='deim':
    mature_plan=[];clean_plan=[]
else:
    mature_plan=[(k,k,None) for k in need]
    clean_plan=[(k,k,'RF0') for k in ['F_A']+need if k in bank]
    clean_plan=[(('F_A+RF0' if k=='F_A' else k),f,r) for k,f,r in clean_plan]
# Q/G/CMGA compare to identical B-lineage F_A cache; use exact prior mature receipt, no repeated replay.
for domain in (P2,P13):
    for tag,f,r in mature_plan:
        arms.append(seal(domain,tag,mature(domain,f,r)))
if clean_plan and 'RF0' in bank and 'D_A' in bank:
    for tag,f,r in clean_plan:
        if tag=='F_A+RF0' and (RES/'primary-A700-trio-F_A+RF0.npz').exists():continue
        arms.append(seal(clean,tag,{s:top_predictions(fuse([coords(f,s),coords(r,s),coords('D_A',s)],.75,[2.,4.,4.])) for s in ST}))

publish(RES/f'{group}-predictions.json',dict(scope='H600',trains='A700-only endpoint assets',stems_sha256=stem_dig,
    images=600, exact_train_overlap=0, A700_scene_groups_overlap_H600_images=int(600-fresh.sum()),
    split_file_sha256=sha(H),native_meta=meta,predictions={f'{dom}/{tag}':h for dom,tag,p,h in arms}))
# Labels only now, once all model selection and candidate generation are sealed for this group.
S,truth,ws,cnt,keys=O.evaluation()
ws=np.vstack((ws,fresh))
score={}
for dom,tag,p,h in arms:
    assert sha(p)==h
    with p.open('rb') as f:pred=pickle.load(f)
    a=S.assess_arm(pred,truth,ST,ws,cnt,keys,None,f'{dom}/{tag}')
    tagf=RES/(group+'-'+dom+'-'+tag+'.npz')
    np.savez_compressed(tagf,stems=ST,**{k:a[k] for k in ('ap','winners','per_class','lengths','tp','fp')})
    score[dom,tag]=a
def archived(name,dom,tag):
    z=RES/(name+'-'+dom+'-'+tag+'.npz')
    if not z.exists():return None
    with np.load(z,allow_pickle=False) as v:
        assert list(v['stems'])==ST,z
        return {k:v[k] for k in ('ap','winners','per_class','lengths')}
if group!='primary' and clean_plan:
    for dom,tag in [(P2,'F_A'),(P13,'F_A'),(clean,'F_A+RF0'),('single','F_A')]:
        for previous in ('primary','dense'):
            a=archived(previous,dom,tag)
            if a is not None:score[dom,tag]=a;break
def old(dom):
    if dom==P2:
        ledger=OUT.parent/'P2E2-REF.npz'
        hist=O.read(OUT.parent/'P2E2-REF.json')['arms']['REF']['ap'][0]
        with np.load(ledger,allow_pickle=False) as d:
            assert list(d['stems'])==ST and abs(d['ap'][0,0]-hist)<1e-9
            return {k:d[k] for k in ('ap','winners','per_class','lengths')}
    prior=O.R/'compression-20261217a/adaptation/p13'
    with np.load(prior/'ledger-ap.npz',allow_pickle=False) as d:
        assert list(d['stems'])==ST
        assert abs(d['ref_ap'][0,0]-60.46407914)<1e-7
        return dict(ap=d['ref_ap'],winners=d['ref'],per_class=np.asarray(read(prior/'result-ap.json')['ref_class']))
for dom in (P2,P13):
    score[dom,'REF']=old(dom)
    # Recompute only direct winning metrics for the optional A-scene-disjoint reference slice.
    # Primary whole/fold/CI and GT identity use the already exact sealed Stage1 S0 baseline.
    slice_key=RES/(dom+'-ref-scene-holdout.json')
    if slice_key.exists():val=read(slice_key)['ap']
    else:
        z=S.assess_arm(O.refs[dom],truth,ST,ws[-1:],cnt,keys,None,'slice '+dom)
        val=z['ap'][0];publish(slice_key,dict(ap=val,images=int(fresh.sum())))
    score[dom,'REF']['fresh_ap']=np.asarray(val)
def snap(a):
    return dict(AP=a['ap'][0],classes=np.asarray(a['per_class']).mean(1),
                fresh_AP=a.get('fresh_ap',(a['ap'][-1] if len(a['ap'])==607 else None)),
                rows=int(a['lengths'].sum()) if 'lengths'in a else 59969)
def contrast(new,ref):
    a,b=score[new],score[ref]; aa=a['ap'][:606,:11]; bb=b['ap'][:606,:11]
    d=aa-bb;u=a['winners']>=0;v=b['winners']>=0
    sa=snap(a)['fresh_AP'];sb=snap(b)['fresh_AP']
    return dict(delta=d[0],ci95=np.quantile(d[1:601],[.025,.975],axis=0),
                folds=d[601:606],class_delta=(a['per_class']-b['per_class']).mean(1),
                new=(u&~v).sum(0),loss=(v&~u).sum(0),old=v.sum(0),
                fresh_delta=None if sa is None or sb is None else (sa[:11]-sb[:11]))
D={}
for dom,k in score:
    if dom in (P2,P13) and k!='REF':
        b='REF'
    elif dom==clean and k!='F_A+RF0' and (dom,'F_A+RF0') in score:
        b='F_A+RF0'
    else:continue
    D[f'{dom}/{k} vs {b}']=contrast((dom,k),(dom,b))
for dom in ('single',clean,P2,P13):
    for k,b in [('DENSE','F_A'),('DCR-V','DCR-REAL-A'),('CMGA-I','CMGA-R'),('CMGA-I','CMGA-C'),('CMGA-I','F_A'),
                ('G','G-C'),('G','F_A'),('Q','Q-minus'),('Q','F_A'),('RF01','RF0'),('RF01','RF1'),
                ('RF1','RF0'),('DENSE+RF0','F_A+RF0'),('F_A+RF01','F_A+RF1'),
                ('DENSE+RF01','DENSE+RF0'),('DENSE+RF01','F_A+RF01'),('DENSE+RF01','DENSE'),('DENSE+RF01','RF01')]:
        if (dom,k) in score and (dom,b) in score:
            D[f'{dom}/{k} vs {b}']=contrast((dom,k),(dom,b))
J={}
if group=='primary':
    for dom, tags in [*( (p,['REF','DENSE','RF01','DENSE+RF01']) for p in (P2,P13)),
                       (clean,['F_A+RF0','DENSE+RF0','F_A+RF01','DENSE+RF01'])]:
        if any((dom,t) not in score for t in tags):continue
        i,j,k,l=(score[dom,t]['ap'][:606,:11] for t in tags)
        a=l-j-k+i;J[dom]=dict(point=a[0],CI=np.quantile(a[1:601],[.025,.975],axis=0),folds=a[601:606],cells=tags)
report=dict(assets=sha(RES/f'{group}-predictions.json'),scoring={'score_tool':sha(Path(S.__file__)),'real_credit_base':'R31 5fold 32 features TransferExpanded',
    'shape':'12-class mAP50–95 and ten standard AP points; no SAM/Agree/HS','bootstrap':'paired 600 scene resamples fixed 20261207','A700_scene_disjoint_images':int(fresh.sum()),'H600_total_images':600},
    groups={f'{dom}/{tag}':snap(v) for (dom,tag),v in score.items()},contrasts=D,interaction=J)
publish(RES/f'{group}-metrics.json',report)
print('FORMAL_COMPLETE',group,sha(RES/f'{group}-metrics.json'),flush=True)
