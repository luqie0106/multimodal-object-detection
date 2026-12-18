"""One frozen B700 scene-OOF trial; REF plus equal-dose GEO/REAL/PERM."""
import collections
import gzip
import hashlib
import itertools
import json
import math
import os
import resource
from pathlib import Path
import sys
import time
import types

import numpy as np
import torch

ROOT=Path.cwd().resolve()
RR=ROOT/'runs/research'
SRC=RR/'hybrid-qf-a-20261218a/src'
sys.path[:0]=[str(SRC),str(RR/'astra-dense1400-20261217a')]
sys.path.append(str(ROOT/'runs/ops/r45-production-20261207/prodenv/lib/python3.10/site-packages'))
from stage_a import asrows,fromrow,nms,fuse,valid_box,clipped,join_trace,score_competition
from action_repair import candidates,emit
from ecdet_adapter import nms_top100
from e05_competition_eval import iou

PINS={
 'runs/research/c3r-20261214a/B.json':'3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a',
 'runs/research/c3r-20261214a/quality/B.npz':'eecc91548bf5789215521b4c3ba2c89df5eb9fd71777c62fe58d36bab3bfc7d3',
 'runs/research/r19-lf-e0-20261215a/inputs/B.json':'75abddeb667e48ec0f2065b59aae091b17f530c2e5cbe535092d7d3c433f0ddc',
 'runs/research/r20-lgf-20261215a/D/B.json.gz':'51e15e9dd2259de5e5b1b3ad8bacc86d9e7fd43e44a0dd38436a89a252db9cb0',
 'runs/research/r20-lgf-20261215a/R/B.json.gz':'a302bed6aabf1ddbc8f37e049430acd7bcfe398435ab6129f07fc2177f4c84c7',
 'runs/val/mmd-r4a-scene-reviewed.json':'2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2',
}
MAX_E=12
MAX_ALTS=4
SEED='HybridQA-B700-OOF-v1:'
POW='Sentinel_459226940ed48191a419e23910fc9ba1'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def read(p):
    p=Path(p)
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt') as f:return json.load(f)


def json_scalar(value):
    if isinstance(value,np.generic):return value.item()
    raise TypeError(f'Non-serializable result: {type(value).__name__}')


def save(p,obj):
    tmp=p.with_suffix('.part')
    with tmp.open('x') as f:json.dump(obj,f,indent=2,allow_nan=False,default=json_scalar);f.write('\n')
    tmp.rename(p)


def data():
    for path,h in PINS.items():
        if sha(path)!=h:raise ValueError('sealed input changed: '+path)
    cs=read('runs/research/c3r-20261214a/B.json')
    im={x['id']:x for x in cs['images']}
    meta={Path(x['file_name']).stem:x for x in im.values()}
    gt={k:[] for k in meta}
    for x in cs['annotations']:
        f=im[x['image_id']];X,Y,W,H=x['bbox']
        gt[Path(f['file_name']).stem].append(fromrow([x['category_id'],(X+W/2)/f['width'],(Y+H/2)/f['height'],
                                                      W/f['width'],H/f['height'],1.]))
    names=('D','E','R')
    entries=list(PINS)
    banks={n:read(entries[j]) for j,n in [(3,'D'),(2,'E'),(4,'R')]}
    banks['E']=banks['E']['rows']
    if len(meta)!=700 or any(x.keys()!=meta.keys() for x in banks.values()):
        raise ValueError('incomplete three-source B700 input')
    groups=read(entries[-1])['scene_groups']
    if len({groups[k] for k in meta})!=290:raise ValueError('scene identities changed')
    with np.load(entries[1],allow_pickle=False) as f:
        S=f['S'];V=f['V']
    if S.shape!=(70000,25) or V.shape!=(70000,256):raise ValueError('E native cache shape')
    return names,banks,meta,gt,groups,S,V


def permute(rows, vectors):
    bands=collections.defaultdict(list)
    out=vectors.copy(); moved=0
    for j,r in enumerate(rows):
        bands[int(r[0]),int(np.searchsorted((.05,.20,.50),r[5],side='right'))].append(j)
    for ids in bands.values():
        if len(ids)>1:
            # Fixed within one image and class/score band, never between scenes or folds.
            out[ids]=vectors[np.roll(ids,1)];moved+=len(ids)
    return out,moved


def trace_base(raw):
    geometry=[[fromrow(r) for r in z] for z in raw]
    banks=[nms(bank,.70) for bank in geometry]
    # Exact fixed REF inherited from Stage A, on the actual B700 candidate banks.
    ref=sorted((b for b in nms(fuse(banks,.75,[1,1,1]),.70)
                if b.confidence>=.001 and valid_box(b)),key=lambda b:-b.confidence)[:100]
    lookup=[]
    for s,(bank,allbox) in enumerate(zip(banks,geometry)):
        indices={id(x):j for j,x in enumerate(allbox)}
        lm={}
        for b in bank:
            key=(b.category,tuple(clipped(b)),b.confidence)
            if key in lm:raise ValueError('ambiguous stock WBF member')
            lm[key]=(s,indices[id(b)])
        lookup.append(lm)
    traced=join_trace(banks,lookup)
    witness=[traced[(b.category,b.xywh)] for b in ref]
    return asrows(ref),witness


def boxkey(r):
    return tuple(r[:5])


def setup_image(raw,img,S,V,projection):
    # Same pinned Torch NMS producer & order verified by the audit; no approximate joins.
    e=raw[1]; rows=nms_top100([r for r in e if r[5]>=.001],torch)
    a=np.asarray(rows)
    summary=np.column_stack((np.eye(12)[a[:,0].astype(int)],np.log(a[:,3:5]*[img['width'],img['height']]),
                             np.full(len(a),img['width']),a[:,5])).astype('f')
    if len(rows)!=100 or not np.array_equal(S[:,:16],summary) or len(np.unique(summary,axis=0))!=100:
        raise ValueError('E fingerprint disjoint/identity check failed')
    base,trace=trace_base(raw)
    base_set=collections.Counter(map(boxkey,base))
    n=len(base)
    eids={id(r):i for i,r in enumerate(e)}
    positions={eids[id(x)]:j for j,x in enumerate(rows)}
    real=V/np.maximum(np.linalg.norm(V,axis=1,keepdims=True),1e-8)
    shuffled,moved=permute(rows,real)
    able=[j for j,r in enumerate(rows) if valid_box(fromrow(r)) and boxkey(r) not in base_set][:MAX_E]
    f=types.SimpleNamespace(rows=base+[rows[j] for j in able],anchor=n)
    neutral=emit(f,[])
    if neutral!=base:raise ValueError('stock gate-off baseline drift')
    acts=candidates(f)[n:]
    blocks={}
    for pair in itertools.combinations(acts,2):
        if set(pair[0][1])&set(pair[1][1]):continue
        out=emit(f,pair)
        delta=collections.Counter(map(boxkey,out))
        adds=delta-base_set; lost=base_set-delta
        if sum(adds.values())!=2 or not all(adds[boxkey(f.rows[i])]>0 for i,_ in pair):continue
        signature=(tuple(sorted(int(f.rows[i][0]) for i,_ in pair)),
                   tuple(sorted(len(j) for _,j in pair)),2,sum(lost.values()))
        packet=(pair,out,signature)
        blocks.setdefault(signature,[]).append(packet)
    group=next((p[:MAX_ALTS] for p in blocks.values() if len(p)>1),[])
    neutral_rows=[fromrow(x) for x in neutral]
    if not group:return neutral_rows,[],moved,len(able)
    def unit(x):
        return x/max(np.linalg.norm(x),1e-8)
    def embed(test,j):
        eix=[positions[i] for src,i in trace[j] if src==1 and i in positions]
        return unit(np.mean(test[eix],axis=0)) if eix else None
    def features(pair,out,sig):
        ii=[i for i,_ in pair];drops=[j for _,ds in pair for j in ds]
        e_indices=[able[i-n] for i in ii]
        boxes=[f.rows[i] for i in ii]
        aa=np.array(boxes)
        nms_row=np.array([f.rows[j] for j in drops])
        competing=[(i,j) for i,ds in pair for j in ds]
        e_mask=[bool([k for s,k in trace[j] if s==1 and k in positions]) for j in drops]
        g=np.r_[aa[:,5].min(),aa[:,5].max(),(aa[:,3]*aa[:,4]).mean(),
                iou(fromrow(boxes[0]).xyxy,fromrow(boxes[1]).xyxy),len(drops),sig[-1],
                np.mean(nms_row[:,5]) if len(drops) else 0.,len(out),sum(e_mask),
                sum(len(trace[j]) for j in drops),
                np.bincount(aa[:,0].astype(int),minlength=12)]
        def visual(v):
            own=v[e_indices].mean(0)
            bd=[embed(v,j) for j in drops]
            bd=[x for x in bd if x is not None]
            other=np.mean(bd,axis=0) if bd else np.zeros(256)
            sims=[]
            for i,j in competing:
                b=embed(v,j)
                if b is not None:sims.append(float(v[able[i-n]]@b))
            return np.r_[g,(own-other)@projection,
                         np.mean(sims) if sims else 0.,np.min(sims) if sims else 0.,
                         np.max(sims) if sims else 0.,float(v[e_indices[0]]@v[e_indices[1]])]
        return g,visual(real),visual(shuffled)
    result=[]
    for pair,out,sig in group:
        result.append((features(pair,out,sig),[fromrow(x) for x in out],sig))
    if len({r[2] for r in result})!=1:raise ValueError('not equal-dose per-image alternatives')
    return neutral_rows,result,moved,len(able)


def folds(groups):
    ordered=sorted(groups,key=lambda g:hashlib.sha256((SEED+g).encode()).digest())
    sizes=[0]*5; of={}
    for g in ordered:
        i=min(range(5),key=lambda j:(sizes[j],j))
        of[g]=i;sizes[i]+=len(groups[g])
    return of,sizes


def fit(x,y):
    u=np.mean(x,axis=0);s=np.maximum(np.std(x,axis=0),1e-7)
    x=(x-u)/s;m=np.mean(y)
    z=np.linalg.solve(x.T@x+16*np.eye(x.shape[1]),x.T@(y-m))
    return u,s,z,m


def main(out):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU only')
    resource.setrlimit(resource.RLIMIT_CPU,(477,479))
    t=time.monotonic();cpu=time.process_time()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    names,raw,meta,gt,scene,S,V=data()
    projection=np.random.default_rng(20261218).normal(size=(256,9))/16
    refs={};choices={};blocks=collections.defaultdict(list)
    nper=eligible=0
    for k,n in enumerate(raw['E']):
        b,v,m,e=setup_image([raw[x][n] for x in names],meta[n],S[k*100:(k+1)*100],V[k*100:(k+1)*100],projection)
        refs[n]=b;choices[n]=v;blocks[scene[n]].append(n)
        nper+=m;eligible+=e
        if (k+1)%100==0: print('image prep', k+1, time.process_time()-cpu,flush=True)
    del raw,S,V
    ff,tot=folds(blocks)
    bank=[];y=[];me=[[],[],[]];dose={}
    for g,ids in sorted(blocks.items()):
        maxarms=max(len(choices[s]) for s in ids)
        if not maxarms:continue
        truth={s:gt[s] for s in ids}
        ref={s:refs[s] for s in ids}
        val=score_competition(truth,ref)['mAP50-95']
        sigs=[]
        for j in range(maxarms):
            valid=[s for s in ids if choices[s]]
            basket={s:choices[s][j%len(choices[s])] for s in valid}
            preds={s:basket[s][1] if s in basket else refs[s] for s in ids}
            for i in range(3):
                me[i].append(np.mean([x[0][i] for x in basket.values()],axis=0))
            d=tuple(sum(item[2][-k] for item in basket.values()) for k in (2,1))
            sigs.append(d)
            bank.append((g,preds));y.append(100*(score_competition(truth,preds)['mAP50-95']-val))
        if len(set(sigs))!=1:raise ValueError('scene alternatives changed actual edit dose')
        dose[g]=sigs[0]
    if len(dose)<20 or any(sum(ff[g]==i for g in dose)<2 for i in range(5)):
        raise ValueError('too few jointly supported scenes for frozen equal-dose test')
    y=np.asarray(y)
    pred={a:refs.copy() for a in ('GEO','E_REAL','E_PERM')}
    bc={a:{} for a in pred}
    for arm,x0 in zip(pred,me):
        x=np.array(x0)
        for i in range(5):
            fitmask=np.array([ff[s]!=i for s,_ in bank])
            if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('nonfinite OOF fit data')
            m,b,w,z=fit(x[fitmask],y[fitmask])
            indexes=np.where(~fitmask)[0]
            val=(x[indexes]-m)/b@w+z
            picked={}
            for ix,score in zip(indexes,val):
                g,_=bank[ix]
                if g not in picked or score>picked[g][0]:picked[g]=score,ix
            for g,(_,ii) in picked.items():
                if g in bc[arm]:raise ValueError('duplicate scene scoring')
                pred[arm].update(bank[ii][1]);bc[arm][g]=ii
    for arm,sel in bc.items():
        if sel.keys()!=dose.keys() or pred[arm].keys()!=refs.keys():
            raise ValueError('not all exact OOF outputs')
    res={'REF':100*score_competition(gt,refs)['mAP50-95']}
    res.update({a:100*score_competition(gt,v)['mAP50-95'] for a,v in pred.items()})
    obj=dict(scope='B700 official development only, scene-OOF, single E true visual source',
        images=len(refs),scenes=len(blocks),fold_images=tot,ref_exact_all_images=True,
        eligible_images=sum(bool(c) for c in choices.values()),eligible_scenes=len(dose),
        candidates_visual_scope=eligible,permuted_e_rows=nper,
        equal_dose={'new_rows_each_arm':sum(d[0] for d in dose.values()),
                    'removed_rows_each_arm':sum(d[1] for d in dose.values())},
        alternatives=len(bank),fit_labels={'positive':int((y>1e-9).sum()),'negative':int((y< -1e-9).sum())},
        different_scene_choices={a:sum(bc['E_REAL'][s]!=bc[a][s] for s in dose) for a in ('GEO','E_PERM')},
        mAP50_95_pct=res,delta_pp={'GEO_minus_REF':res['GEO']-res['REF'],'E_REAL_minus_REF':res['E_REAL']-res['REF'],
                   'E_PERM_minus_REF':res['E_PERM']-res['REF'],'E_REAL_minus_GEO':res['E_REAL']-res['GEO'],
                   'E_REAL_minus_E_PERM':res['E_REAL']-res['E_PERM']},
        seconds=dict(cpu=time.process_time()-cpu,wall=time.monotonic()-t))
    save(out,obj)
    print(out.read_text(),end='',flush=True)


if __name__=='__main__':main(Path(sys.argv[1]))

