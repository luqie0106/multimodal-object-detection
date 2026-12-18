"""Single DEV-B split; target is exact full-scene emitted-set AP (no action labels)."""
import hashlib, json, os, time
from collections import Counter, defaultdict
import numpy as np
import torch
from stage_a import ROOT, build, b_truth, cached, tobox, score_competition
from action_repair import emit, candidates
from residual import overlaps
from scipy.linalg import solve

SC=ROOT/'runs/val/mmd-r4a-scene-reviewed.json'
PIN='2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2'
NAMES=('base','D','E','R','DER')  # not searched or used to select threshold
MAX_EDITS=8

def inputs(f):
    # Alternate legal detection sets are fixed before examining labels.
    # A native candidate may replace several conflicting anchors or add an object; a joint
    # packet is passed through the shared emitter, so interactions affect the training target.
    o=candidates(f)[f.anchor:]
    group=[]
    for s in range(3):
        group.append(sorted([x for x in o if f.lineage[x[0]][0][0]==s and f.rows[x[0]][5]>=.001],
            key=lambda a:(-f.rows[a[0]][5],a[0]))[:MAX_EDITS])
    union=[a for i in range(MAX_EDITS) for gs in group for a in gs[i:i+1]]
    return [[],*group,union]

def describe(f,acts,y,pj):
    a=np.asarray(f.rows,dtype=np.float64)
    n=f.anchor
    sa={(r[0],*r[1:5]) for r in f.rows[:n]}
    sy={(r[0],*r[1:5]) for r in y}
    nadd=len(sy-sa);nlost=len(sa-sy)
    idx=[i for i,_ in acts]
    drop=sorted({k for _,d in acts for k in d})
    if not idx:
        return np.zeros(18),np.zeros(43)
    x=a[idx]
    raw=overlaps(torch.tensor(x[:,1:5]),torch.tensor(x[:,1:5])).numpy()
    iu=np.triu_indices(len(idx),1)
    sim=raw[iu];same=(x[:,0,None]==x[None,:,0])[iu]
    c=Counter(f.lineage[i][0][0] for i in idx)
    flags=np.array([len(k) for _,k in acts])
    # Common structural features do not contain logits, learned visual features, or class semantics.
    # Identical legal output bank and selection rule are used in each comparator.
    geo=np.array([len(idx),len(drop),nadd,nlost,float(x[:,5].mean()),float(x[:,5].max()),
        float(x[:,3:5].prod(1).mean()),float(np.sum(flags==0)),float(np.sum(flags>1)),
        *(float(c[s]) for s in range(3)),float((same&(sim>.50)).sum()),
        float((same&(sim>.70)).sum()),float(sim.mean()) if len(sim) else 0.,
        float(np.mean(a[drop,5])) if drop else 0.,len(y), float(np.mean([r[5] for r in y])) if y else 0.])
    v=[]
    for s in range(3):
        m=f.present[:,s].numpy()
        fk=f.feat[:,s].float().numpy()
        def unit(j):
            z=fk[j];return z/max(1e-8,np.linalg.norm(z))
        si=[i for i in idx if m[i]];ds=[i for i in drop if m[i]]
        own=np.stack([unit(j) for j in si]).mean(0) if si else np.zeros(256)
        source=np.stack([unit(j) for j in ds]).mean(0) if ds else np.zeros(256)
        v.extend(((own-source)@pj[s]).tolist())
        cs=[unit(i)@unit(j) for i,group in acts if m[i] for j in group if m[j]]
        v.extend([float(np.mean(cs)) if cs else 0.,float(np.min(cs)) if cs else 0.,float(max(cs)) if cs else 0.])
    # Verify relation of visually competing same-class native proposals across sources:
    # their features are never compared across incompatible model coordinates.
    for s in range(3):
        local=[i for i in idx if f.present[i,s]]
        v.append(float(f.logits[local,s].float().amax(1).mean()) if local else 0.)
    v.extend([float(f.present[idx].sum()),float(f.present[drop].sum()),float(nadd),float(nlost)])
    assert len(geo)==18 and len(v)==43
    return geo,np.asarray(v)

def fit(features,dev,truth,draw,alt):
    x=[];y=[]
    for g in sorted(dev):
        ids=draw[g]
        gt={k:truth[k] for k in ids}
        base=score_competition(gt,{k:alt[k][0] for k in ids})['mAP50-95']
        for j in range(1,len(NAMES)):
            x.append(np.mean([features[k][j] for k in ids],axis=0))
            joint=score_competition(gt,{k:alt[k][j] for k in ids})['mAP50-95']
            y.append(100*(joint-base))
    mat=np.array(x);target=np.array(y)
    assert np.isfinite(mat).all() and np.isfinite(target).all()
    assert (target>1e-9).sum()>=12 and (target< -1e-9).sum()>=12,'insufficient two-sided joint DEV signal'
    mean=mat.mean(0); sd=np.maximum(mat.std(0),1e-7)
    mat=(mat-mean)/sd
    rm=solve(mat.T@mat+16*np.eye(mat.shape[1]),mat.T@(target-target.mean()),assume_a='pos')
    return mean,sd,rm,float(target.mean()),dict(count=len(target),positive=int((target>1e-9).sum()),negative=int((target< -1e-9).sum()))

def apply(m,feat,groups,draw,alt):
    mean,sd,w,z,_=m
    out={};ct=Counter()
    for g in groups:
        ids=draw[g]
        xx=np.array([np.mean([feat[k][n] for k in ids],axis=0) for n in range(1,len(NAMES))])
        scores=np.r_[0.,(xx-mean)/sd@w+z]
        i=int(np.argmax(scores));ct[NAMES[i]]+=len(ids)
        out.update({k:alt[k][i] for k in ids})
    return out,dict(ct)

def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    t=time.monotonic();c=time.process_time()
    gm=SC.read_bytes();assert hashlib.sha256(gm).hexdigest()==PIN
    groups=json.loads(gm)['scene_groups']
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    bank=cached('B'); keys=sorted(bank[0]);assert len(keys)==243
    draw=defaultdict(list)
    for k in keys:draw[groups[k]].append(k)
    # Frozen scene hash rank, unrelated to labels or results.
    order=sorted(draw,key=lambda g:hashlib.sha256(('HybridQA-DEV-v1:'+g).encode()).digest())
    hold=set(order[::3]);dev=set(draw)-hold
    assert not dev&hold and len(dev)>60 and len(hold)>30
    truth=tobox({k:[r+[1.] for r in v] for k,v in b_truth(keys).items()})
    # 3×9 fixed Gaussian projection; fitted control differs only by including measured visual extras.
    pj=np.random.default_rng(20261218).normal(size=(3,256,9))/16
    geo={};vis={};alt={}
    for i,k in enumerate(keys,1):
        f=build([z[k] for z in bank]);aa=inputs(f);yy=[emit(f,x) for x in aa]
        assert yy[0]==f.rows[:f.anchor]
        sc=[describe(f,acts,rows,pj) for acts,rows in zip(aa,yy)]
        geo[k]=[v[0] for v in sc]
        vis[k]=[np.r_[a,b] for a,b in sc]
        alt[k]=[tobox({k:r})[k] for r in yy]
    mg=fit(geo,dev,truth,draw,alt); mv=fit(vis,dev,truth,draw,alt)
    p0={k:alt[k][0] for g in hold for k in draw[g]}
    pv,sv=apply(mv,vis,hold,draw,alt);pg,sg=apply(mg,geo,hold,draw,alt)
    truth_hold={k:truth[k] for k in p0}
    assert set(p0)==set(pv)==set(pg)
    aps={m:score_competition(truth_hold,p) for m,p in (('WBF',p0),('geometry_control',pg),('visual',pv))}
    print(json.dumps(dict(scope='B243 only, full-scene AP labels, fixed scene-isolated final AP on union',
        train_scenes=len(dev),hold_scenes=len(hold),train_images=len(keys)-len(p0),hold_images=len(p0),
        labels=mg[-1],arms=aps,choices_visual=sv,choices_geometry=sg,
        cpu_s=time.process_time()-c,wall_s=time.monotonic()-t),allow_nan=False))
if __name__=='__main__':main()
