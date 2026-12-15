"""R25-B fixed-seat competition scoring, B only. Run on TX from MMD root."""
import os, sys
from pathlib import Path
from dataclasses import replace
from collections import defaultdict
import numpy as np
from scipy.stats import binomtest
HERE=Path(__file__).resolve().parent
K1=HERE.parent/'r24-b-k1-20261215'
S0=HERE.parent/'r24-a-20261215'
sys.path.insert(0,str(K1))
import ledger as L
from ledger import C,R,stat,iou
A=R.A
T=R.T
L.OUT=HERE

def tert(x):
    return np.searchsorted(np.quantile(x,[1/3,2/3]),x)

def cycle(d,ids):
    rng=np.random.default_rng(20261216)
    cell=(9*d.cls+3*d.size+tert(d.s))[ids]
    dest=np.empty(len(ids),int)
    for c in np.unique(cell):
        p=rng.permutation(np.flatnonzero(cell==c))
        dest[p]=np.roll(p,1)
    return dest

def legality(x):
    return ((x[:,2:]>x[:,:2]).all(1)&(x>=-1e-14).all(1)&(x<=1+1e-14).all(1))

def align_iou(p,q):
    wh=np.minimum(p[:,2:],q[:,2:])-np.maximum(p[:,:2],q[:,:2])
    inter=wh.clip(0).prod(1)
    return inter/np.maximum((p[:,2:]-p[:,:2]).prod(1)+(q[:,2:]-q[:,:2]).prod(1)-inter,1e-30)

def mapping(d,p,identity):
    # gt -> either original global row or 70000+parent. stable local order
    out=np.full((len(d.g),10),-1,np.int32)
    for s in d.stems:
        for c,jj in d.truth[s].items():
            rec=[(k,b) for k,b in zip(identity[s],p[s]) if b.category==c]
            if not rec or not jj:continue
            table=[A.ovs(b.xyxy,d.g[jj]) for k,b in rec]
            rid=np.array([k for k,b in rec])
            for t,threshold in enumerate(T):
                z=A.assign(table,threshold,len(jj))
                out[np.array(jj)[z[z>=0]],t]=rid[z>=0]
    return out

def mc(x,y):
    def one(z):
        a,b=int((z>0).sum()),int((z<0).sum())
        return [a,b,binomtest(a,a+b).pvalue if a+b else 1.]
    z=(x>=0).astype(int)-(y>=0).astype(int)
    return dict(by_threshold=[one(a) for a in z.T],strict=one(z[:,7:].sum(1)))

def init(collect=False):
    if collect:
        orig=C.trace; streams=[]
        def trace(per,ww,verify=True):
            streams.append(per)
            return orig(per,ww,False)
        C.trace=trace
    d=R.initialize()
    if collect:
        C.trace=orig
        d.streams=streams
    doc=L.base(d)
    d.p=np.array([r.ref.xyxy for r in d.rows])
    d.side=np.tile(d.wh,2)
    d.g=np.asarray([v.xyxy for s in d.stems for v in d.gt[s]])
    d.gcls=np.asarray([v.category for s in d.stems for v in d.gt[s]])
    d.gim=np.array([i for i,s in enumerate(d.stems) for _ in d.gt[s]])
    d.garea=tert(((d.g[:,2:]-d.g[:,:2])*d.dim[d.gim]).prod(1))
    d.truth={s:defaultdict(list) for s in d.stems}
    for j,(i,c) in enumerate(zip(d.gim,d.gcls)):d.truth[d.stems[i]][c].append(j)
    d.best=np.full(len(d.g),-1,int);d.giou=np.zeros(len(d.g))
    for s in d.stems:
        for c,jj in d.truth[s].items():
            rows=[100*d.index[s]+k for k,b in enumerate(d.ref[s]) if b.category==c]
            if not rows:continue
            for j in jj:
                a=np.array([iou(d.p[k],d.g[j]) for k in rows])
                d.best[j]=rows[a.argmax()];d.giou[j]=a.max()
    d.v,d.h=L.score(d,d.ref)
    d.orig=mapping(d,d.ref,{s:np.arange(i*100,(i+1)*100) for i,s in enumerate(d.stems)})
    parity=abs(d.ref_ap[0]-R.read(C.RESULT/'D1_W0.json')['ap']).max()
    assert parity<1e-8 and np.array_equal((d.orig>=0).sum(0),d.h.sum(0))
    doc.update(parity=parity,NONE=dict(actual=stat(d.v),TP=d.h),assets=d.info)
    return d,doc

def seats(d,ids,variants):
    # Top100 common scores; only admitted proposal coordinates enter E05.
    shared=next(iter(variants.values()))
    bad={k:~legality(b) for k,b in variants.items()}
    fallback=np.logical_or.reduce(list(bad.values()))
    for b in variants.values():b[fallback]=shared[fallback]
    assert len(set(ids))==len(ids) and (np.diff(ids)>0).all()
    identity={};chosen=[]
    for i,s in enumerate(d.stems):
        jj=np.flatnonzero(ids//100==i)
        scores=np.r_[d.s[100*i:100*i+100],d.s[ids[jj]]*.03]
        order=np.argsort(-scores,kind='stable')[:100]
        chosen.extend(jj[order[order>=100]-100])
        identity[s]=np.r_[np.arange(i*100,i*100+100),70000+ids[jj]][order]
    sel=np.array(chosen,int)
    doc=dict(proposals=len(ids),seats=len(sel),displaced=len(sel),bad={k:int(z.sum()) for k,z in bad.items()},
             restored=int(fallback.sum()),restored_seats=int(fallback[sel].sum()),arms={})
    stats={'NONE':(d.v,d.orig)}
    for name,b in variants.items():
        branch=doc['arms'][name]={}
        extras={ids[j]+70000:replace(C.box_at(d.rows[ids[j]].ref,x),confidence=.03*d.s[ids[j]]) for j,x in zip(sel,b[sel])}
        pred={s:[extras[i] if i>=70000 else d.rows[i].ref for i in keys] for s,keys in identity.items()}
        v,h=L.score(d,pred)
        a=mapping(d,pred,identity)
        assert np.array_equal((a>=0).sum(0),h.sum(0))
        gain=(d.orig<0)&(a>=0)
        loss=(d.orig>=0)&(a<0)
        stable=np.zeros(70000,bool)
        stable[np.concatenate(list(identity.values()))[np.concatenate(list(identity.values()))<70000]]=True
        branch.update(actual=stat(v),TP=h,net_tp=h-d.h,new_gt=gain.sum(0),lost_gt=loss.sum(0),
                      new50_without_primary=int((gain[:,0]&(d.giou<.5)).sum()),
                      new50_no_primary_direct_child=int((gain[:,0]&(d.giou<.5)&(a[:,0]>=70000)).sum()),
                      primary_tp_displaced=((d.orig>=0)&~stable[d.orig]).sum(0),spare_tp=(a>=70000).sum(0),
                      pp_per_seat=(v[0,:2]-d.v[0,:2])/max(1,len(sel)),vs_NONE=stat(v-d.v))
        stats[name]=(v,a)
        R.info(name,'mAP12/10',v[0,:2],'delta',v[0,:2]-d.v[0,:2])
    return doc,stats,sel

def compare(stats,a,b):
    return dict(delta=stat(stats[a][0]-stats[b][0]),mc=mc(stats[a][1],stats[b][1]))
