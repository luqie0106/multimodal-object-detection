"""K1 scientific evaluation, reuse R22 + R20 frozen native primitives."""
import sys, os, time, json
from pathlib import Path
from dataclasses import replace
from collections import Counter
import numpy as np
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'r22-kiro-20261215'))
import r22 as R
C=R.C
from e05_competition_eval import top_predictions, valid_box, iou
from ensemble_boxes import ensemble_boxes_wbf as W

def stat(x):
    x=np.asarray(x)
    return dict(point=x[0],ci95=np.nanquantile(x[1:601],[.025,.975],axis=0),**({'fold':x[601:606]} if len(x)>=606 else {}))

def save(name,doc):
    def clean(x):
        if isinstance(x,(np.ndarray,np.generic)):return clean(x.tolist())
        if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
        if isinstance(x,(tuple,list)):return list(map(clean,x))
        if isinstance(x,float) and not np.isfinite(x):return None
        return x
    R.compact(OUT/(name+'.json'),clean(doc))

def base(d):
    nc=np.bincount([x.category for a in d.gt.values() for x in a],minlength=12)
    d.keep=nc>=30
    d.w=np.vstack((np.ones(len(d.stems),int),d.draws,*list(d.masks.values())[:5]))
    return dict(source=os.environ['SRC'],gt=nc,classes=R.CLASSES,images=len(d.stems),scenes=len(set(d.groups.values())),
                metrics=['mAP12','mAP10','micro-hit%']+C.METRICS[1:],bootstrap='paired scene 600 seed 20261207',ledger={})

def score(d,p):
    prep=R.A.Prepared(p,d.gt,d.stems)
    aps=np.zeros((12,len(d.w),10))
    hit=np.zeros((12,10),int)
    n=np.zeros(len(d.stems),int)
    for c in range(12):
        order=np.argsort(-prep.conf[c],kind='stable')
        m=np.asarray(prep.flag[c])[:,order]
        hit[c]=m.sum(1)
        ids=np.nonzero(m)[1]; images=prep.img[c][order]
        n+=np.bincount(images[ids],minlength=len(n))
        aps[c]=R.paired(d.w,d.w@prep.gt[:,c],images,ids,np.r_[0,hit[c].cumsum()])
    full=aps.mean(0); v=np.c_[full.mean(1),aps[d.keep].mean((0,2)),10*(d.w@n)/(d.w@prep.gt.sum(1)),full]
    assert np.max(abs(v[0,[0,*range(3,13)]]-C.point(d.gt,p)))<1e-8
    return v,hit

def record(d,key,p,doc,base=None,sign=1,**meta):
    v,h=score(d,p)
    entry=dict(actual=stat(v),TP=h,**meta)
    if base:
        entry.update(value_pp=stat(sign*(v-base[0])),net_tp=sign*(h-base[1]))
    doc[key]=entry
    R.info(key, v[0,:2],(sign*(v-base[0]))[0,:2] if base else '')
    return v,h

def rows(eligible,traces,ww,slot):
    # eligible=(scored seat, pre-credit WBF confidence); traces include singleton native supplements
    geo=[];scores=[];kept=[];extras=[];counter=Counter()
    N=len(ww)-len(slot);den=sum(w for j,w in enumerate(ww) if j not in slot)
    for k,((b,raw),m) in enumerate(zip(eligible,traces)):
        selected=[r for r in m if int(r[3]) in slot]
        if len(selected)!=len(m) and len(kept)<100: kept.append(b)
        if k>=100:
            if len(kept)==100:break
            continue
        g=t=b
        if selected and len(selected)<len(m):
            counter['mixed']+=1
            rem=[r for r in m if int(r[3]) not in slot]
            z=W.get_weighted_box(rem,'avg') if len(rem)>1 else rem[0]
            g=C.box_at(b,z[4:])
            av=min(float(z[1])*min(N,len(rem))/den,1.)
            t=replace(b,confidence=av if raw is None else np.sqrt(av*(b.confidence**2/raw)))
            rep=max(selected,key=lambda r:r[1])
            if .5<=iou(rep[4:],b.xyxy)<.995:
                h=replace(C.box_at(b,rep[4:]),confidence=.03*b.confidence)
                if valid_box(h):extras.append(h)
        elif selected:counter['only']+=1
        geo.append(g);scores.append(t)
    before=[b for b,_ in eligible[:100]]
    withset=top_predictions(before+extras)
    ex={id(b) for b in extras}
    admitted=[b for b in withset if id(b) in ex]
    counter.update(extra=len(extras),entered=len(admitted),displaced=len(before)+len(admitted)-len(withset),
                   refill=len(kept)-len(before)+counter['only'])
    return dict(GEO=geo,SCORE=scores,RECALL=kept,SET=withset),counter,admitted

def clip95(e):
    out=e.copy()
    for j in (0,1):
        a=e[:,j::2,:]
        q=np.quantile(abs(a),.95)
        out[:,j::2,:]=np.clip(a,-q,q)
    return out
