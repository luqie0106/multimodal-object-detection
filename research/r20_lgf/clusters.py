"""Frozen WBF support, matching, fixed geometry controls and competition AP."""
import time
from collections import Counter
from dataclasses import dataclass, replace
from single import *
import numpy as np
import ensemble_boxes.ensemble_boxes_wbf as W
from e05_competition_eval import iou, valid_box
sys.path.extend([str(ROOT/'runs/ops/spatial-edge-20261207/inputs/source'),
                 str(ROOT/'.r45-envs/ltdetr/lib/python3.10/site-packages'),
                 str(Path.home()/'miniconda3/envs/fusion/lib/python3.10/site-packages')])
from dfine_bootstrap import Prepared

RESULT=DIR/'results'
METRICS=['mAP50-95']+[f'AP{j}' for j in range(50,100,5)]

def box_at(old,b):
    x,y,u,v=map(float,b)
    result=replace(old,xywh=((x+u)/2,(y+v)/2,u-x,v-y))
    if not valid_box(result):
        # A full-span edge can sum to 1+1 ULP under FP32 softmax.
        # Preserve every previously accepted box; only repair roundoff at the image boundary.
        eps=2*np.finfo(np.float32).eps
        assert all(0 <= t <= 1+eps for t in (x,y,u,v)) and max(u,v)>1,(x,y,u,v)
        u,v=min(1.,u),min(1.,v)
        result=replace(old,xywh=((x+u)/2,(y+v)/2,u-x,v-y))
        assert valid_box(result)
    return result

def trace(per,ww,verify=True):
    # Same E0 traced primitives; all sources, preserve input stream ordering and ties.
    ww=np.array(ww,dtype=float)
    corners=[[[max(0.,min(1.,v)) for v in b.xyxy] for b in bs] for bs in per]
    conf=[[b.confidence for b in r] for r in per];labels=[[b.category for b in r] for r in per]
    rows=[]; clusters=[]
    for rs in W.prefilter_boxes(corners,conf,labels,ww,.001).values():
        members=[]; weighted=np.empty((0,8))
        for r in rs:
            j,_=W.find_matching_box_fast(weighted,r,.75)
            if j<0:
                members.append([r.copy()]);weighted=np.vstack((weighted,r.copy()))
            else:
                members[j].append(r);weighted[j]=W.get_weighted_box(members[j],'avg')
        for j,c in enumerate(members):weighted[j,1]=weighted[j,1]*min(len(ww),len(c))/ww.sum()
        rows.extend(weighted);clusters.extend(members)
    if not rows:return [],[],0.
    rows=np.asarray(rows); order=rows[:,1].argsort()[::-1];rows=rows[order]
    err=0.
    if verify:
        b,s,l=W.weighted_boxes_fusion(corners,conf,labels,weights=ww,iou_thr=.75,skip_box_thr=.001)
        assert np.array_equal(rows[:,0],l)
        err=float(max(abs(rows[:,4:]-b).max(),abs(rows[:,1]-s).max()))
        assert err<1e-6,err
    return ([box_at(Box(int(r[0]),(),min(float(r[1]),1.)),r[4:]) for r in rows],
            [np.asarray(clusters[j]) for j in order],err)

@dataclass
class Cluster:
    stem:str
    row:int
    ref:Box
    small:bool
    a:np.ndarray # E0 [category,s*w,w,stream,x1,y1,x2,y2]
    gt:object=None

def match(stem,refs,clusters,truth,small):
    used=set()
    for j,(b,c) in enumerate(zip(refs,clusters)):
        avail=[(i,iou(b.xyxy,g.xyxy)) for i,g in enumerate(truth) if i not in used and g.category==b.category]
        target=None
        if avail:
            i,quality=max(avail,key=lambda t:t[1])
            if quality>=.5: used.add(i);target=truth[i].xyxy
        yield Cluster(stem,j,b,small,c,target)

def partition(stems,truth,k):
    if k=='H':
        spec=read(ROOT/'mmd_r38_r39_v16.json')
        folds=read(E.checked(ROOT,spec['folds']))['folds']
        groups={r['stem']:r['scene'] for f in folds for r in f}
        idx={r['stem']:i for i,f in enumerate(folds) for r in f}
        new=read(C3/'hgroups.json')
        assert Counter(new.values())=={'A':229,'B':226,'new':145}
    else:
        full=read(SCENES)['scene_groups'];groups={s:full[s] for s in stems}
        count=Counter()
        for s in stems:count[groups[s]]+=len(truth[s])
        rng=np.random.default_rng(20261220)
        keys=sorted(count);rng.shuffle(keys);total=[0]*5; f={}
        for name in sorted(keys,key=count.get,reverse=True):
            i=int(np.argmin(total));f[name]=i;total[i]+=count[name]
        idx={s:f[groups[s]] for s in stems};new={}
    unique=sorted(set(groups.values()));ids={g:i for i,g in enumerate(unique)}
    assert len(unique)==dict(A=318,B=290,H=364)[k]
    sid=np.array([ids[groups[s]] for s in stems])
    draws=np.random.default_rng(20261207).multinomial(len(ids),np.full(len(ids),1/len(ids)),size=600)[:,sid]
    masks={f'fold{i}':np.array([int(idx[s]==i) for s in stems]) for i in range(5)}
    if new:
        for v in ('A','B','new'):masks[v]=np.array([int(new[s]==v) for s in stems])
        masks['shared']=1-masks['new']
    return idx,groups,draws,masks

class Domain:
    def __init__(self,k,transfer=False):
        self.stems,self.gt,dims=annotation(k)
        self.fold,self.groups,self.draws,self.masks=partition(self.stems,self.gt,k)
        if transfer: assert k=='H'
        paths=[EH,RFH,XH] if transfer else [FA[k],DIR/'R'/f'{k}.json.gz',DIR/'D'/f'{k}.json.gz']
        files={str(p):sha(p) for p in paths}
        if not transfer:
            assert files[str(paths[0])]==read(DIR/'assets.json')[k]['raw_sha']
            for p in paths[1:]:assert files[str(p)]==read(p.with_suffix(''))['sha']
        streams=[candidates(p,self.stems) for p in paths]
        self.ref={};self.rows=[];err=0.
        for s in self.stems:
            refs,mem,e=trace([r[s] for r in streams],[2,4,4]);err=max(err,e)
            self.ref[s]=refs[:100]
            self.rows.extend(match(s,refs[:100],mem[:100],self.gt[s],dims[s]==(640,360)))
        self.multi=[r for r in self.rows if len(r.a)>1]
        self.train=[r for r in self.multi if r.gt is not None]
        self.info=dict(paths=files,max_native_wbf_deviation=err,images=len(self.stems),groups=len(set(self.groups.values())),
                       top100=len(self.rows),multi=len(self.multi),matched_multi=len(self.train),
                       multiplicity=Counter(len(r.a) for r in self.rows),fold_gt=[sum(len(self.gt[s]) for s in self.stems if self.fold[s]==i) for i in range(5)])

    def predictions(self,z):
        out={s:v.copy() for s,v in self.ref.items()}
        assert len(z)==len(self.multi)
        for c,b in zip(self.multi,z):out[c.stem][c.row]=box_at(c.ref,b)
        return out

def baseline(rows,arm):
    result=[];bad=0
    for c in rows:
        b=c.a[:,4:];q=c.a[:,1];ref=c.ref.xyxy
        if arm=='W0-med':
            z=[]
            for v in b.T:
                j=v.argsort();z.append(v[j[q[j].cumsum().searchsorted(q.sum()/2)]])
        elif c.gt is None or arm=='W0':z=ref
        elif arm=='O-hull': z=np.clip(c.gt,b.min(0),b.max(0))
        elif arm=='O-edge': z=b[abs(b-c.gt).argmin(0),range(4)]
        else:raise ValueError(arm)
        if z[0]>=z[2] or z[1]>=z[3]:bad+=1;z=ref
        result.append(z)
    return np.asarray(result),bad

def geometry_stats(rows,pred):
    # Frozen matched GT; both all matched and modifiable (multi-member) denominators.
    matched=[r for r in rows if r.gt is not None]
    base=np.array([iou(r.ref.xyxy,r.gt) for r in matched])
    now=np.array([iou(pred[r.stem][r.row].xyxy,r.gt) for r in matched])
    best=np.array([iou(r.a[r.a[:,1].argmax(),4:],r.gt) for r in matched])
    mult=np.array([len(r.a)>1 for r in matched])
    by=np.full((len(matched),int(max(r.a[:,3].max() for r in matched))+1),-1.)
    for i,r in enumerate(matched):
        for v in r.a:
            j=int(v[3]);by[i,j]=max(by[i,j],iou(v[4:],r.gt))
    out={}
    for label,mask in [('all',np.ones(len(matched),bool)),('multi',mult)]:
        ret=out[label]={}
        for t in (.75,.9,.95):
            def rate(num,den):
                n=int((mask&den&num).sum());d=int((mask&den).sum())
                return [n,d,n/d if d else None]
            sole=(by>=t).sum(1)==1
            ret[str(t)]=dict(R=rate(now>=t,by.max(1)>=t),D=rate(now<t,best>=t),U=rate(now>=t,sole),
               U_by_source=[rate(now>=t,sole&(v>=t)) for v in by.T],
               rescue=int((mask&(base<t)&(now>=t)).sum()),damage=int((mask&(base>=t)&(now<t)).sum()))
    return out

def point(gt,pred):
    m=E.metrics(gt,pred)
    return np.array([100*m['mAP50-95']]+[100*v for v in m['by_iou'].values()])

def scores(domain,pred):
    prep=Prepared(pred,domain.gt,domain.stems)
    actual=point(domain.gt,pred)
    def stat(v):
        x=prep.evaluate(v)*100
        return np.r_[x.mean(),x]
    assert abs(actual-stat(np.ones(len(domain.stems),dtype=int))).max()<1e-7
    return dict(ap=actual.tolist(),strata={k:stat(v).tolist() for k,v in domain.masks.items()}),np.array([stat(d) for d in domain.draws])

