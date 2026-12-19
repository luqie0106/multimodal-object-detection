"""Fixed matched-dose edge action placebo; independent of labels and fit."""
from collections import defaultdict,Counter
import numpy as np
from edge import FACE,axes,decode

SEED=1400

def words(r):
    width,height=r['wh'];l,t,x,y=r['crop']
    # Crop-border exposure and complete original patch-support status.
    return (int(r['c']),tuple(r['visible']),(l==0,t==0,x==width,y==height),tuple((legal_margin(r)<=.08).tolist()))

def legal_margin(r):
    b=np.asarray(r['xyxy'],dtype=np.float64);w,h=r['wh']
    return 2*np.array((b[0],b[1],w-b[2],h-b[3]),dtype=np.float64)/axes(b)

def placebo(rows,deltas):
    """Single disjoint pair swap per group, if both incoming moves are legal.
    Preserve realized rows and edge masks; one common active dose pool per group.
    No resampling, tuning, GT, fitting or frame selection."""
    true=np.array(deltas,dtype=np.float64,copy=True)
    if true.shape!=(len(rows),4) or not np.isfinite(true).all() or np.any(np.abs(true)>.0800000001):
        raise ValueError('wrong fixed visual action shape or range')
    legal=np.zeros(len(rows),bool)
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        q=np.asarray(r['xyxy'],dtype=np.float64)
        true[i,~np.asarray(r['visible'],dtype=bool)]=0
        if decode(r,true[i]) is None:
            true[i]=0
            continue
        legal[i]=True
        real_move=.5*true[i]*np.asarray(FACE)*axes(q)
        realized=(q+real_move)!=q
        true[i,~realized]=0
        for e in np.flatnonzero(realized):
            key=words(r)+(tuple(realized.tolist()),int(e))
            groups[key].append(i)
    out=true.copy();rgen=np.random.default_rng(SEED);stats=Counter()
    stats['active_rows']=int(legal.sum())
    stats['groups']=len(groups)
    stats['singletons']=sum(len(j)==1 for j in groups.values())
    for key,ll in sorted(groups.items()):
        e=key[-1];p=rgen.permutation(ll)
        stats['active_edges']+=len(ll)
        for i,j in zip(p[::2],p[1::2]):
            a,b=true[i,e],true[j,e]
            if a==b:stats['pairs_same_dose']+=1;continue
            if b < -legal_margin(rows[i])[e] or a < -legal_margin(rows[j])[e]:
                stats['pairs_boundary_refused']+=1;continue
            # Near floating edge cases must preserve effective support, not
            # produce an invalid or sub-ULP no-op in its recipient box.
            x,y=out[i].copy(),out[j].copy()
            x[e]=b;y[e]=a
            if decode(rows[i],x) is None or decode(rows[j],y) is None:
                stats['pairs_numeric_refused']+=1;continue
            xi=np.asarray(rows[i]['xyxy']);yj=np.asarray(rows[j]['xyxy'])
            if xi[e]+.5*b*FACE[e]*axes(xi)[e]==xi[e] or yj[e]+.5*a*FACE[e]*axes(yj)[e]==yj[e]:
                stats['pairs_numeric_refused']+=1;continue
            out[i],out[j]=x,y;stats['pairs_swapped']+=1
        if sorted(out[ll,e].tolist())!=sorted(true[ll,e].tolist()):
            raise ValueError('false comparator changed the signed normalized dose multiset')
    if not np.array_equal(np.not_equal(out,0),np.not_equal(true,0)):
        raise ValueError('false comparator changed realized action masks')
    if [decode(r,a) is not None for r,a in zip(rows,out)]!=legal.tolist():
        raise ValueError('false comparator changed realized candidate support')
    stats['permuted_edges']=int(np.sum(out!=true))
    stats['different_rows']=int(np.any(out!=true,axis=1).sum())
    return true,out,dict(stats)
