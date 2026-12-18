"""Terra R16 first qualifying fixed-seed association, only old MEAN geometry."""

import numpy as np
from numba import njit


@njit(cache=True)
def owner_index(xy):
    """Same IoU operations/order as the original vectorization; no fastmath."""
    n=xy.shape[0]
    gx=np.empty(n,np.int64)
    gx[:]=-1
    area=(xy[:,2]-xy[:,0])*(xy[:,3]-xy[:,1])
    for i in range(n):
        if gx[i]>=0:continue
        for j in range(i,n):
            if gx[j]>=0:continue
            w=max(0.,min(xy[j,2],xy[i,2])-max(xy[j,0],xy[i,0]))
            h=max(0.,min(xy[j,3],xy[i,3])-max(xy[j,1],xy[i,1]))
            q=w*h
            if q/(area[j]+area[i]-q)>.75:gx[j]=i
    return gx


def fuse_mean(per, iou_thr, weights):
    from e05_competition_eval import Box
    assert iou_thr==.75 and len(per)==len(weights)
    by=[[] for _ in range(12)]
    for rows,w in zip(per,weights):
        for b in rows:
            if b.confidence>=.001:
                # Exact max/min order matches positive finite admission, no output rounding.
                p=tuple(min(1.,max(0.,v)) for v in b.xyxy)
                if p[2]>p[0] and p[3]>p[1]:
                    by[b.category].append((b.confidence*w,p))
    out=[]
    total=sum(weights);ns=len(weights)
    for cls,items in enumerate(by):
        if not items:continue
        # Stable ties in incoming slot/row order; NOT reverse argsort.
        items.sort(key=lambda v:-v[0])
        xy=np.asarray([v[1] for v in items],dtype=np.float64)
        scores=np.asarray([v[0] for v in items],dtype=np.float64)
        groups={}
        for j,i in enumerate(owner_index(xy)):
            assert i>=0
            groups.setdefault(int(i),[]).append(j)
        for ids in groups.values():
            # Original NumPy average / mean, incoming candidate order, actual source count and weight.
            x,y,X,Y=np.average(xy[ids],axis=0,weights=scores[ids])
            confidence=float(scores[ids].mean()*min(ns,len(ids))/total)
            out.append(Box(cls,((x+X)*.5,(y+Y)*.5,X-x,Y-y),min(confidence,1.)))
    # The modern unchanged downstream make_pool performs its original Top200 and cutoff.
    # Never truncate here to the old V09 final Top100 before production credit.
    return out
