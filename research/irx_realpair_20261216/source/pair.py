"""Verbatim S-PAIR matrix/link/fused at 275da60 and R20 box_at at 29baa927, with production-only adapter."""
import collections
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from e05_competition_eval import valid_box
from r9_cpu.d2_rt_duplicates_lib import nms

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

def matrix(a,b):
    a=np.array([x.xyxy for x in a]); b=np.array([x.xyxy for x in b])
    wh=np.maximum(0, np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]))
    it=wh[...,0]*wh[...,1]
    un=np.prod(a[:,2:]-a[:,:2],axis=1)[:,None]+np.prod(b[:,2:]-b[:,:2],axis=1)[None,:]-it
    return it/un

def link(left,right):
    """Match only permitted same-class rows; confidence is not a matching key."""
    A=sorted(left,key=lambda p:p[1][0][1]); B=sorted(right,key=lambda p:p[1][0][1])
    by_a=collections.defaultdict(list); by_b=collections.defaultdict(list)
    for i,(b,ids) in enumerate(A):
        by_a[b.category].append(i)
    for j,(b,ids) in enumerate(B):
        by_b[b.category].append(j)
    matches={}
    used=set()
    for c,ii in by_a.items():
        jj=by_b[c]
        if not jj:
            continue
        m=matrix([A[i][0] for i in ii],[B[j][0] for j in jj])
        a,b=np.where(m>=.75)
        for k in np.lexsort((b,a,-m[a,b])):
            i,j=ii[a[k]],jj[b[k]]
            if i not in matches and j not in used:
                matches[i]=j;used.add(j)
    return A,B,matches,used

def fused(cf,left,right):
    if left is right:
        return left, {"self":len(left)}
    A,B,m,U=link(left,right)
    out=[]
    for i,(a,aid) in enumerate(A):
        if i in m:
            b,bid=B[m[i]]
            w,z=a.confidence,b.confidence
            coords=(w*np.array(a.xyxy)+z*np.array(b.xyxy))/(w+z)
            out.append((cf.c.box_at(replace(a,confidence=(w+z)/2),coords),aid+bid))
        else:
            out.append((replace(a,confidence=a.confidence/2),aid))
    out.extend((replace(b,confidence=b.confidence/2),bid) for j,(b,bid) in enumerate(B) if j not in U)
    index={id(b):ids for b,ids in out}
    eligible=[b for b,ids in out if b.confidence>=.001]
    kept=cf.c.nms(eligible,.70)
    stat=dict(left=len(A),right=len(B),pairs=len(m),left_only=len(A)-len(m),right_only=len(B)-len(m),
              floor_drop=len(out)-len(eligible),nms_drop=len(eligible)-len(kept),out=len(kept),
              surviving_singleton=sum(len(index[id(b)])==1 for b in kept))
    return [(b,index[id(b)]) for b in kept],stat
 
def retained(raw, label):
    lineage={id(b):j for j,b in enumerate(raw)}
    assert all(valid_box(b) for b in raw)
    return [(b,((label,lineage[id(b)]),)) for b in nms([b for b in raw if b.confidence>=.001],.70)]

def merged(left,right):
    cf=SimpleNamespace(c=SimpleNamespace(box_at=box_at,nms=nms))
    rows,counts=fused(cf,retained(left,"left"),retained(right,"right"))
    return [box for box,_ in rows],counts
