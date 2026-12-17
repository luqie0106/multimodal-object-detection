"""Frozen H4-X family geometry and identity, transported to the 26-slot RealHS anchor."""
from numba import njit
import importlib
from dataclasses import replace
import numpy as np
from e05_competition_eval import Box,valid_box
from postproc_eval import CUTOFF
from hx250 import solve
W=importlib.import_module('ensemble_boxes.ensemble_boxes_wbf')

def sources(pp,ww):
    # Native ID = original slot + index in its frozen post-native-NMS bank, per stem.
    rows=[]; ids=[]
    for i,boxes in enumerate(pp):
        for j,b in enumerate(boxes):
            if b.confidence < .001: continue
            a,b0,c,d=b.xyxy
            a,b0,c,d=max(a,0.),max(b0,0.),min(c,1.),min(d,1.)
            if c<=a or d<=b0:continue
            rows.append((b.category,b.confidence*ww[i],ww[i],i,a,b0,c,d))
            ids.append((i,j))
    return np.asarray(rows,np.float64),np.asarray(ids,dtype=np.int32)

@njit
def cluster(body, keys, order_idx, bypass, match):
    # Streaming FP32 sums exactly as ensemble_boxes 1.0.11 get_weighted_box,
    # except that unnormalized masses and leaf counts continue to the next layer.
    n=len(body)
    table=np.empty_like(body)
    sums=np.zeros((n,4),np.float32)
    owner=np.empty(n,np.int32)
    leader=np.empty(n,np.int32)
    k=0; start=0; prior=-1
    for j in order_idx:
        row=body[j]
        if keys[j]!=prior:
            start=k
            prior=keys[j]
        target=-1
        if k>start and not bypass[j]:
            q,v=match(table[start:k], row)
            if v>.75: target=q+start
        if target<0:
            target=k; k+=1
            table[target,:]=row
            leader[target]=j
        else:
            table[target,1]+=row[1]
            table[target,2]+=row[2]
        for d in range(4):
            sums[target,d]+=row[1]*row[d+4]
            if leader[target]!=j:
                table[target,d+4]=np.float32(sums[target,d]/table[target,1])
        owner[j]=target
    return table[:k].copy(), owner, leader[:k].copy()

def wbf(body, group, bypass):
    # Same IoU .75 as flat. Deterministic input order on exact mass ties.
    keys=group*12+body[:,0].astype(np.int64)
    order_idx=np.lexsort((-body[:,1],keys))
    return cluster(body,keys,order_idx,bypass,W.find_matching_box_fast._matching_box)

def inner(src,mapping):
    slots=src[:,3].astype(np.int64)
    group=mapping[slots]
    z,m,l=wbf(src,group,np.bincount(mapping)[group]==1)
    z[:,3]=group[l]
    count=np.bincount(m)
    return z,m,l,count

def cross(z,n,total,nslots):
    # Preserve original flat avg overflow policy on terminal leaf count, not group count.
    t,m,l=wbf(z,np.zeros(len(z),np.int64),np.zeros(len(z),np.bool_))
    leaf=np.bincount(m,weights=n)
    assert leaf.sum()==n.sum()
    conf=np.minimum(1.,t[:,1]*np.minimum(float(nslots),leaf)/(leaf*total))
    ids=np.flatnonzero(conf>CUTOFF)
    ids=ids[np.argsort(-conf[ids],kind='stable')]
    shortlist=[]; picked=[]
    for j in ids:
        x,y,X,Y=t[j,4:]
        box=Box(int(t[j,0]),((x+X)/2,(y+Y)/2,X-x,Y-y),float(conf[j]))
        if valid_box(box):
            picked.append(j);shortlist.append(box)
            if len(picked)==200:break
    return shortlist, m, np.asarray(picked,dtype=np.int32)

def decode_families(z,budget,pre,m,ids,decode,total):
    # Cross-family observation bank Y: no flat boxes as votes, no top-k inside families.
    # Exact matching values on the stored binary64 mass. True family capacity one per
    # output per threshold. An absent leaf never contributes its configured weight.
    right={}; eligible={int(i):j for j,i in enumerate(ids)}
    avg={}; local={}; peaks=np.zeros(len(pre)); owner={}
    for j,q in enumerate(z):
        f=int(q[3]);x,y,X,Y=q[4:]
        key=(int(q[0]),max(0.,x),max(0.,y),min(1.,X),min(1.,Y))
        if key[3]<=key[1] or key[4]<=key[2]:continue
        mass=min(float(q[1]),float(budget[f]))
        k=(f,*key)
        if k not in right or right[k][0]<mass:right[k]=(mass,j)
        if m[j] in eligible:
            a=eligible[m[j]];pk=mass/budget[f]
            if pk>local.get(key,-1.):
                local[key]=pk; owner[key]=j
            peaks[a]=max(peaks[a],pk)
    for i,b in enumerate(pre):
        key=(b.category,*b.xyxy)
        if key not in avg or peaks[i]>avg[key][0]:avg[key]=(peaks[i],i)
    allx={key:t[0] for key,t in avg.items()};allx.update(local)
    L=sorted(allx,key=lambda k:(-allx[k],*k))
    Y=np.asarray([(*key[1:],v,key[0],j) for key,(v,j) in right.items()],float).reshape(-1,8)
    vals=[int(v*2**100) for v,_ in right.values()]
    denom=int(10*total*2**100)
    edge=[{} for _ in L]
    for i,j,n in decode.sparse(np.asarray(L,float).reshape(-1,5),Y,decode.TS):
        first=int(Y[j,6])*10
        for g in range(first,first+n):edge[i].setdefault(g,[]).append(j)
    for row in edge:
        for q in row.values():q.sort(key=lambda j:-vals[j])
    Yid=Y[:,7].astype(np.int32)
    for arm in ('H4-X',):
        idx=(list(range(len(L))) if arm=='H4-X' else
             sorted([i for i,k in enumerate(L) if k in avg],key=lambda i:(-avg[L[i]][0],*L[i])))
        sel,gains,_,_,_,terms,*_=solve([edge[i] for i in idx],vals,cap=200)
        boxes=[]; geom=[]
        for j,g in zip(sel,gains):
            key=L[idx[j]];score=g/denom
            if arm=='H4-X' and key in local:
                b=decode.C.box_at(Box(int(key[0]),(),score),key[1:])
                geom.append(-1-owner[key])
            else:
                b=replace(pre[avg[key][1]],confidence=score);geom.append(avg[key][1])
            boxes.append(b)
        a=np.asarray(terms,dtype=np.int32)[:,:70]
        r,c=np.nonzero(a>=0)
        lineage=np.column_stack((r,c,Yid[a[r,c]])).astype(np.int32)
        yield arm,boxes,(np.array(geom,np.int32),lineage)

