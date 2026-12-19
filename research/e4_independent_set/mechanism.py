"""Frozen E4: matching on exactly two independent witness banks, no labels."""
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from math import isfinite,lcm

import numpy as np
from e05_competition_eval import Box, IOU_THRESHOLDS, valid_box
from postproc_eval import CUTOFF, submit
from r9_cpu.util import iou_matrix

LAM=.03
DUP=.98


def box(row):
    if (len(row)!=6 or isinstance(row[0],(bool,np.bool_)) or
        not isinstance(row[0],(int,float,np.integer,np.floating)) or not isfinite(row[0]) or int(row[0])!=row[0]):
        raise ValueError('frozen candidate schema [integer class, normalized cxcywh, score]')
    b=Box(int(row[0]),tuple(float(x) for x in row[1:5]),float(row[5]))
    if not valid_box(b):raise ValueError('invalid native or sealed geometry')
    return b

def row(b):
    return [b.category,*b.xywh,b.confidence]

def xy(bb):
    return np.asarray([b.xyxy for b in bb],dtype=np.float64).reshape(-1,4)

@lru_cache(maxsize=2048)
def harmonic(n):
    if not n:return (),1
    H=lcm(*range(1,n+1))
    u=tuple(H//i for i in range(1,n+1))
    return u,sum(u)

class PrefixMatching:
    """Exact augment: old maximum matching stays maximum after adding one left.

    Rights have fixed positive weights depending only on rank. Alternation
    retains every old matched right and adds the best reachable *free* right.
    With an optimal old assignment this is an optimal one-vertex extension;
    no positive-weight old-only augment or cycle was left after the last step.
    """
    def __init__(self,edges,weights):
        self.edges=edges
        self.weights=weights
        self.right={}
        self.left={}

    def probe(self,root):
        prior={}
        todo=[root]
        rs=self.right
        best=None
        for a in todo:
            for b in self.edges[a]:
                if b in prior:continue
                prior[b]=a
                paired=rs.get(b)
                if paired is not None:
                    todo.append(paired)
                elif best is None or b<best:
                    best=b
                    if b==0:return self.weights[0],best,prior
        return (0,None,prior) if best is None else (self.weights[best],best,prior)

    def add(self,root,proposal=None):
        _,b,path=self.probe(root) if proposal is None else proposal
        if b is None:return
        while b is not None:
            a=path[b]
            prev=self.left.get(a)
            self.right[b]=a
            self.left[a]=b
            b=prev

def class_graph(c,allbox,witnesses):
    bb=xy(allbox)
    members=[]
    for w in witnesses:
        z=w[w[:,0]==c]
        # Stable descending source weights, ties preserve exact original rows.
        ix=np.argsort(-z[:,5],kind='stable')
        z=z[ix]
        q=z[:,1:5]
        wh=q[:,2:4]/2
        wxy=np.concatenate((q[:,:2]-wh,q[:,:2]+wh),axis=1)
        mat=iou_matrix(bb,wxy) if len(wxy) else np.zeros((len(bb),0))
        rank,_=harmonic(len(q))
        members.append((mat,rank,sum(rank) or 1))
    graphs=[]
    for f,(mat,right,den) in enumerate(members):
        if not right:continue
        other=members[1-f][2]
        scaled=tuple(x*other for x in right)
        for t in IOU_THRESHOLDS:
            if len(mat) and np.any(mat>=t):
                edges=tuple(tuple(int(v) for v in np.flatnonzero(q>=t)) for q in mat)
                graphs.append(PrefixMatching(edges,scaled))
    return graphs

def prepare(ref,native):
    if submit(ref,0)!=ref:raise ValueError('REF fails exact original cutoff and Top100 order')
    ext=[]; native_id=[]; raw_score=[]; max_ref=[]; stats=Counter()
    for c in range(12):
        key=[(i,b) for i,b in enumerate(native) if b.category==c and b.confidence*LAM>CUTOFF]
        parents=[b for b in ref if b.category==c]
        values=iou_matrix(np.clip(xy([b for i,b in key]),0,1),xy(parents)).max(axis=1) if key and parents else np.zeros(len(key))
        for (i,b),v in zip(key,values):
            if v>=DUP:
                stats['excluded_near_ref']+=1
                continue
            x,y,u,w=np.clip(b.xyxy,0,1)
            b1=Box(c,((x+u)/2,(y+w)/2,u-x,w-y),b.confidence*LAM)
            if not valid_box(b1):raise ValueError('post-clipping legal native invariant failed')
            ext.append(b1);native_id.append(i);raw_score.append(b.confidence);max_ref.append(float(v))
    order=sorted(range(len(ext)),key=lambda i:native_id[i])
    ext=[ext[i] for i in order]
    tags={id(b):('E',i) for b,i in zip(ext,order)}
    tage={id(b):('R',i) for i,b in enumerate(ref)}
    positions=[tags[id(b)] if id(b) in tags else tage[id(b)] for b in submit([*ref,*ext],0)]
    idx=[native_id[i] for i in order];score=[raw_score[i] for i in order]
    mx=[max_ref[i] for i in order]
    uu={orig:i for i,orig in enumerate(order)}
    positions=[(kind,uu[i] if kind=='E' else i) for kind,i in positions]
    return ext,positions,idx,score,mx,stats

def decode(ref,native,witnesses):
    ext,pos,idx,score,mx,stats=prepare(ref,native)
    held=[b for b in ref]
    base=[held[i] if k=='R' else ext[i] for k,i in pos]
    out={arm:list(base) for arm in ('Append','Singleton','Set')}
    stats['new_slots']=sum(k=='E' for k,i in pos)
    stats['REF_displaced']=len(ref)-sum(k=='R' for k,i in pos)
    stats['eligible_external']=len(ext)
    stats['REF_rows']=len(ref)
    stats['images_with_slots']=bool(stats['new_slots'])
    stats['images']+=1
    lineage={arm:{p:idx[i] for p,(k,i) in enumerate(pos) if k=='E'} for arm in out}
    for c in sorted({ext[i].category for k,i in pos if k=='E'}):
        rr=[(p,i) for p,(k,i) in enumerate(pos) if k=='R' and held[i].category==c]
        ee=[(p,i) for p,(k,i) in enumerate(pos) if k=='E' and ext[i].category==c]
        option=[i for i,b in enumerate(ext) if b.category==c]
        allbox=[held[i] for p,i in rr]+[ext[i] for i in option]
        N=len(rr);map_r={p:i for i,(p,j) in enumerate(rr)}
        graphs=class_graph(c,allbox,witnesses)
        addrs=list(range(N,len(allbox)))
        ids={l:i for l,i in zip(addrs,option)}
        static=sorted(addrs,key=lambda i:(-sum(g.weights[g.edges[i][0]] for g in graphs if g.edges[i]),
                                          -score[ids[i]],idx[ids[i]]))
        order=sorted(addrs,key=lambda i:(-score[ids[i]],idx[ids[i]]))
        used=set();sp={p:b for (p,_),b in zip(ee,static)}
        ordered=sorted([*(p for p,i in rr),*(p for p,i in ee)])
        for p in ordered:
            if p in map_r:
                for g in graphs:g.add(map_r[p])
                continue
            l=sp[p];out['Singleton'][p]=replace(allbox[l],confidence=base[p].confidence)
            lineage['Singleton'][p]=idx[ids[l]]
            best=-1;choice=None;best_proof=None;ties=0
            for l in order:
                if l in used:continue
                ps=[g.probe(l) for g in graphs]
                power=sum(q[0] for q in ps)
                if power>best:
                    choice=l;best=power;best_proof=ps;ties=1
                elif power==best:ties+=1
            if choice is None:raise ValueError('external class position without unused eligible row')
            used.add(choice)
            for g,q in zip(graphs,best_proof):g.add(choice,q)
            i=ids[choice]
            stats['Set_positive_gain']+=int(best>0);stats['Set_tied_position']+=int(ties>1)
            out['Set'][p]=replace(allbox[choice],confidence=base[p].confidence)
            lineage['Set'][p]=idx[i]
    by_id=dict(zip(idx,mx))
    base_order=[(b.category,b.confidence) for b in base]
    for arm,v in out.items():
        ai=lineage[arm]
        if len(set(ai.values()))!=len(ai):raise ValueError('same source row reused')
        if base_order!=[(b.category,b.confidence) for b in v] or submit(v,0)!=v:
            raise ValueError('mismatching fixed score/class/seat or final submission')
        stats[arm+'_switch_vs_append']=sum(x!=lineage['Append'][p] for p,x in ai.items())
        stats[arm+'_independent_geometry_lt50']=sum(by_id[x]<.5 for x in ai.values())
        stats[arm+'_alternative_geometry_ge50']=sum(by_id[x]>=.5 for x in ai.values())
    return out,stats,lineage
