"""Exact pool instrumentation prep: no file reading or score/performance run on import."""
from collections import defaultdict
from dataclasses import dataclass,replace
from math import sqrt

import numpy as np

ADD_WEIGHT=2.
THRESHOLDS=(.50,.75,.90,.95)


@dataclass(frozen=True)
class Row:
    box:object
    ids:tuple
    kind:int=-1


def box_key(b):
    return b.category,b.xywh


def lift(rows,fun):
    # Match immutable input object identity for NMS/Top100; never by
    # geometry closest neighbour, rank reuse or mutable class name.
    current={id(x.box):x for x in rows}
    answer=fun([x.box for x in rows])
    if not all(id(b) in current for b in answer):
        raise ValueError('operator lost candidate lineage identity')
    return [current[id(b)] for b in answer]


def packet_rows(z,box):
    h,w,*_=z['valid_and_original_hw']
    q=z['Q32_raw300__normalized_cxcywh_score']
    cls=z['Q32_raw300__labels']; qi=z['Q32_raw300__query']
    q=[Row(box(int(c),tuple(map(float,v[:4])),float(v[4])),(f'Q32:{int(t)}:{int(c)}',))
       for v,c,t in zip(q,cls,qi)]
    joint=[]
    for n in ('J_ATSS','J_RoI'):
        a=n+'__'
        for i,(p,b,c,s) in enumerate(zip(z[a+'id'],z[a+'final_xyxy'],z[a+'final_class'],z[a+'score'])):
            x,y,X,Y=map(float,b)
            ident=':'.join(str(int(z)) for z in p)
            if float(s)>=.001 and X>x and Y>y:
                v=((x+X)/(2*w),(y+Y)/(2*h),(X-x)/w,(Y-y)/h)
                joint.append(Row(box(int(c),v,float(s)),(f'{n}:{ident}:q{i}',)))
    return q,joint


def lineage_replay(core,per,stem,B,injected,q32,mode,*,shared=None,verify=True):
    """Use archived core .trace/.make_pool/credit/nms; assert baseline externally."""
    need=tuple(core.labels.index(k) for k in ('R6','R7'))
    pp=[list(v) for v in per]
    if not all(isinstance(v,Row) for bank in pp for v in bank):
        raise ValueError('raw source IDs required before WBF')
    if mode not in ('REF','SLOT','ADD','BYPASS','SLOT_ATSS'):
        raise ValueError('only the prereviewed comparison arms')
    inherited=list(core.ww)
    # Old Q32 ingress ran native .70 before the WBF-internal .001 floor.
    # Keep even discarded-by-WBF source rows in the exact ingress comparison.
    q=lift(q32,lambda b:core.nms(b,.7))
    if [v.box for v in pp[B]]!=[v.box for v in q]:
        raise ValueError('exact archived B Q32 pre-WBF anchor not reproduced')
    if mode=='SLOT_ATSS':
        injected=[r for r in injected if r.ids[0].startswith('J_ATSS:')]
    # Union of the two injected origins, but no duplicate WBF tickets.
    j=lift(injected,lambda b:core.nms(b,.7))
    j=sorted(j,key=lambda r:-r.box.confidence)[:300]
    w=list(inherited)
    if mode in ('SLOT','SLOT_ATSS'):
        pp[B]=lift(q32+injected,lambda b:core.nms(b,.7))
        pp[B]=sorted(pp[B],key=lambda r:-r.box.confidence)[:300]
    elif mode=='ADD':
        pp.append(j);w.append(ADD_WEIGHT)
    core.ww=np.asarray(w)
    try:
        inputs=[[r.box for r in bank] for bank in pp]
        if shared is not None and mode=='BYPASS':
            fused,members,existing_clusters=shared['BASE']
        else:
            fused,members=core.trace(inputs,.75)
            existing_clusters=None
            if verify and fused!=core.fuse(inputs,.75,w):
                raise ValueError('actual WBF trace disagrees with native frozen WBF')
        raw=defaultdict(set)
        def xy(b):
            return tuple(min(1.,max(0.,float(v))) for v in b.xyxy)
        for k,bank in enumerate(pp):
            for r in bank:
                if r.box.confidence>=.001:
                    raw[k,r.box.category,xy(r.box),float(r.box.confidence)*w[k]].update(r.ids)
        clusters=[]; ambiguous=0
        for b,children in (() if existing_clusters is not None else zip(fused,members)):
            ids=set()
            for child in children:
                sub=(int(child[3]),int(child[0]),tuple(map(float,child[4:])),float(child[1]))
                v=raw[sub]
                if not v:
                    raise ValueError('unexplained clipped weighted member identity')
                ambiguous+=len(v)>1
                ids.update(v)
            clusters.append(Row(b,tuple(sorted(ids)),0))
        if existing_clusters is not None:
            clusters,ambiguous=existing_clusters
        elif shared is not None and mode=='REF':
            shared['BASE']=(fused,members,(clusters,ambiguous))
        lookup={id(r.box):r for r in clusters}
        old,kind=core.make_pool(fused,core.c4[stem],core.best[stem],sum(w),core.cfg['best_weight'])
        old=[replace(lookup[id(b)],kind=int(k)) if int(k)==0 else Row(b,(f'LEGACY_SIDE:{int(k)}:{i}',),int(k))
             for i,(b,k) in enumerate(zip(old,kind))]
        contenders=old
        if mode=='BYPASS':
            # One frozen ×2 normalized admission coefficient (like an existing
            # side stream). No WBF participation or additional support vote.
            out=[]
            for r in j:
                if core.valid_box(r.box) and r.box.confidence>core.CUTOFF:
                    out.append(Row(replace(r.box,confidence=r.box.confidence*ADD_WEIGHT/sum(w)),r.ids,3))
            seen=set();contenders=[]
            for r in sorted(old+out,key=lambda a:-a.box.confidence):
                k=box_key(r.box)
                if k not in seen:
                    seen.add(k);contenders.append(r)
        features=core.pool_features([r.box for r in contenders],inputs[need[0]],inputs[need[1]],
                                    np.asarray([r.kind for r in contenders]),'TransferExpanded')
        head=core.heads[core.fold[stem]]
        if features.shape!=(len(contenders),32) or head.n_features_in_!=32:
            raise ValueError('no ad hoc new-head zero fills or feature changes')
        rc=np.clip(head.predict(features),.001,1.)
        ranked=[replace(r,box=replace(r.box,confidence=float(np.sqrt(r.box.confidence*quality))))
                for r,quality in zip(contenders,rc)]
        kept=lift(ranked,lambda b:core.nms(b,.9))
        top=lift(kept,lambda b:core.submit(b,0))
        # For the original path all ranked endpoints must be indistinguishable from
        # the uninstrumented production path, not merely equal AP or box counts.
        if mode=='REF' and verify and [r.box for r in top]!=core.compose(inputs,stem,'REF')['REF']:
            raise ValueError('original fixed-score route changed')
        return dict(before_wbf=[r for bank in pp for r in bank],wbf_or_native=clusters,
                    before_credit=contenders,credit_rank=sorted(ranked,key=lambda r:-r.box.confidence),nms90=kept,top100=top,
                    unresolved_exact_duplicate_signature=ambiguous)
    finally:core.ww=np.asarray(inherited)


def offline_relations(baseline,trial,truth,iou):
    """Image-level GT-only opportunity sets; official greedy AP is separate."""
    if not truth:
        return {}
    gt=np.asarray([g.xyxy for g in truth],dtype=np.float64)
    gc=np.asarray([g.category for g in truth])
    ga=np.prod(gt[:,2:]-gt[:,:2],axis=1)
    def best(rows):
        if not rows:return np.zeros(len(gt),dtype=np.float64)
        boxes=np.asarray([r.box.xyxy for r in rows],dtype=np.float64)
        ca=np.asarray([r.box.category for r in rows])
        ba=np.prod(boxes[:,2:]-boxes[:,:2],axis=1)
        inter=np.maximum(0.,np.minimum(gt[:,None,2:],boxes[None,:,2:])-
                         np.maximum(gt[:,None,:2],boxes[None,:,:2])).prod(2)
        union=ga[:,None]+ba[None,:]-inter
        out=np.divide(inter,union,out=np.zeros_like(inter),where=union>0)
        return np.where(gc[:,None]==ca[None,:],out,0.).max(1)
    native=best(baseline)
    ii=best([v for v in trial if any(i.startswith('J_') for i in v.ids)])
    mixed=best(trial)
    return {j:dict(prior_best=float(v),j_best=float(r),final_best=float(m),
              new_geometry={str(t):int(v<t<=r) for t in THRESHOLDS},
              joint_new={str(t):int(v<t<=m) for t in THRESHOLDS},
              lost={str(t):int(m<t<=v) for t in THRESHOLDS},
              new_recall_50=bool(v<.5<=r),same_instance_kept_higher_iou=bool(.5<=v<r))
            for j,(v,r,m) in enumerate(zip(native,ii,mixed))}
