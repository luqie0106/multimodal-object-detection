"""Frozen authored WBF role split. No model/GT imports or score fitting here."""
from collections import defaultdict
from dataclasses import replace
import math

THR=(.50,.75,.90,.95)
SLOT=25
APPEND_WEIGHT=2.
CUTOFF=.001


def coords(box):
    return tuple(max(0.,min(1.,float(t))) for t in box.xyxy)


def row(box):
    return [int(box.category),*[float(t) for t in box.xywh],float(box.confidence)]


def signature(category, weighted_confidence, bounds):
    return (int(category),float(weighted_confidence),*map(float,bounds))


def real_members(per,w,clusters):
    look=[]
    for rows,weight in zip(per,w,strict=True):
        bucket=defaultdict(list)
        for j,b in enumerate(rows):bucket[signature(b.category,b.confidence*weight,coords(b))].append(j)
        look.append(bucket)
    groups=[]
    for members in clusters:
        tags=[]
        for v in members:
            s=int(v[3]);k=signature(v[0],v[1],v[4:8])
            if not look[s].get(k):
                raise ValueError('unbound exact upstream native row; no approximate matching')
            # Ambiguous identical input rows are carried as an equivalence class.
            tags.append((s,tuple(look[s][k])))
        groups.append(tuple(sorted(tags)))
    return groups


def traced(core,per,weights):
    prior=core.ww
    try:
        core.ww=core.np.asarray(weights,dtype=float)
        fused,clusters=core.trace(per,.75)
    finally:core.ww=prior
    return fused,clusters,real_members(per,weights,clusters)


def bypass(core,old,extra,new_total,new_sources):
    old_boxes,clusters,IDs=old
    output=[]
    for box,raw in zip(old_boxes,clusters,strict=True):
        if len(raw)==1:s=float(raw[0][1])
        else:s=float(core.W.get_weighted_box(raw,'avg')[1])
        output.append(replace(box,confidence=min(s*min(new_sources,len(raw))/new_total,1.)))
    provenance=list(IDs)
    for j,b in enumerate(extra):
        if b.confidence<CUTOFF:continue
        x1,y1,x2,y2=coords(b)
        if x1>=x2 or y1>=y2:continue
        output.append(core.Box(b.category,((x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1),
                               b.confidence*APPEND_WEIGHT/new_total))
        provenance.append(((SLOT,(j,)),))
    return output,provenance


def value_layer(core,fused,per,stem,total):
    """Exactly the historical features, real fold head, NMS90 and Top100."""
    pool,kinds=core.make_pool(fused,core.c4[stem],core.best[stem],total,core.cfg['best_weight'])
    vals=core.np.clip(core.heads[core.fold[stem]].predict(core.pool_features(
        pool,per[core.ix['R6']],per[core.ix['R7']],kinds,'TransferExpanded')),.001,1.)
    if not core.np.isfinite(vals).all():raise FloatingPointError('frozen real credit')
    credit=[replace(b,confidence=float(core.np.sqrt(b.confidence*u))) for b,u in zip(pool,vals,strict=True)]
    nms=core.nms(credit,.9)
    final=core.submit(nms,0)
    origin={id(b):i for i,b in enumerate(fused)}
    after_nms={id(b) for b in nms}
    ranks={id(b):i+1 for i,b in enumerate(sorted(credit,key=lambda x:-x.confidence))}
    finalpos={id(b):j+1 for j,b in enumerate(final)}
    if not set(finalpos)<=after_nms<=set(ranks):
        raise RuntimeError('incomparable output object identity after archived NMS/Top100')
    sorted_ingress=sorted((b for b in fused if core.valid_box(b) and b.confidence>core.CUTOFF),
                           key=lambda b:-b.confidence)
    pre200={origin[id(b)] for b in sorted_ingress[:200]}
    admissible={origin[id(b)] for b in sorted_ingress}
    step={}
    for i,(b,c,u,k) in enumerate(zip(pool,credit,vals,kinds,strict=True)):
        if int(k)!=0:continue
        ci=origin[id(b)]
        step[ci]=[i+1,float(u),float(c.confidence),ranks[id(c)],
                  bool(id(c) in after_nms),finalpos.get(id(c),0)]
    return final,step,pre200,admissible


def sparse(fused,groups,step,pre200,admissible,oldgroups):
    oldset=set(oldgroups)
    d=[]
    for i,(b,group) in enumerate(zip(fused,groups,strict=True)):
        source=sorted({k for s,js in group if s==SLOT for k in js})
        if not source:continue
        mature=tuple(t for t in group if t[0]!=SLOT)
        d.append([source,row(b),len(group),'unchanged_mature_members' if mature in oldset else
            'changed_mature_members' if mature else 'new_source_only',step.get(i),
            'scored' if i in step else 'dedup_exact_xywh' if i in pre200 else
            'pre200_displaced' if i in admissible else 'precredit_invalid_or_below_cutoff'])
    return d


def iou_matrix(np,rows,gt):
    if not len(rows) or not len(gt):return np.zeros((len(rows),len(gt)))
    a=np.asarray(rows,dtype=float);b=np.asarray(gt,dtype=float)
    def xy(z):
        return np.c_[z[:,1:3]-z[:,3:5]/2,z[:,1:3]+z[:,3:5]/2]
    x,y=xy(a),xy(b)
    inter=(np.minimum(x[:,None,2:],y[None,:,2:])-np.maximum(x[:,None,:2],y[None,:,:2])).clip(0).prod(2)
    u=(a[:,3]*a[:,4])[:,None]+(b[:,3]*b[:,4])[None,:]-inter
    ans=np.divide(inter,u,out=np.zeros_like(inter),where=u>0)
    return np.where(a[:,0,None]==b[None,:,0],ans,0.)


def observe(counter,np,native,components,reference,gt,total,post_cutoff):
    """Downstream GT attribution: coverage, not score matching or inference."""
    t=np.asarray(THR)[None,:]
    ns=iou_matrix(np,native,gt)
    vs=iou_matrix(np,[d[1] for d in components],gt)
    old=iou_matrix(np,reference,gt)
    covered=(old.max(0)[:,None]>=t) if len(reference) else np.zeros((len(gt),len(THR)),dtype=bool)
    n=(ns.max(0)[:,None]>=t) if len(native) else np.zeros_like(covered)
    flags=defaultdict(lambda:np.zeros_like(covered))
    def mark(k,q):flags[k]|=q
    mark('source_native',n)
    mark('native_same_gt_already_in_baseline_final',n&covered)
    mark('native_cover_not_in_baseline_final',n&~covered)
    for l,(jset,b,count,kind,pos,ingress_cause) in enumerate(components):
        ni=ns[jset].max(0)[:,None]>=t
        ci=vs[l,:,None]>=t
        if count>1:
            mark('same_cluster_average_loss/'+kind,ni&~ci)
            mark('same_cluster_average_rescue/'+kind,ci&~ni)
        mark('source_cluster_geometry',ci)
        mark('precredit_ingress:'+ingress_cause,ci)
        largest_source=max(native[j][5] for j in jset)*APPEND_WEIGHT/total
        state='below_native_singleton' if b[5]<largest_source-1e-12 else (
              'above_native_singleton' if b[5]>largest_source+1e-12 else 'same_as_native_singleton')
        mark('wbf_score_relative_to_singleton:'+state,ci)
        if pos is not None:
            mark('after_shared_pre200_and_duplicate_filter',ci)
            # Stage score value is the head's real rank input, not invented support.
            if pos[2]<=post_cutoff:mark('credit_below_strict_cutoff',ci)
            if not pos[4]:mark('NMS90_suppressed',ci)
            if pos[4] and pos[2]>post_cutoff:mark('after_credit_cutoff_and_NMS90',ci)
            if pos[4] and pos[2]>post_cutoff and not pos[5]:mark('Top100_displaced_after_NMS90',ci)
            if pos[5]:mark('after_Top100',ci)
    stages=['source_cluster_geometry','after_shared_pre200_and_duplicate_filter','after_credit_cutoff_and_NMS90','after_Top100']
    for prev,next_ in zip(stages,stages[1:],strict=False):mark('gt_stage_loss:'+prev+'>'+next_,flags[prev]&~flags[next_]&~covered)
    for k,v in flags.items():
        for j,h in enumerate(THR):counter[(k,str(h))]+=int(v[:,j].sum())
