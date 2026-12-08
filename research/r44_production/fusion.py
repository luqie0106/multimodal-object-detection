"""Label-free expanded-pool inference shared by adaptation and production."""
import numpy as np
from e05_competition_eval import Box,valid_box
from postproc_eval import CUTOFF,fuse,submit
from r38_r39_credit import features
from r9_cpu.d2_rt_duplicates_lib import nms


def make_pool(fused,c4_nms90,best_nms70,total_weight,best_weight):
    records=[(b,0) for b in sorted((b for b in fused if valid_box(b) and b.confidence>CUTOFF),key=lambda b:-b.confidence)[:200]]
    for kind,bank,weight in ((1,c4_nms90,4),(2,best_nms70,best_weight)):
        for b in bank:
            if valid_box(b) and b.confidence>CUTOFF:records.append((Box(b.category,b.xywh,b.confidence*weight/total_weight),kind))
    records.sort(key=lambda p:-p[0].confidence)
    rows=[];kinds=[];seen=set()
    for b,k in records:
        key=(b.category,b.xywh)
        if key not in seen:seen.add(key);rows.append(b);kinds.append(k)
    return rows,np.asarray(kinds,dtype=np.int64)


def pool_features(rows,r6,r7,kinds,method='ExpandedContext'):
    base=features(rows,r6,r7)
    if method=='TransferExpanded':return base
    if method!='ExpandedContext':raise ValueError('Unknown mechanism')
    return np.column_stack([base,np.eye(3,dtype='float32')[kinds]]).astype('float32')


def rerank_pool(rows,r6,r7,kinds,head,method):
    if not rows:return []
    expected=32 if method=='TransferExpanded' else 35
    if head.n_features_in_!=expected:raise ValueError('Head input contract mismatch')
    x=pool_features(rows,r6,r7,kinds,method);u=head.predict(x)
    if not np.isfinite(u).all():raise ValueError('Nonfinite utility')
    ranked=[Box(b.category,b.xywh,float(np.sqrt(b.confidence*np.clip(v,.001,1)))) for b,v in zip(rows,u)]
    return submit(nms(ranked,.9),0)


def predict_r44(per,weights,native,case,head):
    """per is the immutable20-source V20 baseline including Full at slot19."""
    assert len(per)==len(weights)==20
    pp=list(per);ww=list(weights)
    for name,w in case['additions'].items():pp.append(nms(native[name],case['c4_nms'] if name=='C4' else .7));ww.append(w)
    assert len(pp)==case['streams'] and abs(sum(ww)-case['total_weight'])<1e-10
    fused=fuse(pp,.75,ww)
    rows,kinds=make_pool(fused,nms(native['C4'],.9),nms(native['Best'],.7),sum(ww),case['best_weight'])
    return rerank_pool(rows,per[16],per[17],kinds,head,case['method'])
