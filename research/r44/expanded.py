"""GT-free R44 expanded-pool fusion. Caller supplies frozen source banks/head.

No fitting, image access or label imports. For evaluated CB-V16-C4 use total
weight32.5 and that image's scene-OOF head. A production caller must supply the
appropriate full deployment head and a separately frozen production recipe.
"""
import numpy as np
from e05_competition_eval import Box, valid_box
from postproc_eval import CUTOFF, submit
from r38_r39_credit import features
from r9_cpu.d2_rt_duplicates_lib import nms


def expanded_pool(fused, c4_nms90, best_nms70, total_weight):
    records=[(b,0) for b in sorted((b for b in fused if valid_box(b) and b.confidence>CUTOFF),key=lambda b:-b.confidence)[:200]]
    for kind,bank in ((1,c4_nms90),(2,best_nms70)):
        for b in bank:
            if b.confidence>CUTOFF and valid_box(b):
                records.append((Box(b.category,b.xywh,b.confidence*4/total_weight),kind))
    records.sort(key=lambda p:-p[0].confidence)
    seen=set();rows=[];kinds=[]
    for b,kind in records:
        key=(b.category,b.xywh)
        if key not in seen:seen.add(key);rows.append(b);kinds.append(kind)
    return rows,np.asarray(kinds)


def score_expanded_pool(rows,r6,r7,head):
    if not rows:return []
    utility=head.predict(features(rows,r6,r7))
    if not np.isfinite(utility).all():raise ValueError('Nonfinite expanded-pool utility')
    ranked=[Box(b.category,b.xywh,float(np.sqrt(b.confidence*np.clip(u,.001,1)))) for b,u in zip(rows,utility)]
    return submit(nms(ranked,.9),0)


def transfer_expanded(fused,c4_raw,best_raw,r6,r7,head,total_weight):
    """Extend frozen WBF pre200 with strict native alternatives, then select100."""
    rows,_=expanded_pool(fused,nms(c4_raw,.9),nms(best_raw,.7),total_weight)
    return score_expanded_pool(rows,r6,r7,head)
