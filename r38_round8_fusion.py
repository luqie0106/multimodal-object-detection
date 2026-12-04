"""Frozen V20 additions using the original WBF/RealCredit production contract.

The caller supplies the complete ordered V20 post-NMS streams, the original
R6/R7 witnesses, and the deployment head (OOF head for H600 diagnostics).
No detector forward, head fitting, checkpoint selection or candidate I/O here.
"""
from postproc_eval import fuse
from r38_r39_credit import credited
from r9_cpu.d2_rt_duplicates_lib import nms


def predict(per, base_weights, native, additions, r6, r7, head):
    if len(per) != 20 or len(base_weights) != 20 or sum(base_weights) != 24.5:
        raise ValueError('Expected complete ordered V20 post-NMS streams')
    if not additions or set(additions)-{'C3','Best','Final'} or any(w<=0 for w in additions.values()):
        raise ValueError('Expected explicit positive frozen additions')
    members = [*per, *(nms(native[name], .7) for name in additions)]
    weights = [*base_weights, *additions.values()]
    return credited(fuse(members, .75, weights), r6, r7, head)
