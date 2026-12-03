"""Full-coordinate anchor union with V16 complementary detections, no fitting.

Full native proposals undergo class NMS70 once. V16 boxes associated with a
Full anchor at same-class IoU >= .50 are represented by the Full coordinates
and native confidence, never averaged. Unassociated V16 final boxes enter at
half their original RealCredit score; no calibration is fitted. The complete
union is filtered by the standard cutoff and top100. All Full boxes remain
unmodified until this final shared cap.
"""
from e05_competition_eval import Box
from postproc_eval import submit
from r9_cpu.d2_rt_duplicates_lib import nms
from r9_cpu.util import same_class_iou


def anchor_union(native, v16, *, details=False):
    anchors = nms(native, .7)
    overlaps = same_class_iou(anchors, v16)
    extra = [Box(b.category, b.xywh, b.confidence * .5) for i, b in enumerate(v16)
             if not anchors or overlaps[i].max() < .5]
    result = submit([*anchors, *extra], 0)
    if not details:
        return result
    return result, dict(anchors=len(anchors), complementary=len(extra),
                       final_full=sum(b in anchors for b in result),
                       final_complementary=sum(b in extra for b in result))
