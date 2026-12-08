"""WBF with cluster tracing. Clustering reuses ensemble_boxes' own matcher, so cluster membership equals the
frozen F1 pipeline's; only the post-clustering geometry/score formulas are exposed for decomposition."""
import numpy as np
from ensemble_boxes.ensemble_boxes_wbf import find_matching_box_fast, prefilter_boxes

from e05_competition_eval import Box
from e06_inference_eval import PRIMARY


def trace(per_model, weights, iou_thr=0.75):
    """Return clusters: list of dict(label, rows[(model, score, x1,y1,x2,y2)]). Same loop as weighted_boxes_fusion
    (conf_type='avg', allows_overflow=False, skip_box_thr=PRIMARY)."""
    boxes, scores, labels = ([[f(b) for b in model] for model in per_model] for f in (
        lambda b: [min(max(v, 0.0), 1.0) for v in b.xyxy], lambda b: b.confidence, lambda b: b.category))
    weights = np.array(weights, float)
    filtered = prefilter_boxes(boxes, scores, labels, weights, float(PRIMARY))
    clusters = []
    for label, arr in filtered.items():
        new, wb = [], np.empty((0, 8))
        for j in range(len(arr)):
            idx, _ = find_matching_box_fast(wb, arr[j], iou_thr)
            if idx != -1:
                new[idx].append(arr[j])
                members = np.array(new[idx])
                s = members[:, 1]
                box = np.zeros(8, np.float32)
                box[4:] = (s[:, None] * members[:, 4:]).sum(0) / s.sum()
                box[0], box[1], box[2] = label, s.sum() / len(s), members[:, 2].sum()
                wb[idx] = box
            else:
                new.append([arr[j].copy()])
                wb = np.vstack((wb, arr[j].copy()))
        clusters += [{"label": int(label), "rows": np.array(m)} for m in new]
    return clusters, weights


def cluster_score(rows, weights):
    """F1 confidence: sum(w*s)/n * min(M,n)/sum(w)."""
    n = len(rows)
    return float(rows[:, 1].sum() / n * min(len(weights), n) / weights.sum())


def cluster_geometry(rows, which="all"):
    """Score*weight-weighted mean of member coordinates (WBF default) over a member subset."""
    s = rows[:, 1]
    return (s[:, None] * rows[:, 4:]).sum(0) / s.sum()


def to_box(label, xyxy, conf):
    x1, y1, x2, y2 = xyxy
    return Box(int(label), ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1), min(float(conf), 1.0))
