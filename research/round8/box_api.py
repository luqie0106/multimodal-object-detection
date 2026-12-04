"""Reusable candidate-only geometry API. No detector or training imports.

trace is retained verbatim from research/r35_astra/run.py and checked against
existing frozen outputs by the runner. Cluster rows use source index in column3.
"""
import numpy as np
import ensemble_boxes.ensemble_boxes_wbf as W
from e05_competition_eval import Box, valid_box
from postproc_eval import CUTOFF
from r9_cpu.util import same_class_iou, iou_matrix

def trace(per, weights):
    """Same prefilter, greedy cluster updates and operation order as frozen WBF.

    Retain actual membership (source ID in column 3), not final-box neighbors.
    Validated against unmodified fuse on every image below.
    """
    weights = np.array(weights)
    filtered = W.prefilter_boxes(
        [[list(np.clip(b.xyxy, 0, 1)) for b in rows] for rows in per],
        [[b.confidence for b in rows] for rows in per],
        [[b.category for b in rows] for rows in per], weights, .001)
    allrows, members = [], []
    for rows in filtered.values():
        clusters, weighted = [], np.empty((0, 8))
        for row in rows:
            ix, _ = W.find_matching_box_fast(weighted, row, .75)
            if ix < 0:
                clusters.append([row.copy()])
                weighted = np.vstack((weighted, row.copy()))
            else:
                clusters[ix].append(row)
                weighted[ix] = W.get_weighted_box(clusters[ix], 'avg')
        for j, cluster in enumerate(clusters):
            weighted[j, 1] = weighted[j, 1] * min(len(weights), len(cluster)) / weights.sum()
        allrows.extend(weighted)
        members.extend(clusters)
    allrows = np.array(allrows)
    if not len(allrows):
        return [], []
    order = allrows[:, 1].argsort()[::-1]
    output = []
    for r in allrows[order]:
        x1, y1, x2, y2 = r[4:]
        output.append(Box(int(r[0]), ((x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1), min(float(r[1]), 1.)))
    return output, [members[j] for j in order]


def quality(gt, rows):
    return same_class_iou(gt, rows).max(0) if rows else np.zeros(len(gt))


def pretop(rows):
    return sorted((b for b in rows if valid_box(b) and b.confidence>CUTOFF),key=lambda b:-b.confidence)[:200]


def greedy(matrix,threshold):
    used=np.zeros(matrix.shape[1],bool); assignment=np.full(len(matrix),-1,int)
    for i in range(len(matrix)):
        eligible=np.where(used,-1,matrix[i])
        if len(eligible) and eligible.max()>=threshold:
            j=int(eligible.argmax());assignment[i]=j;used[j]=True
    return assignment
