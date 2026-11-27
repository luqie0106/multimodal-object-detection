import numpy as np
from r9_cpu.util import iou_matrix


def nms(rows, thr):
    """Class-aware greedy NMS (suppress IoU > thr), vectorised."""
    out = []
    for c in {b.category for b in rows}:
        cand = sorted((b for b in rows if b.category == c), key=lambda b: -b.confidence)
        xy = np.array([b.xyxy for b in cand])
        m = iou_matrix(xy, xy)
        alive = np.ones(len(cand), bool)
        for i in range(len(cand)):
            if alive[i]:
                alive[i + 1:] &= ~(m[i, i + 1:] > thr)
                out.append(cand[i])
    return out
