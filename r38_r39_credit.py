"""Portable frozen R31/R32 RealCredit inference; no head fitting or OS setup.

Numerical expressions are retained from r31_astra.context/credit and
r32_astra.pretop/features/rerank. Legacy source-pinned scripts stay untouched.
"""
import numpy as np

from e05_competition_eval import Box, valid_box
from postproc_eval import CUTOFF, submit
from r9_cpu.util import arr, iou_matrix

TS = (.5, .75, .9, .95)


def context(rows):
    c, x, s = arr(rows)
    m = iou_matrix(x, x) * (c[:, None] == c[None, :])
    prev = np.tril(m, -1)
    rival = prev.argmax(1)
    ov = prev.max(1)
    wh = x[:, 2:] - x[:, :2]
    return np.column_stack([s, np.arange(len(s)) / 100, np.log(wh), ov,
                            np.where(ov > 0, s[rival], 0),
                            (prev >= .5).sum(1), (m >= .5).sum(1) - 1])


def credit(rows, native):
    c, x, _ = arr(rows)
    k, z, p = arr(native)
    m = iou_matrix(x, z) * (c[:, None] == k[None, :])
    out = np.zeros((len(rows), len(TS) * 3))
    for j, t in enumerate(TS):
        a = np.where(m >= t, m * p, 0)
        rem = a.copy()
        for i in range(len(rows)):
            if len(p) == 0:
                break
            b = rem[i].argmax()
            fresh, total = rem[i, b], a[i].max()
            out[i, 3*j:3*j+3] = [total, fresh, total - fresh]
            if fresh:
                rem[i+1:, b] = 0
    return out


def features(rows, r6, r7):
    if not rows:
        return np.empty((0, 32), np.float32)
    return np.column_stack([context(rows), credit(rows, r6), credit(rows, r7)]).astype('float32')


def credited(fused, r6, r7, head):
    rows = sorted((b for b in fused if b.confidence > CUTOFF and valid_box(b)),
                  key=lambda b: -b.confidence)[:200]
    if not rows:
        return []
    utility = head.predict(features(rows, r6, r7))
    if not np.isfinite(utility).all():
        raise ValueError('Nonfinite RealCredit prediction')
    return submit([Box(b.category, b.xywh, float(np.sqrt(b.confidence * np.clip(u, .001, 1))))
                   for b, u in zip(rows, utility)], 0)


def add_parent(per, weights, r6, r7, native, head):
    """Frozen production image interface: existing post-NMS streams + raw new parent.

    Caller selects the approved production baseline and full deployment head;
    H600 evaluation uses the original image's OOF head instead. Native rows
    pass through class-NMS70 once. No image reads, labels, fitting or sorting
    of the input cache occur here.
    """
    from postproc_eval import fuse
    from r9_cpu.d2_rt_duplicates_lib import nms
    return credited(fuse([*per, nms(native, .7)], .75, [*weights, 4]), r6, r7, head)
