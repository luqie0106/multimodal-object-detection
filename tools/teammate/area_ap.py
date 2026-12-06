"""Standard COCO-style area-stratified AP with ignore handling (numpy only, no torch).

Differs from the earlier r10_score 'strata' (kept untouched as a custom diagnostic): there, ground truths and predictions were each
filtered by their OWN size before matching, so a prediction of the wrong size could never claim a ground truth of the right size and
cross-bucket matches were impossible. Here, as in COCO: every ground truth of the class stays in the matching; ground truths outside
[lo, hi) are 'ignore'; a detection matched to an ignored GT is ignored; an unmatched detection is ignored when its own area is outside
the range. Matching: per image and class, detections in descending score, best-IoU unmatched GT (non-ignored preferred), threshold
min(t, 1-1e-10); 101-point interpolated precision; IoU .50:.05:.95; classes without non-ignored GT are skipped in the mean.
Boxes are normalized cx,cy,w,h (Box.xywh) and `size[stem]` = (W, H) converts to original pixels. Contest rule: <=100 boxes per image
must already hold for the input.
"""

import numpy as np

THRESHOLDS = np.round(np.arange(0.5, 0.951, 0.05), 2)
RECALL = np.linspace(0, 1, 101)
AREAS = {"all": (0.0, float("inf")), "small": (0.0, 32.0 ** 2), "medium": (32.0 ** 2, 96.0 ** 2), "large": (96.0 ** 2, float("inf"))}


def _xyxy(boxes, w, h):
    a = np.array([b.xywh for b in boxes], float).reshape(-1, 4) * np.array([w, h, w, h])
    return np.column_stack([a[:, 0] - a[:, 2] / 2, a[:, 1] - a[:, 3] / 2, a[:, 0] + a[:, 2] / 2, a[:, 1] + a[:, 3] / 2]), a[:, 2] * a[:, 3]


def _iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    iw = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    union = ((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))[:, None] + ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def _match(dets, gts, ignore, det_area, lo, hi, thr):
    """One image, one class, one IoU threshold. dets sorted by score. Returns (matched, det_ignored)."""
    nd, ng = len(dets), len(gts)
    matched, dig = np.zeros(nd, bool), np.zeros(nd, bool)
    if nd == 0:
        return matched, dig
    order = np.argsort(ignore, kind="stable")  # non-ignored first
    ious = _iou(dets, gts)
    taken = np.zeros(ng, bool)
    for d in range(nd):
        best, m = min(thr, 1 - 1e-10), -1
        for g in order:
            if taken[g]:
                continue
            if m > -1 and not ignore[m] and ignore[g]:
                break
            if ious[d, g] < best:
                continue
            best, m = ious[d, g], g
        if m > -1:
            taken[m], matched[d], dig[d] = True, True, bool(ignore[m])
        else:
            dig[d] = not (lo <= det_area[d] < hi)
    return matched, dig


def evaluate(preds, truth, size, area="all", classes=range(12)):
    """-> dict(mAP50-95, by_iou{'0.50':..}, per_class{c: AP50-95}, n_gt). preds/truth: stem -> list of Box."""
    lo, hi = AREAS[area]
    stems = list(truth)
    per = {c: [] for c in classes}  # class -> list over thresholds of (score, tp, fp) arrays
    npig = {c: 0 for c in classes}
    store = {c: [[] for _ in THRESHOLDS] for c in classes}
    for s in stems:
        w, h = size[s]
        pb = sorted(preds.get(s, []), key=lambda b: -b.confidence)[:100]
        gb = list(truth[s])
        for c in classes:
            p = [b for b in pb if b.category == c]
            g = [b for b in gb if b.category == c]
            if not p and not g:
                continue
            dxy, dar = _xyxy(p, w, h) if p else (np.zeros((0, 4)), np.zeros(0))
            gxy, gar = _xyxy(g, w, h) if g else (np.zeros((0, 4)), np.zeros(0))
            ign = ~((gar >= lo) & (gar < hi))
            npig[c] += int((~ign).sum())
            sc = np.array([b.confidence for b in p])
            for k, t in enumerate(THRESHOLDS):
                m, di = _match(dxy, gxy, ign, dar, lo, hi, t)
                keep = ~di
                store[c][k].append((sc[keep], m[keep]))
    by_iou = {f"{t:.2f}": [] for t in THRESHOLDS}
    per_class = {}
    for c in classes:
        if npig[c] == 0:
            continue
        aps = []
        for k, t in enumerate(THRESHOLDS):
            parts = store[c][k]
            if parts:
                sc = np.concatenate([x[0] for x in parts])
                tp = np.concatenate([x[1] for x in parts])
            else:
                sc, tp = np.zeros(0), np.zeros(0, bool)
            o = np.argsort(-sc, kind="stable")
            tpc, fpc = np.cumsum(tp[o]), np.cumsum(~tp[o])
            rec = tpc / npig[c]
            pre = tpc / np.maximum(tpc + fpc, np.finfo(float).eps)
            for i in range(len(pre) - 1, 0, -1):
                pre[i - 1] = max(pre[i - 1], pre[i])
            idx = np.searchsorted(rec, RECALL, side="left")
            q = np.zeros(len(RECALL))
            valid = idx < len(pre)
            q[valid] = pre[idx[valid]]
            ap = float(q.mean())
            aps.append(ap)
            by_iou[f"{t:.2f}"].append(ap)
        per_class[c] = float(np.mean(aps))
    by = {k: (float(np.mean(v)) if v else float("nan")) for k, v in by_iou.items()}
    return {"mAP50-95": float(np.mean(list(per_class.values()))) if per_class else float("nan"), "by_iou": by, "per_class": per_class,
            "n_gt": int(sum(npig.values()))}
