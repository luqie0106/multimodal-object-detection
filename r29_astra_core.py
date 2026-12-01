"""R29 geometry and GT-free view selection. No torch, detector, or label loading."""
import math
import numpy as np
from PIL import Image
from e05_competition_eval import Box
from r9_cpu.util import iou_matrix


def windows(size, cfg):
    w, h = map(int, size)
    cw, ch = math.ceil(w * cfg['crop_fraction']), math.ceil(h * cfg['crop_fraction'])
    return [[x, y, x + cw, y + ch] for y in (0, h-ch) for x in (0, w-cw)]


def restore(xy, window, size):
    """Crop-original pixel xyxy -> full-image normalized xyxy, no letterbox."""
    offset = np.asarray(window)[[0, 1, 0, 1]]
    return (np.asarray(xy, float) + offset) / np.tile(size, 2)


def rejection(xy, window, size, cfg):
    x, y, x2, y2 = window
    w, h = x2-x, y2-y
    a, b, c, d = map(float, xy)
    if not np.isfinite(xy).all() or c <= a or d <= b:
        return 'invalid'
    if a < 0 or b < 0 or c > w or d > h:
        return 'outside'
    gx, gy = np.array([w, h]) * cfg['edge_guard_input_px'] / cfg['input_size']
    if (x > 0 and a <= gx) or (y > 0 and b <= gy) or (x2 < size[0] and c >= w-gx) or (y2 < size[1] and d >= h-gy):
        return 'artificial_edge'
    if (c-a)/w > cfg['max_box_fraction'] or (d-b)/h > cfg['max_box_fraction']:
        return 'large_extent'
    return None


def accepted(xy, window, size, cfg):
    return rejection(xy, window, size, cfg) is None


def box(category, xy, score):
    a, b, c, d = np.clip(xy, 0, 1)
    if not np.isfinite([a,b,c,d,score]).all() or c <= a or d <= b or not 0 <= score <= 1:
        return None
    return Box(int(category), ((a+c)/2, (b+d)/2, c-a, d-b), float(score))


def nms(rows, threshold):
    """Stable class-aware hard NMS; keeps original coordinates and scores."""
    keep = []
    for c in sorted({b.category for b in rows}):
        ordered = sorted([b for b in rows if b.category == c], key=lambda b: -b.confidence)
        xy = np.asarray([b.xyxy for b in ordered]).reshape(-1,4)
        active = list(range(len(ordered)))
        while active:
            i, *rest = active
            keep.append(ordered[i])
            if not rest:
                break
            q = iou_matrix(xy[i:i+1], xy[rest])[0]
            active = [j for j, v in zip(rest, q) if v <= threshold]
    return sorted(keep, key=lambda b: -b.confidence)


def select_views(image, candidates, cfg):
    """Two deterministic views. Second lane uses pixels, never candidate scores/GT."""
    size = image.size
    ws = windows(size, cfg)
    demand = np.zeros(4)
    detail = []
    for i, win in enumerate(ws):
        x,y,x2,y2 = win
        for b in candidates:
            side = np.sqrt(b.xywh[2]*b.xywh[3]) * cfg['input_size']
            if b.confidence < cfg['guide_score'] or side >= cfg['guide_effective_side']:
                continue
            cx,cy = np.asarray(b.xywh[:2])*size
            if x <= cx < x2 and y <= cy < y2:
                # Context preference avoids anchoring on the artificial boundary.
                central = min(cx-x, x2-cx)/(x2-x) * min(cy-y, y2-cy)/(y2-y) * 16
                demand[i] += b.confidence * central
        grey = np.asarray(image.crop(win).convert('L').resize((128,72), Image.Resampling.BILINEAR), float) / 255
        detail.append(float(np.abs(np.diff(grey,axis=0)).mean() + np.abs(np.diff(grey,axis=1)).mean()))
    first = int(np.argmax(demand)) if demand.max() > 0 else int(np.argmax(detail))
    second = min([i for i in range(4) if i != first], key=lambda i: (-detail[i],i))
    candidate_only = sorted(range(4), key=lambda i: (-demand[i], i))[:2]
    return dict(selected=[first,second], candidate_only=candidate_only,
                demand=demand.tolist(), rgb_detail=detail)


def best_quality(rows, truth):
    q = np.zeros(len(truth))
    nearest = [None] * len(truth)
    for c in {b.category for b in truth}:
        gi = [i for i,b in enumerate(truth) if b.category == c]
        rr = [b for b in rows if b.category == c]
        if not rr:
            continue
        mat = iou_matrix(np.asarray([b.xyxy for b in rr]), np.asarray([truth[i].xyxy for i in gi]))
        for j,i in enumerate(gi):
            k = int(mat[:,j].argmax()); q[i] = mat[k,j]; nearest[i] = rr[k]
    return q, nearest
