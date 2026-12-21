"""NumPy reference kernels only. No I/O, model loading, optimizer or production actions."""
import numpy as np


def corner_proposals(tl, br, width, height, limit=64):
    """Input rows (x,y,center_x,center_y,probability), resized unpadded pixels.
    Return matched-length TL-only and TL+BR proposals and BR use flags.
    Both arms keep the same TL order. BR reuse is allowed for shared box corners.
    """
    a, b = [np.asarray(r, dtype=np.float32).reshape(-1, 5) for r in (tl, br)]
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("non-finite corner prediction")
    size = np.array([width, height], dtype=np.float32)
    a = a[np.argsort(-a[:, 4], kind="stable")]
    end = np.clip(2 * a[:, 2:4] - a[:, :2], 0, size)
    valid = (a[:, :2] >= 0).all(1) & (end - a[:, :2] >= 1).all(1)
    direct = np.column_stack((a[:, :2], end))[valid][:limit]
    paired = direct.copy()
    flags = np.zeros(len(paired), dtype=bool)
    b = b[(b[:, :2] <= size).all(1) & (b[:, 4] > 0)]
    if not len(b) or not len(direct):
        return direct, paired, flags
    start = direct[:, None, :2]
    wh = b[None, :, :2] - start
    middle = start + wh * 0.5
    # Both predicted centers should agree with the pair midpoint in box units.
    err = (np.abs(a[valid][:limit, None, 2:4] - middle) +
           np.abs(b[None, :, 2:4] - middle)) / np.maximum(wh, 4)
    distance = err.sum(axis=-1)
    ok = (wh >= 1).all(-1) & (distance <= 0.5)
    j = np.argmax(np.where(ok, b[None, :, 4] * np.exp(-4 * distance), -1), axis=1)
    flags = ok.any(axis=1)
    paired[flags, 2:] = b[j[flags], :2]
    return direct, paired, flags


def depth_pairs(raw, flip=False):
    """Training only. Return row-major indices i,j and signs of z_i-z_j, real & shifted.
    Input must be a single-channel uint16 array before resize. Treat zero as missing.
    Each of 64x64 cells gets 25 samples at subcell centers from the same field of view.
    """
    z = np.asarray(raw)
    if z.ndim != 2 or z.dtype != np.uint16:
        raise ValueError("expected raw single-channel uint16 PNG samples")
    if flip:
        z = z[:, ::-1]
    h, w = z.shape
    t = (np.arange(320) + .5) / 320
    v = z[np.ix_((h*t).astype(int), (w*t).astype(int))]
    v = v.reshape(64, 5, 64, 5).transpose(0, 2, 1, 3).reshape(4096, 25)
    n = (v > 0).sum(1)
    # Lower median of nonzero samples. Invalid rows are explicitly masked below.
    m = np.sort(v, axis=1)[np.arange(4096), 24 - n // 2].astype(np.float32)
    m[n < 13] = 0
    g = np.arange(4096).reshape(64, 64)
    # Horizontal pairs reduce the value of a simple vertical position cue.
    # No pair may cross the wrap seam in the shifted view.
    i = np.concatenate([g[:, np.r_[0:32-d, 32:64-d]].ravel() for d in (2, 6)])
    j = i + np.repeat([2, 6], [64 * 60, 64 * 52])
    both = np.stack([m, np.roll(m.reshape(64, 64), 32, axis=1).ravel()])
    x, y = both[:, i], both[:, j]
    keep = ((np.minimum(x, y) > 0) & (np.maximum(x, y) > 1.05 * np.minimum(x, y))).all(0)
    signs = np.sign(x[:, keep] - y[:, keep]).astype(np.int8)
    return i[keep], j[keep], signs[0], signs[1]


def background_swap(rgb, boxes, seed, cross):
    """Two RGB images after synchronized flip/resize, before normalization.
    boxes: two arrays of continuous xyxy in the same 1024 frame. Caller skips
    same-scene pairs. All edits exchange whole, unannotated tiles, never labels.
    """
    src = np.asarray(rgb)
    if src.shape != (2, 1024, 1024, 3) or len(boxes) != 2:
        raise ValueError("expected an H2 image pair and two box lists")
    out = src.copy()
    safe = np.ones((8, 8), dtype=bool)
    y, x = np.indices(safe.shape) * 128
    for rows in boxes:
        for x1, y1, x2, y2 in np.asarray(rows).reshape(-1, 4):
            if not (0 <= x1 < x2 <= 1024 and 0 <= y1 < y2 <= 1024):
                raise ValueError("box is outside the resized image")
            safe &= ~((x < x2 + 16) & (x + 128 > x1 - 16) &
                      (y < y2 + 16) & (y + 128 > y1 - 16))
    rng = np.random.default_rng(seed)
    exchanges = []
    for row in range(8):
        cols = rng.permutation(np.flatnonzero(safe[row]))
        exchanges.extend((row, a, b) for a, b in zip(cols[::2], cols[1::2]))
    rng.shuffle(exchanges)
    for row, a, b in exchanges[:8]:
        r = slice(row * 128, (row + 1) * 128)
        u, v = slice(a * 128, (a + 1) * 128), slice(b * 128, (b + 1) * 128)
        donor = src[::-1] if cross else src
        out[:, r, u] = donor[:, r, v]
        out[:, r, v] = donor[:, r, u]
    return out, min(len(exchanges), 8) * 2


def corner_targets(boxes, width, height, stride=4):
    """Class-agnostic TL and BR heatmaps, offsets, log center distances, masks.
    Input is continuous, clipped xyxy in resized unpadded pixels.
    TL uses floor and BR ceil-1 so a boundary point exactly at width stays in range.
    """
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    if not (np.isfinite(boxes).all() and (boxes[:, :2] >= 0).all()
            and (boxes[:, 2:] <= [width, height]).all()
            and (boxes[:, 2:] > boxes[:, :2]).all()):
        raise ValueError("expected non-empty boxes in the image")
    shape = (2, (height + stride - 1) // stride, (width + stride - 1) // stride)
    heat = np.zeros(shape, np.float32)
    reg = np.zeros(shape + (4,), np.float32)
    count = np.zeros(shape, np.int32)
    for row in boxes / stride:
        dist = np.log1p((row[2:] - row[:2]) * .5)
        for side, point in enumerate((row[:2], row[2:])):
            x, y = (np.floor(point) if side == 0 else np.ceil(point) - 1).astype(int)
            count[side, y, x] += 1
            reg[side, y, x] = [*(point - [x, y]), *dist]
            ys, xs = slice(max(0, y-2), y+3), slice(max(0, x-2), x+3)
            patch = heat[side, ys, xs]
            yy, xx = np.indices(patch.shape)
            g = np.exp(-.5 * ((xx + xs.start - x)**2 + (yy + ys.start - y)**2))
            np.maximum(patch, g, out=patch)
    reg[count != 1] = 0
    return heat, reg, count == 1
