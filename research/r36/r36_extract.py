"""R36 E1 extraction: raw uint16 depth vs its high byte on Train2000 GT boxes.

CPU only (no torch). Reads datasets/Train2000/{visible,infrared,depth,labels}; writes chunked npz.
Per image it records depth-format statistics (noise level vs the 256-unit high-byte step, saturation, valid
fraction). Per GT box it records core statistics. For every GT and K jittered boxes (IoU .5-.95) it records
ring boundary evidence for several depth representations and for RGB / IR:
  raw   16-bit log-depth            hi8   current loader value (>>8), bin-centre reconstruction
  shuf  raw with low byte permuted  roll  raw depth spatially rolled (alignment destroyed)
  mask  validity mask only          rgb/ir  grey gradient / intensity step
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(2)
cv2.ocl.setUseOpenCL(False)

REPS = ['raw', 'hi8', 'shuf', 'roll', 'mask', 'rgb', 'ir']
METRICS = ['edge', 'cov', 'step', 'cov_in', 'cov_out']
CORE = ['vfrac', 'med_raw', 'med_hi', 'std_raw', 'std_hi', 'uniq_raw', 'uniq_hi', 'iqr_raw',
        'rgb_mean', 'rgb_std', 'ir_mean', 'ir_std']
K_JIT = 8
SAT = 19999


def read_boxes(path, W, H):
    out = []
    if path.is_file():
        for line in path.read_text().splitlines():
            t = line.split()
            if len(t) < 5:
                continue
            c = int(float(t[0]))
            cx, cy, w, h = (float(v) for v in t[1:5])
            x0 = int(np.floor(np.clip((cx - w / 2) * W, 0, W)))
            y0 = int(np.floor(np.clip((cy - h / 2) * H, 0, H)))
            x1 = int(np.ceil(np.clip((cx + w / 2) * W, 0, W)))
            y1 = int(np.ceil(np.clip((cy + h / 2) * H, 0, H)))
            if x1 - x0 >= 2 and y1 - y0 >= 2:
                out.append((c, x0, y0, x1, y1))
    return out


def iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def jitters(rng, box, W, H, k):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    out, tries = [], 0
    while len(out) < k and tries < 200:
        tries += 1
        s = rng.uniform(0.05, 0.4)
        ncx, ncy = cx + rng.normal() * s * w, cy + rng.normal() * s * h
        nw, nh = w * np.exp(rng.normal() * s * 0.7), h * np.exp(rng.normal() * s * 0.7)
        b = [int(round(v)) for v in (ncx - nw / 2, ncy - nh / 2, ncx + nw / 2, ncy + nh / 2)]
        b = [min(max(b[0], 0), W), min(max(b[1], 0), H), min(max(b[2], 0), W), min(max(b[3], 0), H)]
        if b[2] - b[0] < 2 or b[3] - b[1] < 2:
            continue
        v = iou(box, b)
        if 0.5 <= v < 0.95:
            out.append((b, v))
    return out


def grad_mag(L, V):
    """Central-difference gradient magnitude and the mask of pixels where it is defined."""
    gx = np.zeros_like(L)
    gy = np.zeros_like(L)
    gx[:, 1:-1] = L[:, 2:] - L[:, :-2]
    gy[1:-1, :] = L[2:, :] - L[:-2, :]
    P = np.zeros_like(L)
    if V is None:
        P[1:-1, 1:-1] = 1.0
    else:
        Vf = V.astype(np.float32)
        P[1:-1, 1:-1] = Vf[1:-1, 2:] * Vf[1:-1, :-2] * Vf[2:, 1:-1] * Vf[:-2, 1:-1]
    return (np.abs(gx) + np.abs(gy)) * 0.5 * P, P


def integ(a):
    return cv2.integral(a, sdepth=cv2.CV_64F)


def rs(I, r):
    return I[r[:, 3], r[:, 2]] - I[r[:, 1], r[:, 2]] - I[r[:, 3], r[:, 0]] + I[r[:, 1], r[:, 0]]


def area(r):
    return (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])


def regions(boxes, W, H):
    w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    bw = np.clip(np.round(0.15 * np.minimum(w, h)), 2, 24).astype(int)
    E = np.stack([np.maximum(boxes[:, 0] - bw, 0), np.maximum(boxes[:, 1] - bw, 0),
                  np.minimum(boxes[:, 2] + bw, W), np.minimum(boxes[:, 3] + bw, H)], 1)
    ok = (w > 2 * bw) & (h > 2 * bw)
    S = np.where(ok[:, None], np.stack([boxes[:, 0] + bw, boxes[:, 1] + bw, boxes[:, 2] - bw, boxes[:, 3] - bw], 1), 0)
    return E, boxes, S


def metrics(IG, IPg, IL, IV, E, B, S):
    ringP = rs(IPg, E) - rs(IPg, S)
    ringA = area(E) - area(S)
    edge = (rs(IG, E) - rs(IG, S)) / np.maximum(ringP, 1)
    inV, outV = rs(IV, B) - rs(IV, S), rs(IV, E) - rs(IV, B)
    inA, outA = area(B) - area(S), area(E) - area(B)
    mi = (rs(IL, B) - rs(IL, S)) / np.maximum(inV, 1)
    mo = (rs(IL, E) - rs(IL, B)) / np.maximum(outV, 1)
    return np.stack([edge, ringP / np.maximum(ringA, 1), np.abs(mi - mo),
                     inV / np.maximum(inA, 1), outV / np.maximum(outA, 1)], 1).astype(np.float32)


def depth_rep(d16, rep, rng):
    H, W = d16.shape
    V = d16 > 0
    if rep == 'raw':
        d = d16
    elif rep == 'hi8':
        h = d16 >> 8
        V = h > 0
        L = np.where(V, np.log(h.astype(np.float32) * 256 + 128), 0).astype(np.float32)
        return L, V
    elif rep == 'shuf':
        low = (d16 & 255)[V]
        rng.shuffle(low)
        d = (d16 & 0xFF00).copy()
        d[V] = d[V] + low
    elif rep == 'roll':
        d = np.roll(d16, (H // 3 + int(rng.integers(0, max(H // 5, 1))), W // 3 + int(rng.integers(0, max(W // 5, 1)))), (0, 1))
        V = d > 0
    else:
        raise ValueError(rep)
    return np.where(V, np.log(np.maximum(d, 1).astype(np.float32)), 0).astype(np.float32), V


def noise_stats(d16):
    V = d16 > 0
    bc = np.bincount(d16[V].ravel(), minlength=65536) if V.any() else np.zeros(65536, np.int64)
    n = max(int(bc.sum()), 1)
    med = cv2.medianBlur(d16, 3)
    Ve = cv2.erode(V.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    r = np.abs(d16.astype(np.int32) - med.astype(np.int32))[Ve]
    dv = d16[Ve]
    keep = r < 1500
    out = [V.mean(), float(d16.max()), (bc > 0).sum(), bc[0::2].sum() / n, bc[SAT] / n if len(bc) > SAT else 0.0,
           float(np.median(r[keep])) if keep.any() else np.nan, float((r[keep] == 0).mean()) if keep.any() else np.nan]
    for lo, hi in ((0, 4000), (4000, 10000), (10000, 65536)):
        m = keep & (dv >= lo) & (dv < hi)
        out += [float(np.median(r[m])) if m.sum() > 50 else np.nan, float(m.sum())]
    low = np.bincount(((np.arange(65536) & 255) // 16)[np.nonzero(bc)[0]], weights=bc[bc > 0], minlength=16) / n
    return np.array(out + list(low), np.float64)


IMG_FIELDS = (['valid_frac', 'max', 'unique', 'even_frac', 'sat_frac', 'res_med', 'res_zero',
               'res_med_lt4k', 'n_lt4k', 'res_med_4_10k', 'n_4_10k', 'res_med_gt10k', 'n_gt10k'] + [f'low16_{i}' for i in range(16)])


def core_feats(d16, gray, ir, b):
    x0, y0, x1, y1 = b
    mx, my = int(0.2 * (x1 - x0)), int(0.2 * (y1 - y0))
    cx0, cx1, cy0, cy1 = x0 + mx, max(x1 - mx, x0 + mx + 1), y0 + my, max(y1 - my, y0 + my + 1)
    dc = d16[cy0:cy1, cx0:cx1]
    v = dc[dc > 0]
    f = [v.size / max(dc.size, 1)]
    if v.size:
        lr = np.log(v.astype(np.float32))
        h = (v >> 8)[(v >> 8) > 0]
        lh = np.log(h.astype(np.float32) * 256 + 128) if h.size else np.array([np.nan], np.float32)
        f += [np.median(lr), np.median(lh), lr.std(), lh.std(), len(np.unique(v)), len(np.unique(h)),
              np.percentile(lr, 75) - np.percentile(lr, 25)]
    else:
        f += [np.nan] * 7
    g, i = gray[cy0:cy1, cx0:cx1], ir[cy0:cy1, cx0:cx1]
    return f + [g.mean(), g.std(), i.mean(), i.std()]


def process(name, root, seed):
    rgb = cv2.imread(str(root / 'visible' / name), cv2.IMREAD_COLOR)
    irm = cv2.imread(str(root / 'infrared' / name), cv2.IMREAD_GRAYSCALE)
    dep = cv2.imread(str(root / 'depth' / name), cv2.IMREAD_UNCHANGED)
    if rgb is None or irm is None or dep is None:
        return None
    H, W = rgb.shape[:2]
    mode = 0
    if dep.ndim == 3:
        dep = cv2.cvtColor(dep, cv2.COLOR_BGR2GRAY)
    if dep.dtype != np.uint16:
        mode = 1
        dep = dep.astype(np.uint16) << 8
    if dep.shape != (H, W) or irm.shape != (H, W):
        return {'skip': 'shape'}
    stem = Path(name).stem
    boxes = read_boxes(root / 'labels' / (stem + '.txt'), W, H)
    rng = np.random.default_rng(seed)
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    ir = irm.astype(np.float32) / 255
    rec = {'mode': mode, 'W': W, 'H': H, 'img': noise_stats(dep) if mode == 0 else np.full(len(IMG_FIELDS), np.nan),
           'gt_cls': [], 'gt_box': [], 'core': [], 'bx_gt': [], 'bx_box': [], 'bx_iou': []}
    allb = []
    for j, (c, *b) in enumerate(boxes):
        rec['gt_cls'].append(c)
        rec['gt_box'].append(b)
        rec['core'].append(core_feats(dep, gray, ir, b))
        allb.append((j, b, 1.0))
        allb += [(j, jb, v) for jb, v in jitters(rng, b, W, H, K_JIT)]
    if not allb:
        rec['m'] = np.zeros((len(REPS), 0, len(METRICS)), np.float32)
        return rec
    rec['bx_gt'] = [a[0] for a in allb]
    rec['bx_box'] = [a[1] for a in allb]
    rec['bx_iou'] = [a[2] for a in allb]
    bb = np.array(rec['bx_box'], np.int64)
    E, B, S = regions(bb, W, H)
    ones = integ(np.ones((H, W), np.float32))
    out = []
    for rep in REPS:
        if rep in ('rgb', 'ir'):
            L = gray if rep == 'rgb' else ir
            G, P = grad_mag(L, None)
            out.append(metrics(integ(G), ones, integ(L), ones, E, B, S))
        elif rep == 'mask':
            L = (dep > 0).astype(np.float32)
            G, P = grad_mag(L, None)
            out.append(metrics(integ(G), ones, integ(L), ones, E, B, S))
        else:
            L, V = depth_rep(dep, rep, rng)
            G, P = grad_mag(L, V)
            out.append(metrics(integ(G), integ(P), integ(L), integ(V.astype(np.float32)), E, B, S))
    rec['m'] = np.stack(out)
    return rec


def save_chunk(path, names, recs):
    ok = [(n, r) for n, r in zip(names, recs) if r is not None and 'skip' not in r]
    arr = {'names': np.array([n for n, _ in ok]), 'mode': np.array([r['mode'] for _, r in ok]),
           'img_stats': np.stack([r['img'] for _, r in ok]) if ok else np.zeros((0, len(IMG_FIELDS)))}
    gi, bi, gcls, gbox, core, bgt, bbox, biou, bim = [], [], [], [], [], [], [], [], []
    for k, (_, r) in enumerate(ok):
        n = len(r['gt_cls'])
        gi += [k] * n
        gcls += r['gt_cls']
        gbox += r['gt_box']
        core += r['core']
        m = len(r['bx_gt'])
        bi += [k] * m
        bgt += r['bx_gt']
        bbox += r['bx_box']
        biou += r['bx_iou']
        bim.append(r['m'])
    arr.update(gt_img=np.array(gi, np.int32), gt_cls=np.array(gcls, np.int16), gt_box=np.array(gbox, np.int32).reshape(-1, 4),
               core=np.array(core, np.float32).reshape(-1, len(CORE)), bx_img=np.array(bi, np.int32),
               bx_gt=np.array(bgt, np.int32), bx_box=np.array(bbox, np.int32).reshape(-1, 4),
               bx_iou=np.array(biou, np.float32),
               bx_m=np.concatenate(bim, 1) if bim else np.zeros((len(REPS), 0, len(METRICS)), np.float32),
               skipped=np.array([n for n, r in zip(names, recs) if r is None or 'skip' in r]))
    tmp = Path(str(path) + '.tmp.npz')
    np.savez_compressed(tmp, **arr)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='datasets/Train2000')
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--chunk', type=int, default=250)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = sorted(p.name for p in (root / 'depth').iterdir())
    if a.limit:
        step = max(len(names) // a.limit, 1)
        names = names[::step][:a.limit]
    (out / 'config.json').write_text(json.dumps(dict(reps=REPS, metrics=METRICS, core=CORE, img_fields=IMG_FIELDS,
                                                    k_jit=K_JIT, n=len(names), chunk=a.chunk, root=str(root))))
    t0 = time.time()
    for c in range(0, len(names), a.chunk):
        path = out / f'chunk_{c // a.chunk:03d}.npz'
        if path.exists():
            print('skip existing', path.name, flush=True)
            continue
        part = names[c:c + a.chunk]
        recs = [process(n, root, 1000 + c + i) for i, n in enumerate(part)]
        save_chunk(path, part, recs)
        print(f'{path.name} images={len(part)} elapsed={time.time() - t0:.0f}s', flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    sys.exit(main())
