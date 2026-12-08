"""R36 E5: depth-extent box snapping on fixed REAL candidates (frozen V10 H600 top100, same-class IoU>=.4 to a GT). CPU only.

Procedure (no learning, fixed before running): candidate core = central 60% of the box; d0 = median valid core log-depth (skip if
core valid fraction < .3). Search window = box +-30%. Foreground = valid pixels with |logd - d0| <= log(1+tau), tau in {.03,.06,.12}
(all reported, none selected). Take the connected component with most core overlap; its bounding box is the snap box.
Reported: IoU(candidate,GT), IoU(snap,GT), IoU(mean of candidate and snap,GT).
Quantisation question: the high byte step is 256 raw units (~2.5-5% of typical 5000-10000 depth), comparable to tau.
Representations: raw16, hi8 (current loader), shuf (low byte permuted: same marginals, fine structure destroyed), roll (misaligned depth null).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from r36_extract import read_boxes, depth_rep  # noqa: E402
from r36_analyze import boot  # noqa: E402
from r36_cand import to_px, iou_mat  # noqa: E402

cv2.setNumThreads(2)
cv2.ocl.setUseOpenCL(False)
TAUS = (0.03, 0.06, 0.12)
DREPS = ('raw', 'hi8', 'shuf', 'roll')


def box_iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def snap(L, V, box, tau, W, H):
    x0, y0, x1, y1 = (int(v) for v in box)
    w, h = x1 - x0, y1 - y0
    if w < 4 or h < 4:
        return None
    mx, my = int(0.2 * w), int(0.2 * h)
    cx0, cx1, cy0, cy1 = x0 + mx, max(x1 - mx, x0 + mx + 1), y0 + my, max(y1 - my, y0 + my + 1)
    cv = V[cy0:cy1, cx0:cx1]
    if cv.mean() < 0.3 or cv.sum() < 10:
        return None
    l0 = np.median(L[cy0:cy1, cx0:cx1][cv])
    ex, ey = int(0.3 * w), int(0.3 * h)
    wx0, wy0, wx1, wy1 = max(x0 - ex, 0), max(y0 - ey, 0), min(x1 + ex, W), min(y1 + ey, H)
    win = (V[wy0:wy1, wx0:wx1] & (np.abs(L[wy0:wy1, wx0:wx1] - l0) <= np.log1p(tau))).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(win, connectivity=8)
    if n <= 1:
        return None
    cl = lab[cy0 - wy0:cy1 - wy0, cx0 - wx0:cx1 - wx0]
    cnt = np.bincount(cl.ravel(), minlength=n)
    cnt[0] = 0
    k = int(cnt.argmax())
    if cnt[k] == 0:
        return None
    return np.array([wx0 + st[k, 0], wy0 + st[k, 1], wx0 + st[k, 0] + st[k, 2], wy0 + st[k, 1] + st[k, 3]], float)


def extract(a):
    man = json.loads(Path(a.manifest).read_text())
    import gzip
    base = json.load(gzip.open(a.baseline))
    stems = man['holdout'][:a.limit] if a.limit else man['holdout']
    root = Path(a.root)
    rows = []
    rng = np.random.default_rng(11)
    for k, s in enumerate(stems):
        name = next(p.name for p in (root / 'visible').glob(s + '.*'))
        dep = cv2.imread(str(root / 'depth' / name), cv2.IMREAD_UNCHANGED)
        if dep.ndim == 3:
            dep = cv2.cvtColor(dep, cv2.COLOR_BGR2GRAY)
        if dep.dtype != np.uint16:
            dep = dep.astype(np.uint16) << 8
        H, W = dep.shape
        gts = read_boxes(root / 'labels' / (s + '.txt'), W, H)
        cl, sc, bx = to_px(base[s], W, H)
        if not gts or len(bx) == 0:
            continue
        gcls = np.array([g[0] for g in gts])
        gbox = np.array([g[1:] for g in gts], np.int64)
        M = iou_mat(bx, gbox)
        M[cl[:, None] != gcls[None, :]] = 0
        j = M.argmax(1)
        best = M[np.arange(len(bx)), j]
        keep = np.flatnonzero(best >= 0.4)
        if not len(keep):
            continue
        reps = {r: depth_rep(dep, r, rng) for r in DREPS}
        for i in keep:
            g = gbox[j[i]]
            gw, gh = g[2] - g[0], g[3] - g[1]
            gc = dep[g[1] + int(0.2 * gh):max(g[3] - int(0.2 * gh), g[1] + int(0.2 * gh) + 1), g[0] + int(0.2 * gw):max(g[2] - int(0.2 * gw), g[0] + int(0.2 * gw) + 1)]
            row = dict(img=k, scene=man['scenes'][s], cls=int(cl[i]), score=float(sc[i]), size=float(np.sqrt(gw * gh)),
                       vf=float((gc > 0).mean()), iou0=float(best[i]))
            for r in DREPS:
                L, V = reps[r]
                for tau in TAUS:
                    sb = snap(L, V, bx[i], tau, W, H)
                    if sb is None:
                        row[f'{r}|{tau}'] = (np.nan, np.nan)
                    else:
                        mb = (sb + bx[i]) / 2
                        row[f'{r}|{tau}'] = (box_iou(sb, g), box_iou(mb, g))
            rows.append(row)
        if k % 50 == 0:
            print(f'{k}/{len(stems)} cand={len(rows)}', flush=True)
    return rows


def analyse(rows):
    rng = np.random.default_rng(0)
    scene = np.unique([r['scene'] for r in rows], return_inverse=True)[1]
    size = np.array([r['size'] for r in rows])
    vf = np.array([r['vf'] for r in rows])
    iou0 = np.array([r['iou0'] for r in rows])
    subs = {'all': np.ones(len(rows), bool), 'gt_valid>=0.5': vf >= 0.5, 'gt_valid>=0.5 & large>=96': (vf >= 0.5) & (size >= 96),
            'gt_valid>=0.5 & size<96': (vf >= 0.5) & (size < 96), 'iou0>=.7 & gt_valid>=0.5': (iou0 >= 0.7) & (vf >= 0.5)}
    out = {'n_candidates': len(rows)}
    for tau in TAUS:
        S = {r: np.array([x[f'{r}|{tau}'][0] for x in rows]) for r in DREPS}
        Mn = {r: np.array([x[f'{r}|{tau}'][1] for x in rows]) for r in DREPS}
        common = np.all([np.isfinite(S[r]) for r in DREPS], 0)
        for sn, sm in subs.items():
            sm = sm & common
            if sm.sum() < 30:
                continue
            res = {'n': int(sm.sum()), 'iou_cand': float(iou0[sm].mean())}
            for r in DREPS:
                for tag, arr in (('snap', S[r]), ('mean', Mn[r])):
                    d = np.where(sm, arr - iou0, np.nan)
                    e, lo, hi, n = boot(d, scene, None, rng, 500)
                    res[f'{r}|{tag}|dIoU'] = dict(d=float(e), lo=float(lo), hi=float(hi))
                res[f'{r}|mean|frac_improved>.01'] = float(np.mean((Mn[r] - iou0)[sm] > 0.01))
                res[f'{r}|mean|frac_worse<-.01'] = float(np.mean((Mn[r] - iou0)[sm] < -0.01))
            for a_, b_ in (('raw', 'hi8'), ('raw', 'shuf'), ('raw', 'roll'), ('hi8', 'roll')):
                for tag, arr in (('snap', S), ('mean', Mn)):
                    d = np.where(sm, arr[a_] - arr[b_], np.nan)
                    e, lo, hi, n = boot(d, scene, None, rng, 500)
                    res[f'diff[{a_}-{b_}]|{tag}'] = dict(d=float(e), lo=float(lo), hi=float(hi))
            out[f'tau={tau}|{sn}'] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--baseline', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    rows = extract(a)
    Path(a.out + '.rows.json').write_text(json.dumps(rows, default=float))
    Path(a.out + '.json').write_text(json.dumps(analyse(rows), indent=1, default=float))
    print('wrote', a.out, flush=True)


if __name__ == '__main__':
    sys.exit(main())
