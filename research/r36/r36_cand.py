"""R36 E4: fixed REAL candidates (frozen V10 H600 top100 per image, 60000 rows). CPU only, no model inference.

Question: among real candidates that overlap the same GT (IoU >= .4, same class), does depth ring evidence rank them by true IoU
better than a spatially rolled (misaligned) depth control, and does raw 16-bit beat the high byte? RGB / IR / detector score /
box area are reported as references (score = the detector's own ranking; area = geometry-leakage control).
Pairs: same GT, |IoU_i - IoU_j| >= .05; concordance = P(metric order == IoU order), ties .5. Scene-cluster bootstrap.
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from r36_extract import REPS, METRICS, regions, metrics, grad_mag, integ, depth_rep, core_feats, read_boxes  # noqa: E402

cv2.setNumThreads(2)
cv2.ocl.setUseOpenCL(False)
REFS = REPS + ['score', 'area']


def to_px(rows, W, H):
    a = np.array(rows, np.float64)
    cx, cy, w, h = a[:, 1] * W, a[:, 2] * H, a[:, 3] * W, a[:, 4] * H
    b = np.stack([np.floor(np.clip(cx - w / 2, 0, W)), np.floor(np.clip(cy - h / 2, 0, H)),
                  np.ceil(np.clip(cx + w / 2, 0, W)), np.ceil(np.clip(cy + h / 2, 0, H))], 1).astype(np.int64)
    return a[:, 0].astype(int), a[:, 5], b


def iou_mat(a, b):
    iw = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    aa = ((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))[:, None]
    bb = ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[None, :]
    return inter / np.maximum(aa + bb - inter, 1)


def extract(a):
    man = json.loads(Path(a.manifest).read_text())
    base = json.load(gzip.open(a.baseline))
    stems = man['holdout'][:a.limit] if a.limit else man['holdout']
    root = Path(a.root)
    out = dict(img=[], cls=[], score=[], area=[], gt=[], iou=[], m=[], gt_size=[], gt_vfrac=[], gt_scene=[], gt_cls=[])
    ngt = 0
    rng = np.random.default_rng(7)
    for k, s in enumerate(stems):
        name = next(p.name for p in (root / 'visible').glob(s + '.*'))
        rgb = cv2.imread(str(root / 'visible' / name), cv2.IMREAD_COLOR)
        irm = cv2.imread(str(root / 'infrared' / name), cv2.IMREAD_GRAYSCALE)
        dep = cv2.imread(str(root / 'depth' / name), cv2.IMREAD_UNCHANGED)
        if dep.ndim == 3:
            dep = cv2.cvtColor(dep, cv2.COLOR_BGR2GRAY)
        if dep.dtype != np.uint16:
            dep = dep.astype(np.uint16) << 8
        H, W = rgb.shape[:2]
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
        keep = best >= 0.4
        if keep.sum() < 2:
            continue
        gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        ir = irm.astype(np.float32) / 255
        ones = integ(np.ones((H, W), np.float32))
        E, B, S = regions(bx[keep], W, H)
        res = []
        for rep in REPS:
            if rep in ('rgb', 'ir', 'mask'):
                L = gray if rep == 'rgb' else ir if rep == 'ir' else (dep > 0).astype(np.float32)
                G, _ = grad_mag(L, None)
                res.append(metrics(integ(G), ones, integ(L), ones, E, B, S))
            else:
                L, V = depth_rep(dep, rep, rng)
                G, P = grad_mag(L, V)
                res.append(metrics(integ(G), integ(P), integ(L), integ(V.astype(np.float32)), E, B, S))
        n = int(keep.sum())
        out['img'] += [k] * n
        out['cls'] += list(cl[keep])
        out['score'] += list(sc[keep])
        out['area'] += list(np.log(np.maximum((bx[keep, 2] - bx[keep, 0]) * (bx[keep, 3] - bx[keep, 1]), 1)))
        out['gt'] += list(j[keep] + ngt)
        out['iou'] += list(best[keep])
        out['m'].append(np.stack(res, 0))  # (reps, n, metrics), same layout as r36_extract
        for gi, g in enumerate(gts):
            f = core_feats(dep, gray, ir, g[1:])
            out['gt_vfrac'].append(f[0])
            out['gt_size'].append(np.sqrt((g[3] - g[1]) * (g[4] - g[2])))
            out['gt_scene'].append(man['scenes'][s])
            out['gt_cls'].append(g[0])
        ngt += len(gts)
        if k % 50 == 0:
            print(f'{k}/{len(stems)} cand_kept={len(out["img"])}', flush=True)
    m = np.concatenate(out['m'], 1) if out['m'] else np.zeros((0,))
    return {k: (np.array(v) if k != 'm' else m) for k, v in out.items()}


def conc_stats(D, metric='edge'):
    """Per-GT cluster concordance sums for every reference, over pairs valid for all references."""
    mi = METRICS.index(metric)
    vals = {r: D['m'][REPS.index(r)][:, mi].astype(np.float64) for r in REPS}
    vals['score'] = D['score'].astype(np.float64)
    vals['area'] = D['area'].astype(np.float64)
    ok_all = np.all([np.isfinite(v) for v in vals.values()], 0)
    gt, iou = D['gt'], D['iou']
    order = np.argsort(gt, kind='stable')
    bounds = np.flatnonzero(np.diff(gt[order])) + 1
    groups = np.split(order, bounds)
    ids, rows = [], []
    for g in groups:
        g = g[ok_all[g]]
        if len(g) < 2:
            continue
        di = iou[g][:, None] - iou[g][None, :]
        sel = di >= 0.05
        if not sel.any():
            continue
        row = []
        for r in REFS:
            v = vals[r][g]
            dv = v[:, None] - v[None, :]
            row.append(float((np.where(dv > 0, 1.0, np.where(dv == 0, 0.5, 0.0))[sel]).sum()))
        ids.append(gt[g[0]])
        rows.append(row + [float(sel.sum())])
    return np.array(ids), np.array(rows)


def boot_ratio(num, den, scene, rng, B=1000):
    u, inv = np.unique(scene, return_inverse=True)
    sn = np.zeros((len(u),) + num.shape[1:]); sd = np.zeros(len(u))
    np.add.at(sn, inv, num); np.add.at(sd, inv, den)
    idx = rng.integers(0, len(u), (B, len(u)))
    est = sn[idx].sum(1) / sd[idx].sum(1).reshape((B,) + (1,) * (num.ndim - 1))
    pt = num.sum(0) / den.sum()
    return pt, np.percentile(est, 2.5, 0), np.percentile(est, 97.5, 0), est


def analyse(D):
    rng = np.random.default_rng(0)
    res = {'n_candidates': int(len(D['iou'])), 'n_gt_clusters_with_pairs': 0}
    for metric in ('edge', 'step'):
        ids, rows = conc_stats(D, metric)
        n = rows[:, -1]
        scene = D['gt_scene'][ids]
        size, vf = D['gt_size'][ids], D['gt_vfrac'][ids]
        subs = {'all': np.ones(len(ids), bool), 'valid>=0.5': vf >= 0.5, 'valid>=0.5 & large>=96': (vf >= 0.5) & (size >= 96),
                'valid>=0.5 & size<96': (vf >= 0.5) & (size < 96), 'size<32': size < 32}
        res['n_gt_clusters_with_pairs'] = int(len(ids))
        for sn, sm in subs.items():
            if sm.sum() < 20:
                continue
            num, den = rows[sm, :-1], n[sm]
            pt, lo, hi, est = boot_ratio(num, den, scene[sm], rng)
            out = {r: dict(conc=float(pt[i]), lo=float(lo[i]), hi=float(hi[i])) for i, r in enumerate(REFS)}
            for a_, b_ in (('raw', 'hi8'), ('raw', 'roll'), ('raw', 'shuf'), ('hi8', 'roll'), ('raw', 'rgb'), ('raw', 'ir')):
                ia, ib = REFS.index(a_), REFS.index(b_)
                d = est[:, ia] - est[:, ib]
                out[f'{a_}-{b_}'] = dict(d=float(pt[ia] - pt[ib]), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))
            out['n_pairs'] = int(den.sum()); out['n_clusters'] = int(sm.sum())
            res[f'{metric}|{sn}'] = out
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='datasets/Train2000')
    ap.add_argument('--manifest', default='runs/val/mmd-r26/data/manifest.json')
    ap.add_argument('--baseline', default='runs/val/mmd-r26/data/baseline.json.gz')
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    D = extract(a)
    np.savez_compressed(a.out + '.npz', **D)
    res = analyse(D)
    Path(a.out + '.json').write_text(json.dumps(res, indent=1))
    print('wrote', a.out, flush=True)


if __name__ == '__main__':
    sys.exit(main())
