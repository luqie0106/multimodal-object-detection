"""R36 E2: complementarity and IoU-resolution of the ring-edge evidence (reuses r36_extract chunks, no image reads).

(1) AUC by jitter-IoU band (.5-.7, .7-.85, .85-.95): is there boundary signal at AP75-95-relevant offsets?
(2) Independence: does rank-fused RGB+IR edge evidence improve when raw depth evidence is added, vs adding a spatially rolled
    (misaligned) depth control and vs adding hi8? Scene-cluster bootstrap on paired per-GT AUC differences.
(3) Per-GT agreement (Spearman) between depth, RGB and IR AUC, and how often depth is the only informative cue.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from r36_extract import REPS, METRICS, CORE  # noqa: E402
from r36_analyze import load, boot  # noqa: E402


def gt_auc(D, v, sel=None):
    g, is_gt = D['bx_gt'], D['bx_iou'] == 1.0
    ng = len(D['gt_cls'])
    gv = np.full(ng, np.nan)
    gv[g[is_gt]] = v[is_gt]
    jit = ~is_gt
    if sel is not None:
        jit &= sel
    a, b = gv[g[jit]], v[jit]
    ok = np.isfinite(a) & np.isfinite(b)
    s = np.where(a > b, 1.0, np.where(a == b, 0.5, 0.0))
    w, c = np.zeros(ng), np.zeros(ng)
    np.add.at(w, g[jit][ok], s[ok])
    np.add.at(c, g[jit][ok], 1)
    return np.where(c > 0, w / np.maximum(c, 1), np.nan)


def ranked(D, rep, metric='edge'):
    v = D['bx_m'][REPS.index(rep)][:, METRICS.index(metric)].astype(np.float64)
    v = np.where(np.isfinite(v), v, np.nanmedian(v))
    return rankdata(v) / len(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    D = load(a.data)
    man = json.loads(Path(a.manifest).read_text())
    stems = [Path(str(n)).stem for n in D['names']]
    sc = np.array([man['scenes'][s] for s in stems])[D['gt_img']]
    _, scene = np.unique(sc, return_inverse=True)
    box = D['gt_box'].astype(float)
    sz = np.sqrt(np.maximum((box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1]), 1))
    vf = D['core'][:, CORE.index('vfrac')]
    subs = {'all': np.ones(len(sz), bool), 'valid>=0.5': vf >= 0.5, 'valid>=0.5 & large>=96': (vf >= 0.5) & (sz >= 96),
            'valid>=0.5 & mid32-96': (vf >= 0.5) & (sz >= 32) & (sz < 96)}
    R = {r: ranked(D, r) for r in REPS}
    rng = np.random.default_rng(0)
    out = {'n_gt': int(len(sz))}
    # (1) IoU bands
    bands = {'.50-.70': (0.5, 0.7), '.70-.85': (0.7, 0.85), '.85-.95': (0.85, 0.95)}
    out['iou_band'] = {}
    for sn, sm in subs.items():
        for bn, (lo, hi) in bands.items():
            sel = (D['bx_iou'] >= lo) & (D['bx_iou'] < hi)
            row, au = {}, {r: gt_auc(D, R[r], sel) for r in ('raw', 'hi8', 'shuf', 'roll', 'rgb', 'ir')}
            for r, v in au.items():
                e, l, h, n = boot(np.where(sm, v, np.nan), scene, None, rng, 500)
                row[r] = dict(auc=float(e), lo=float(l), hi=float(h), n=n)
            d = np.where(sm, au['raw'] - au['hi8'], np.nan)
            e, l, h, n = boot(d, scene, None, rng, 500)
            row['raw-hi8'] = dict(d=float(e), lo=float(l), hi=float(h), n=n)
            out['iou_band'][f'{sn}|{bn}'] = row
    # (2) independence by rank fusion
    base = R['rgb'] + R['ir']
    cands = {'rgb+ir': base, 'rgb+ir+raw': base + R['raw'], 'rgb+ir+hi8': base + R['hi8'], 'rgb+ir+roll(raw misaligned)': base + R['roll'],
             'rgb+ir+shuf': base + R['shuf'], 'rgb+ir+mask': base + R['mask']}
    A = {k: gt_auc(D, v) for k, v in cands.items()}
    out['fusion'] = {}
    for sn, sm in subs.items():
        row = {}
        for k, v in A.items():
            e, l, h, n = boot(np.where(sm, v, np.nan), scene, None, rng, 500)
            row[k] = dict(auc=float(e), lo=float(l), hi=float(h), n=n)
        for k in ('rgb+ir+raw', 'rgb+ir+hi8', 'rgb+ir+roll(raw misaligned)', 'rgb+ir+shuf', 'rgb+ir+mask'):
            e, l, h, n = boot(np.where(sm, A[k] - A['rgb+ir'], np.nan), scene, None, rng, 500)
            row[f'delta[{k} - rgb+ir]'] = dict(d=float(e), lo=float(l), hi=float(h), n=n)
        e, l, h, n = boot(np.where(sm, A['rgb+ir+raw'] - A['rgb+ir+roll(raw misaligned)'], np.nan), scene, None, rng, 500)
        row['delta[raw - roll, both added to rgb+ir]'] = dict(d=float(e), lo=float(l), hi=float(h), n=n)
        out['fusion'][sn] = row
    # (3) per-GT agreement
    au = {r: gt_auc(D, R[r]) for r in ('raw', 'rgb', 'ir')}
    ok = np.isfinite(au['raw']) & np.isfinite(au['rgb']) & np.isfinite(au['ir'])
    sm = subs['valid>=0.5'] & ok
    out['agreement'] = {f'spearman({a_},{b_}) valid>=0.5': float(spearmanr(au[a_][sm], au[b_][sm])[0]) for a_, b_ in (('raw', 'rgb'), ('raw', 'ir'), ('rgb', 'ir'))}
    out['depth_only_informative'] = {thr: dict(
        depth_only=float(np.mean((au['raw'][sm] >= thr) & (au['rgb'][sm] < 0.5) & (au['ir'][sm] < 0.5))),
        depth_any=float(np.mean(au['raw'][sm] >= thr)), rgb_or_ir_any=float(np.mean((au['rgb'][sm] >= thr) | (au['ir'][sm] >= thr))))
        for thr in (0.7, 0.8)}
    # chance reference: the same statistic for the misaligned control (what pure sampling noise produces)
    ar = gt_auc(D, R['roll'])
    out['depth_only_informative_ROLL_control'] = {thr: float(np.mean((ar[sm] >= thr) & (au['rgb'][sm] < 0.5) & (au['ir'][sm] < 0.5))) for thr in (0.7, 0.8)}
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    print('wrote', a.out)


if __name__ == '__main__':
    sys.exit(main())
