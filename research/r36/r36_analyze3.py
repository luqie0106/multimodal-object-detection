"""R36 E3: where does the depth boundary signal live? Per-class eligibility and AUC (reuses r36_extract chunks; no image reads)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from r36_extract import REPS, METRICS, CORE  # noqa: E402
from r36_analyze import load, boot  # noqa: E402
from r36_analyze2 import gt_auc, ranked  # noqa: E402

CLASSES = ['person', 'boat', 'animal', 'seat', 'sign', 'bicycle', 'car', 'ball', 'light', 'garbage can', 'uav', 'tricycle']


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
    cls = D['gt_cls'].astype(int)
    R = {r: ranked(D, r) for r in ('raw', 'hi8', 'roll', 'rgb', 'ir')}
    au = {r: gt_auc(D, R[r]) for r in R}
    rng = np.random.default_rng(0)
    out = {'n_gt': int(len(sz)), 'eligible_valid>=0.5_and_size>=96_overall': float(np.mean((vf >= 0.5) & (sz >= 96))),
           'valid>=0.5_overall': float(np.mean(vf >= 0.5)), 'size>=96_overall': float(np.mean(sz >= 96)), 'per_class': {}}
    for c, name in enumerate(CLASSES):
        m = cls == c
        if not m.any():
            continue
        sel = m & (vf >= 0.5)
        row = dict(n=int(m.sum()), frac_valid=float(np.mean(vf[m] >= 0.5)), frac_size96=float(np.mean(sz[m] >= 96)),
                   frac_valid_and_size96=float(np.mean((vf[m] >= 0.5) & (sz[m] >= 96))), n_valid=int(sel.sum()))
        if sel.sum() >= 30:
            for r in au:
                row[f'auc_{r}'] = float(np.nanmean(au[r][sel]))
            d = np.where(sel, au['raw'] - au['roll'], np.nan)
            e, lo, hi, n = boot(d, scene, None, rng, 500)
            row['raw_minus_roll'] = dict(d=float(e), lo=float(lo), hi=float(hi), n=n)
            d = np.where(sel, au['raw'] - au['hi8'], np.nan)
            e, lo, hi, n = boot(d, scene, None, rng, 500)
            row['raw_minus_hi8'] = dict(d=float(e), lo=float(lo), hi=float(hi), n=n)
        out['per_class'][name] = row
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    print('wrote', a.out)


if __name__ == '__main__':
    sys.exit(main())
