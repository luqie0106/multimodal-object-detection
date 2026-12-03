"""R36 E1 analysis of r36_extract.py output (CPU only). Three questions, each with controls.

Q-A  Is there signal in the low byte? Sensor noise (3x3-median residual) vs the 256-unit high-byte step; parity/low-nibble flatness.
Q-B  Boundary / localisation: does ring evidence separate the GT box from jittered boxes (IoU .5-.95)? Pairwise AUC per
     representation (raw16, hi8, low-byte-shuffled, spatially rolled, mask-only, RGB, IR), scene-cluster bootstrap on paired diffs.
Q-C  Class / size evidence: scene-grouped CV of HGB on box geometry +- depth core statistics (raw / hi8 / shuffled controls / physical size).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from r36_extract import REPS, METRICS, CORE, IMG_FIELDS  # noqa: E402


def load(d):
    ch = sorted(Path(d).glob('chunk_*.npz'))
    out = dict(names=[], mode=[], img=[], gt_img=[], gt_cls=[], gt_box=[], core=[], bx_gt=[], bx_iou=[], bx_box=[], bx_m=[], bx_img=[])
    n_img = n_gt = 0
    for p in ch:
        z = np.load(p)
        out['names'] += list(z['names'])
        out['mode'].append(z['mode'])
        out['img'].append(z['img_stats'])
        gi, bi = z['gt_img'], z['bx_img']
        first = np.searchsorted(gi, np.arange(len(z['names'])))
        out['gt_img'].append(gi + n_img)
        out['bx_img'].append(bi + n_img)
        out['bx_gt'].append(first[bi] + z['bx_gt'] + n_gt)
        for k in ('gt_cls', 'gt_box', 'core', 'bx_iou', 'bx_box'):
            out[k].append(z[k])
        out['bx_m'].append(z['bx_m'])
        n_img += len(z['names'])
        n_gt += len(gi)
    for k, v in out.items():
        if k == 'names':
            continue
        out[k] = np.concatenate(v, axis=1 if k == 'bx_m' else 0)
    out['names'] = np.array(out['names'])
    return out


def q_a(D):
    m0 = D['mode'] == 0
    S = D['img'][m0]
    f = {n: S[:, i] for i, n in enumerate(IMG_FIELDS)}
    low = np.stack([f[f'low16_{i}'] for i in range(16)], 1)
    res = {'n_uint16_images': int(m0.sum()), 'n_other_depth_images': int((~m0).sum())}
    for k in ('valid_frac', 'unique', 'even_frac', 'sat_frac', 'res_med', 'res_zero', 'res_med_lt4k', 'res_med_4_10k', 'res_med_gt10k'):
        v = f[k][np.isfinite(f[k])]
        res[k] = dict(p10=float(np.percentile(v, 10)), p50=float(np.median(v)), p90=float(np.percentile(v, 90)), mean=float(v.mean()))
    res['low_nibble_max_dev_from_uniform_p50'] = float(np.median(np.abs(low - 1 / 16).max(1)))
    res['frac_images_noise_residual_gt_64'] = float((f['res_med'][np.isfinite(f['res_med'])] > 64).mean())
    res['frac_images_noise_residual_lt_16'] = float((f['res_med'][np.isfinite(f['res_med'])] < 16).mean())
    res['note'] = 'residual = |d - median3x3(d)| in raw units; the high byte step is 256 (uniform quantisation rms 74).'
    return res


def per_gt_auc(D, rep, metric):
    r, mi = REPS.index(rep), METRICS.index(metric)
    v = D['bx_m'][r][:, mi]
    g = D['bx_gt']
    is_gt = D['bx_iou'] == 1.0
    ng = len(D['gt_cls'])
    gt_val = np.full(ng, np.nan)
    gt_val[g[is_gt]] = v[is_gt]
    jit = ~is_gt
    wins = np.zeros(ng)
    cnt = np.zeros(ng)
    gv = gt_val[g[jit]]
    jv = v[jit]
    ok = np.isfinite(gv) & np.isfinite(jv)
    s = np.where(gv > jv, 1.0, np.where(gv == jv, 0.5, 0.0))
    np.add.at(wins, g[jit][ok], s[ok])
    np.add.at(cnt, g[jit][ok], 1)
    return np.where(cnt > 0, wins / np.maximum(cnt, 1), np.nan), cnt


def boot(vals, scene_ids, groups, rng, B=1000):
    """Cluster bootstrap over scenes; vals may be 2-D (n_gt x n_stats)."""
    ok = np.isfinite(vals).all(1) if vals.ndim == 2 else np.isfinite(vals)
    v, s = vals[ok], scene_ids[ok]
    u, inv = np.unique(s, return_inverse=True)
    sums = np.zeros((len(u),) + v.shape[1:])
    np.add.at(sums, inv, v)
    cnt = np.bincount(inv, minlength=len(u)).astype(float)
    idx = rng.integers(0, len(u), (B, len(u)))
    tot = sums[idx].sum(1)
    n = cnt[idx].sum(1)
    est = tot / (n[:, None] if v.ndim == 2 else n)
    return v.mean(0), np.percentile(est, 2.5, axis=0), np.percentile(est, 97.5, axis=0), int(ok.sum())


def q_b(D, scene_of_gt, rng):
    res = {}
    sz = np.sqrt(np.maximum((D['gt_box'][:, 2] - D['gt_box'][:, 0]) * (D['gt_box'][:, 3] - D['gt_box'][:, 1]), 1))
    core_v = D['core'][:, CORE.index('vfrac')]
    subsets = {'all': np.ones(len(sz), bool), 'depth_core_valid>=0.5': core_v >= 0.5,
               'small<32px': sz < 32, 'mid32-96px': (sz >= 32) & (sz < 96), 'large>=96px': sz >= 96,
               'valid>=0.5 & large': (core_v >= 0.5) & (sz >= 96), 'valid>=0.5 & small/mid': (core_v >= 0.5) & (sz < 96)}
    for metric in ('edge', 'step'):
        auc = {rep: per_gt_auc(D, rep, metric)[0] for rep in REPS}
        for sname, sm in subsets.items():
            row = {}
            for rep in REPS:
                est, lo, hi, n = boot(np.where(sm, auc[rep], np.nan), scene_of_gt, None, rng)
                row[rep] = dict(auc=float(est), lo=float(lo), hi=float(hi), n=n)
            diffs = {}
            for a, b in (('raw', 'hi8'), ('raw', 'shuf'), ('hi8', 'shuf'), ('raw', 'roll'), ('raw', 'mask'), ('raw', 'rgb'), ('raw', 'ir')):
                d = np.where(sm, auc[a] - auc[b], np.nan)
                est, lo, hi, n = boot(d, scene_of_gt, None, rng)
                diffs[f'{a}-{b}'] = dict(d=float(est), lo=float(lo), hi=float(hi), n=n)
            res[f'{metric}|{sname}'] = dict(auc=row, paired_diff=diffs)
    return res


def q_c(D, scene_of_gt, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import log_loss, balanced_accuracy_score
    from sklearn.model_selection import GroupKFold
    box = D['gt_box'].astype(np.float64)
    w, h = box[:, 2] - box[:, 0], box[:, 3] - box[:, 1]
    img = D['gt_img']
    H = D['img_dims'][img, 1]
    W = D['img_dims'][img, 0]
    geom = np.stack([np.log(w), np.log(h), np.log(w / h), (box[:, 0] + box[:, 2]) / 2 / W, (box[:, 1] + box[:, 3]) / 2 / H, (H < 700).astype(float)], 1)
    c = D['core']
    ci = {n: c[:, i].astype(np.float64) for i, n in enumerate(CORE)}
    # physical-size cue: log pixel size + log depth ~ log metric size (focal unknown but constant per camera/resolution)
    d_raw = np.stack([ci['vfrac'], ci['med_raw'], ci['std_raw'], ci['iqr_raw'], np.log(h) + ci['med_raw'], np.log(w) + ci['med_raw']], 1)
    d_hi = np.stack([ci['vfrac'], ci['med_hi'], ci['std_hi'], ci['std_hi'] * np.nan, np.log(h) + ci['med_hi'], np.log(w) + ci['med_hi']], 1)[:, [0, 1, 2, 4, 5]]
    d_raw5 = d_raw[:, [0, 1, 2, 4, 5]]
    app = np.stack([ci['rgb_mean'], ci['rgb_std'], ci['ir_mean'], ci['ir_std']], 1)
    rng = np.random.default_rng(seed)
    perm = np.arange(len(h))
    for g in (0, 1):  # shuffle within resolution group: same marginals, class association destroyed
        idx = np.where(geom[:, 5] == g)[0]
        perm[idx] = rng.permutation(idx)
    sets = {'geom': geom, 'geom+depth_raw': np.hstack([geom, d_raw5]), 'geom+depth_hi8': np.hstack([geom, d_hi]),
            'geom+depth_raw_SHUFFLED': np.hstack([geom, d_raw5[perm]]), 'geom+rgbir_stats': np.hstack([geom, app]),
            'geom+rgbir_stats+depth_raw': np.hstack([geom, app, d_raw5]), 'geom+rgbir_stats+depth_raw_SHUFFLED': np.hstack([geom, app, d_raw5[perm]])}
    y = D['gt_cls'].astype(int)
    classes = np.unique(y)
    out = {}
    gkf = GroupKFold(5)
    for name, X in sets.items():
        P = np.zeros((len(y), len(classes)))
        for tr, te in gkf.split(X, y, scene_of_gt):
            m = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.08, max_leaf_nodes=15, min_samples_leaf=40, early_stopping=False, random_state=0)
            m.fit(X[tr], y[tr])
            p = m.predict_proba(X[te])
            for j, k in enumerate(m.classes_):
                P[te, np.searchsorted(classes, k)] = p[:, j]
        P = np.clip(P, 1e-6, 1)
        P /= P.sum(1, keepdims=True)
        out[name] = dict(logloss=float(log_loss(y, P, labels=classes)), bal_acc=float(balanced_accuracy_score(y, classes[P.argmax(1)])),
                         acc=float((classes[P.argmax(1)] == y).mean()))
        out[name]['_per_gt_ll'] = -np.log(P[np.arange(len(y)), np.searchsorted(classes, y)])
    # paired scene bootstrap of logloss differences vs the geometry baseline and vs the shuffled control
    pairs = {}
    for a, b in (('geom+depth_raw', 'geom'), ('geom+depth_hi8', 'geom'), ('geom+depth_raw', 'geom+depth_raw_SHUFFLED'),
                 ('geom+depth_raw', 'geom+depth_hi8'), ('geom+rgbir_stats', 'geom'),
                 ('geom+rgbir_stats+depth_raw', 'geom+rgbir_stats'), ('geom+rgbir_stats+depth_raw', 'geom+rgbir_stats+depth_raw_SHUFFLED')):
        d = out[a]['_per_gt_ll'] - out[b]['_per_gt_ll']
        est, lo, hi, n = boot(d, scene_of_gt, None, np.random.default_rng(1))
        pairs[f'{a} - {b}'] = dict(dlogloss=float(est), lo=float(lo), hi=float(hi), n=n)
    for v in out.values():
        v.pop('_per_gt_ll')
    return dict(models=out, paired_logloss_diff=pairs, n_gt=int(len(y)), n_scenes=int(len(np.unique(scene_of_gt))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--manifest', default='runs/val/mmd-r26/data/manifest.json')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    D = load(a.data)
    man = json.loads(Path(a.manifest).read_text())
    stems = [Path(str(n)).stem for n in D['names']]
    scene_img = np.array([man['scenes'][s] for s in stems])
    D['img_dims'] = np.array([man['dims'][s] for s in stems])
    scene_of_gt = scene_img[D['gt_img']]
    _, scene_of_gt = np.unique(scene_of_gt, return_inverse=True)
    rng = np.random.default_rng(0)
    res = dict(n_images=int(len(stems)), n_gt=int(len(D['gt_cls'])), n_boxes=int(len(D['bx_iou'])),
               Q_A_low_byte_noise=q_a(D), Q_B_boundary=q_b(D, scene_of_gt, rng), Q_C_class=q_c(D, scene_of_gt))
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    print('wrote', a.out)


if __name__ == '__main__':
    sys.exit(main())
