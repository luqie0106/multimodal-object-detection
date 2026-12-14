"""P-Q2 frozen H600 scene OOF. Run under SAM23's CPU environment."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import blend
import common as C
import e05_competition_eval as U

ROOT = Path.cwd()
HERE = Path(__file__).resolve().parent
CAP = HERE/'capture'
LAM = (10., .3, .01)
SEED = 20261207
ARMS = ('B', 'V')


def assign(rows, gt):
    # SAM23 study.assign, unique=True, threshold=.50.
    ids = np.full(len(rows), -1)
    used = set()
    for i in sorted((i for i, b in enumerate(rows) if U.valid_box(b)), key=lambda i: -rows[i].confidence)[:100]:
        b = rows[i]
        candidates = [(j, U.iou(b.xyxy, t.xyxy)) for j, t in enumerate(gt)
                      if b.category == t.category and j not in used]
        j, ov = max(candidates, key=lambda x: x[1], default=(-1, 0))
        if ov >= .5:
            ids[i] = j
            used.add(j)
    return ids


def data():
    spec, stems, _, dims, scene, fold = C.h600(ROOT, C.load_protocol())
    shared = blend.shared_flags(Path(os.environ['SCENE_GROUPS']), stems, ROOT)
    groups = json.loads(Path(os.environ['SCENE_GROUPS']).read_text())['scene_groups']
    assert len({(scene[s], groups[s.casefold()], fold[s]) for s in stems}) == len(set(scene.values())) == 364
    truth = C.truth(ROOT, spec, stems)
    load = lambda name: json.loads((CAP/f'final_ema_h600_{name}.json').read_text())['rows']
    raw, nms = load('raw_top300'), load('nms70_top100')
    # Keep the native exporter order for tied scores.
    assert set(raw) == set(nms) == set(stems)
    stems = list(nms)
    rows, parts = {}, []
    repeated = 0
    for i, s in enumerate(stems):
        d = np.asarray(nms[s])
        with np.load(CAP/'features'/f'{s}.npz') as z:
            keep = z['nms_to_raw']
            top = z['raw_to_top'][keep]
            flat = z['flat_id'][top]
            assert np.array_equal(np.asarray(raw[s])[keep], d)
            assert np.array_equal(flat % 12, d[:, 0]) and np.array_equal(flat // 12, z['query'])
            repeated += len(flat)-len(np.unique(flat//12))
            b = np.column_stack((np.eye(12)[d[:, 0].astype(int)], np.log(d[:, 3:5]*dims[s]),
                                 np.full(len(d), dims[s][0]), d[:, 5], z['stats']))
            v = z['visual']
        boxes = rows[s] = [U.Box(int(r[0]), tuple(r[1:5]), r[5]) for r in d]
        ids = assign(boxes, truth[s])
        xy = np.asarray([r.xyxy for r in boxes])
        y = np.full_like(xy, np.nan)
        for j in np.flatnonzero(ids >= 0):
            g = truth[s][ids[j]]
            y[j] = (np.asarray(g.xyxy)-xy[j]) / np.tile(g.xywh[2:], 2)
        parts.append((b, v, y, np.full(len(d), i), ids, xy, d[:, [3, 4, 3, 4]]))
    b, v, y, image, gt_id, xy, scale = map(np.concatenate, zip(*parts))
    return (stems, scene, shared, truth, rows, np.array([fold[s] for s in stems])[image],
            np.array([scene[s] for s in stems])[image], b, v, y, image, gt_id, xy, scale, repeated)


def design(b, v, train, test, arm):
    x, z = b[train], b[test]
    if arm == 'V':
        pca = PCA(n_components=64, svd_solver='randomized', random_state=SEED)
        pca.fit(v[train, 256:])
        def features(idx, base):
            return np.column_stack((base, v[idx, :256], pca.transform(v[idx, 256:])))
        x, z = features(train, x), features(test, z)
    scaler = StandardScaler().fit(x)
    return scaler.transform(x), scaler.transform(z)


def predict(x, z, y, ridge, logit):
    r = Ridge(alpha=len(x)*ridge).fit(x, y).predict(z)
    c = np.column_stack([LogisticRegression(C=1/(len(x)*logit), max_iter=500, tol=1e-7)
                         .fit(x, target).predict_proba(z)[:, 1] for target in (abs(y) > .05).T])
    return np.stack((r, c), axis=1)


def metrics(y, pred, weights=None):
    r = r2_score(y, pred[:, 0], multioutput='raw_values', sample_weight=weights)
    a = roc_auc_score(abs(y) > .05, pred[:, 1], average=None, sample_weight=weights)
    return np.stack((r, a))


def crossfit(b, v, y, groups, folds, matched):
    out = np.full((2, len(b), 2, 4), np.nan)
    choices = []
    for f in range(5):
        train = np.flatnonzero(matched & (folds != f))
        test = np.flatnonzero(folds == f)  # includes every unmatched candidate
        splits = list(GroupKFold(3).split(train, groups=groups[train]))
        for a, arm in enumerate(ARMS):
            inner = np.empty((len(LAM), len(train), 2, 4))
            for tr, val in splits:
                x, z = design(b, v, train[tr], train[val], arm)
                for j, lam in enumerate(LAM):
                    inner[j, val] = predict(x, z, y[train[tr]], lam, lam)
            scores = np.array([metrics(y[train], p).mean(1) for p in inner])
            params = np.asarray(LAM)[scores.argmax(0)]
            choices.append(dict(fold=f+1, arm=arm, train=len(train), candidates=len(test),
                                inner_r2_auc=scores, ridge_logit=params))
            x, z = design(b, v, train, test, arm)
            out[a, test] = predict(x, z, y[train], *params)
        print('completed fold', f+1, flush=True)
    assert np.isfinite(out).all()
    return out, choices


def diagnostic(stems, rows, truth, xy, scale, oof, shared):
    # No assignments, GT sizes or TP masks enter the geometry operation.
    pred = {'original': rows}
    changes = {}
    for arm, p in zip(ARMS, oof):
        updated = np.clip(xy + .5*p[:, 0]*scale, 0, 1)
        wh = updated[:, 2:]-updated[:, :2]
        invalid = (wh <= 0).any(1)
        box = np.column_stack((updated[:, :2]+wh/2, wh))
        moved, j = {}, 0
        for s in stems:
            moved[s] = []
            for row in rows[s]:
                moved[s].append(row if invalid[j] else U.Box(row.category, tuple(box[j]), row.confidence))
                j += 1
        pred[arm] = moved
        changes[arm] = dict(applied=j, invalid_kept=invalid.sum(),
                            moved=((updated != xy).any(1) & ~invalid).sum())
    result = {}
    for name, flag in [('all', None), ('new', False), ('shared', True)]:
        sub = [s for s in stems if flag is None or shared[s] == flag]
        gt = {s: truth[s] for s in sub}
        item = dict(images=len(sub), gt=sum(map(len, gt.values())))
        for key, bank in pred.items():
            m = U.score_competition(gt, {s: bank[s] for s in sub})
            item[key] = {'mAP': m['mAP50-95'], 'AP50': m['mAP50'], 'AP75': m['AP75'],
                         'AP90': m['by_iou']['0.90'], 'AP95': m['by_iou']['0.95']}
        result[name] = item
    return result, changes


def main():
    start = time.monotonic()
    (stems, scene, shared, truth, rows, folds, groups, b, v, y, image, ids, xy, scale, repeated) = data()
    matched = ids >= 0
    oof, choices = crossfit(b, v, y, groups, folds, matched)
    np.savez(HERE/'oof.npz', stems=stems, image=image, gt_id=ids, fold=folds, y=y, B=oof[0], V=oof[1])
    fit_s = time.monotonic()-start

    def describe(mask):
        scores = np.stack([metrics(y[mask], p[mask]) for p in oof])
        return dict(n=mask.sum(), positives=(abs(y[mask]) > .05).sum(0),
                    B=scores[0], V=scores[1], delta=(scores[1]-scores[0]).mean(1))

    overall = describe(matched)
    per_fold = [describe(matched & (folds == f)) for f in range(5)]
    shared_rows = np.array([shared[s] for s in stems])[image]
    strata = {k: describe(matched & (shared_rows == flag)) for k, flag in [('new', False), ('shared', True)]}
    draws = C.scene_draws(stems, scene, 600, SEED)
    targets = y[matched]
    pb, pv = oof[:, matched]
    def paired(weights):
        return (metrics(targets, pv, weights) - metrics(targets, pb, weights)).mean(1)
    boot = np.array([paired(w[image[matched]]) for w in draws])
    assert np.isfinite(boot).all()
    ci = np.percentile(boot, [2.5, 97.5], axis=0).T
    positive = (np.array([item['delta'] for item in per_fold]) > 0).sum(0)
    dr, da = overall['delta']
    g1 = dr >= .02 and ci[0, 0] > 0 and positive[0] >= 4
    g2 = da >= .03 and ci[1, 0] > 0
    ap, changes = diagnostic(stems, rows, truth, xy, scale, oof, shared)
    C.write_json(HERE/'result.json', dict(
        versions=[sys.version.split()[0], np.__version__, sklearn.__version__],
        images=len(stems), scenes=len(set(groups)), candidates=len(b), repeated_queries=repeated,
        dimensions=[b.shape[1], v.shape[1]], lambda_order=LAM, choices=choices,
        axes=['R2', 'AUC'], edges=['L', 'T', 'R', 'B'], overall=overall, per_fold=per_fold,
        strata=strata, delta_ci95=ci, positive_folds=positive, G1=g1, G2=g2, changes=changes,
        scores=ap, data_and_fit_s=fit_s, total_s=time.monotonic()-start))
    print('G1, G2', g1, g2, overall['delta'])


if __name__ == '__main__':
    main()
