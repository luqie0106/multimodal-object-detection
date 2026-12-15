"""R19 LF-E0. Single CPU process, H600 evaluation only. No detector or production entry."""
import gc
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time
from dataclasses import replace

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for lib in ('OMP', 'OPENBLAS', 'MKL', 'NUMBA', 'NUMEXPR'):
    os.environ[lib+'_NUM_THREADS'] = '1'

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from e05_competition_eval import Box, iou
from r9_cpu.util import arr, iou_matrix
from r9_cpu.d2_rt_duplicates_lib import nms
from export_ab import BASE, FA, WEIGHTS, SPLIT, READER, sha

E0 = Path.cwd()/'runs/research/round18-e0-20261214b'
FA_H = FA/'fa/final_export/final_ema_h600_raw_top300.json'
ARMS = ('L5', 'NATIVE', 'PERM', 'INS')
HEAD = dict(max_iter=80, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=1,
            learning_rate=.08, early_stopping=False, random_state=31)
PROTOCOL = '7aed947cb63239c57b57131a1ed8c5525eccc9c841bba1edae8ca09149326bfe'


def features(rows, median):
    if not rows:
        return np.empty((0, 11))
    c, xy, s = arr(rows)
    wh = np.asarray([b.xywh[2:] for b in rows])
    same = c[:, None] == c
    ov = iou_matrix(xy, xy)
    order = np.argsort(-s, kind='stable')
    rank = np.argsort(order)
    within = (same & (rank[:, None] > rank)).sum(1) + 1
    overlaps = np.where(same & (s[:, None] < s), ov, -1.)
    neighbor = order[overlaps[:, order].argmax(1)]
    best = overlaps[np.arange(len(rows)), neighbor]
    ratio = np.where(best >= 0, s/s[neighbor], 0.)
    near = (same & (ov > .5) & ~np.eye(len(rows), dtype=bool)).sum(1)
    other = np.where(~same & (ov > .7), s, 0.).max(1)
    return np.column_stack([s, rank+1, within, wh, wh.prod(1), best.clip(min=0),
                            ratio, near, other, np.full(len(s), (s > median).sum())])


def match(rows, truth):
    # R18 match() takes implicit H600 truth. Keep the same rule with explicit A/B targets.
    used = {}
    for i in sorted(range(len(rows)), key=lambda j: -rows[j].confidence):
        b = rows[i]
        v, j = max(((iou(b.xyxy, t.xyxy), -j) for j, t in enumerate(truth)
                    if j not in used and t.category == b.category), default=(-1, None))
        if v >= .50:
            used[-j] = i
    return used


def table(bank, truth):
    assert set(bank) == set(truth)
    median = np.median([b.confidence for rows in bank.values() for b in rows])
    x, y, cat, image = [], [], [], []
    for idx, (s, rows) in enumerate(bank.items()):
        x.append(features(rows, median))
        target = np.zeros(len(rows), dtype=np.uint8)
        target[list(match(rows, truth[s]).values())] = 1
        y.append(target)
        cat.extend(b.category for b in rows)
        image.extend([idx]*len(rows))
    X = np.vstack(x)
    return X, np.concatenate(y), np.array(cat), np.array(image), X[:, 0] > median, float(median)


def permute(y, cls, area):
    strata = 3*cls + np.searchsorted(np.quantile(area, [1/3, 2/3]), area)
    rng = np.random.default_rng(31)
    result = y.copy()
    for k in np.unique(strata):
        ii = np.flatnonzero(strata == k)
        result[ii] = y[rng.permutation(ii)]
    return result


def load_raw(path):
    rows = json.loads(path.read_text())['rows']
    assert all(len(r) <= 300 for r in rows.values())
    return {s: nms([Box(int(b[0]), tuple(b[1:5]), b[5]) for b in rr if b[5] >= .001], .7)
            for s, rr in rows.items()}


def truth_coco(ds):
    meta = {r['id']: (Path(r['file_name']).stem, r['width'], r['height']) for r in ds['images']}
    gt = {s: [] for s, _, _ in meta.values()}
    for a in ds['annotations']:
        s, W, H = meta[a['image_id']]
        x, y, w, h = a['bbox']
        gt[s].append(Box(a['category_id'], ((x+w/2)/W, (y+h/2)/H, w/W, h/H)))
    return gt


def heads(X, y, cls, part):
    def fit(x, t):
        return HistGradientBoostingClassifier(**HEAD).fit(x, t)
    if part == 'A':
        return {'INS': fit(X, y)}
    assert part == 'B'
    return {'L5': fit(X, y), 'SCORE': fit(X[:, :1], y),
            'PERM': fit(X, permute(y, cls, X[:, 5]))}


def prepare():
    # Finish all fits and fix pi_B before loading H600 truth.
    inp = BASE/'inputs'
    meta = json.loads((inp/'receipt.json').read_text())
    assert (meta['weights'], meta['split'], meta['reader']) == (WEIGHTS, SPLIT, READER)
    assert sha(FA/'split.json') == SPLIT
    split = json.loads((FA/'split.json').read_text())
    train = {Path(t).stem for t in Path('.e02-split/multimodal_train_70.txt').read_text(
        encoding='utf-8-sig').splitlines() if t}
    assert len(train) == 1400
    models, seen, details = {}, set(), {}
    for part in ('B', 'A'):
        ann, raw = FA/f'{part}.json', inp/f'{part}.json'
        assert sha(ann) == split['ann_hash'][part] and sha(raw) == meta['raw'][part]['sha']
        gt = truth_coco(json.loads(ann.read_text()))
        assert len(gt) == 700 and set(gt) <= train and seen.isdisjoint(gt)
        seen.update(gt)
        bank = load_raw(raw)
        X, y, cls, _, high, med = table({s: bank[s] for s in sorted(bank)}, gt)
        details[part] = dict(rows=len(y), high=int(high.sum()), median=med, tp=int(y.sum()))
        if part == 'B':
            pi = float((y[high] == 0).mean())
            assert 0 < pi < 1
        models.update(heads(X, y, cls, part))
        del bank, X, y
    return models, pi, dict(export=meta, nms=details, pi_B=pi, hgb=HEAD)


class UndefinedAUC(ValueError):
    pass


def auc_draws(p, y, idx, draws):
    # Exact weighted Mann-Whitney; handles equal probabilities and repeated scenes.
    order = np.argsort(p, kind='stable')
    starts = np.r_[0, np.flatnonzero(np.diff(p[order]))+1]
    yy, ids = y[order], idx[order]
    def calc(w):
        pos = np.add.reduceat(w*yy, starts, axis=1)
        neg = np.add.reduceat(w*(1-yy), starts, axis=1)
        denom = pos.sum(1)*neg.sum(1)
        if np.any(denom == 0):
            raise UndefinedAUC('AUC inconclusive: no positive/negative pair in a required sample')
        return (pos*(np.cumsum(neg, axis=1)-.5*neg)).sum(1)/denom
    point = calc(np.ones((1, len(y)), dtype=np.int64))[0]
    samples = np.concatenate([calc(d[:, ids]) for d in np.array_split(draws, 60) if len(d)])
    return float(point), samples


def select(high, native, pred, pi):
    ids = np.flatnonzero(high)
    k = int(np.floor(len(ids)*pi+.5))
    chosen = ids[np.lexsort((ids, native[ids], pred[ids]))[:k]]
    keep = np.zeros(len(native), dtype=bool)
    keep[chosen] = True
    return keep


def pair(delta, draws):
    return dict(delta=float(delta), ci95=np.percentile(draws, [2.5, 97.5]).tolist())


def diagnostics(bank, truth, models, pi, draws):
    X, y, _, idx, high, med = table(bank, truth)
    scores = {'NATIVE': X[:, 0]}
    for arm, model in models.items():
        scores[arm] = model.predict_proba(X[:, :1] if arm == 'SCORE' else X)[:, 1]
    cuts, auc, dist, dose = {}, {}, {}, {}
    for arm, p in scores.items():
        auc[arm], dist[arm] = auc_draws(p[high], y[high], idx[high], draws)
        mask = cuts[arm] = select(high, scores['NATIVE'], p, pi)
        reduced = scores['NATIVE'][mask]
        dose[arm] = dict(k=len(reduced), original_tp=int(y[mask].sum()), below_cut=int((.1*reduced < .001).sum()),
                         score_removed=float(np.where(.1*reduced < .001, reduced, .9*reduced).sum()))
    vs = {a: pair(auc['L5']-auc[a], dist['L5']-dist[a]) for a in auc if a != 'L5'}
    for a in dose:
        dose[a]['net_original_tp_spared_vs_native'] = dose['NATIVE']['original_tp']-dose[a]['original_tp']
    return dict(rows=len(y), high=int(high.sum()), high_tp=int(y[high].sum()), median=med, auc=auc,
                L5_minus=vs, dose=dose), cuts, dist


def g0(row):
    d = row['L5_minus']
    common = (d['NATIVE']['delta'] >= .02 and d['NATIVE']['ci95'][0] > 0 and d['PERM']['delta'] >= .01)
    return dict(frozen=common and d['SCORE']['delta'] > 0, kiro=common and d['INS']['delta'] > 0)


def represent(e, fa, ec_pct):
    errs = [[], []]
    curves = [[], []]
    for s in e.stems:
        rows = [fa[s], e.ec[s]]
        matches = [e.match(s, r) for r in rows]
        for g in sorted(matches[0].keys() & matches[1].keys()):
            t = e.gt[s][g]
            for j, m in enumerate(matches):
                errs[j].append((np.array(rows[j][m[g]].xyxy)-t.xyxy)/np.array(t.xywh[2:]*2))
        for j, r in enumerate(rows):
            ov = np.array([max((iou(b.xyxy, t.xyxy) for t in e.gt[s] if t.category == b.category),
                               default=0.) for b in r])
            curves[j].extend(zip([b.confidence for b in r], ov))
    def curve(vals):
        ordered = np.array([v for _, v in sorted(vals, key=lambda z: z[0])])
        return [float(z.mean()) for z in np.array_split(ordered, 10)]
    a, b = map(curve, curves)
    edge = []
    for x, y in zip(*[np.asarray(r).reshape(-1, 4).T for r in errs]):
        edge.append(float(np.corrcoef(x, y)[0, 1]) if len(x)>1 and x.std()*y.std()>0 else None)
    rho = None if None in edge else float(np.mean(edge))
    fa_pct = e.scores(fa)
    delta = fa_pct[0]-ec_pct[0]
    return dict(FA_pct=fa_pct, EC_pct=ec_pct, delta_pp=delta, paired_gt=len(errs[0]), xyxy=edge,
                rho=rho, FA_deciles=a, EC_deciles=b, max_gap=float(np.max(np.abs(np.subtract(a, b)))),
                passed=rho is not None and rho >= .70 and delta >= -4.)


def replay_lib():
    assert sha(BASE/'protocol.md') == PROTOCOL
    assert sha(E0/'e0.py') == 'ed250d31566f987b7547abc25341c4004bf129c453a1a9ed5a53ae2cfa37f5ae'
    assert sha(FA_H) == '2e76ec8d3921dbb2cc74e712e51bd972d8898f2de7ff2db27113c52bd7e10db8'
    sys.path.insert(0, str(E0))
    import e0
    return e0


def h600_only():
    """No HGB fit, no replay (even REF), no O5 or C-3R rescore. Read old EC single AP."""
    start = time.monotonic()
    e = replay_lib()
    spec = e.P.read(e.root/'mmd_r38_r39_v16.json')
    e.stems = [p.stem for p in e.Ev.validation_images(e.Ev.checked(e.root, spec['manifest']), e.root)]
    e.gt, _ = e.E.truth_inputs(e.root, spec, e.stems)
    baseline = e.P.read(E0/'inputs.json')
    ep = e.root/'runs/research/ecdet_x_migration_20261209/formal-final-20261209a/final_export/final_ema_h600_raw_top300.json'
    assert sha(ep) == baseline['ecdet_raw_sha'] and spec['truth'] == baseline['truth']
    assert sha(E0/'P2E2.json') == 'df9ffdfc0cac0322655189daa49e9cff671f94be32fb8f70ca154a7fe4df2c48'
    control = e.P.read(E0/'P2E2.json')
    ec, fa = load_raw(ep), load_raw(FA_H)
    assert len(e.stems) == 600 and set(ec) == set(fa) == set(e.stems)
    e.ec = {s: ec[s] for s in e.stems}
    n_ec = sum(map(len, ec.values()))
    assert n_ec == baseline['n_member_rows']
    result = represent(e, {s: fa[s] for s in e.stems}, control['arms']['REF']['single_pct'])
    r = resource.getrusage(resource.RUSAGE_SELF)
    return dict(scope='H600-only representativeness; not G0/G1', order=control['order'], n_fa=sum(map(len, fa.values())),
                n_ec=n_ec, gt=baseline['n_gt'], images=len(e.stems), EC_input_sha=sha(ep), FA_input_sha=sha(FA_H),
                truth=baseline['truth'], protocol=PROTOCOL, replay_sha=sha(E0/'e0.py'), EC_reference_sha=sha(E0/'P2E2.json'),
                measurement=result, cpu_s=r.ru_utime+r.ru_stime, wall_s=time.monotonic()-start,
                peak_kib=r.ru_maxrss, gpu=0, pools=0, new_fits=0)


def suppress(member, mask):
    out = {}
    off = 0
    for s, rows in member.items():
        updated = [replace(r, confidence=.1*r.confidence) if mask[off+i] else r for i, r in enumerate(rows)]
        out[s] = [r for r in updated if r.confidence >= .001]
        off += len(rows)
    assert off == len(mask)
    return out


def compare(a, b, dist):
    changes = {k: np.subtract(a[k], b[k]).tolist() for k in ('all', 'new', 'shared', 'folds')}
    cd = {k: a['classes'][k]-v for k, v in b['classes'].items()}
    dropped = sorted(cd, key=cd.get, reverse=True)[:2]
    return dict(delta_pp=changes, ci95_pp=np.percentile(dist, [2.5, 97.5], axis=0).T.tolist(),
                drop=dropped, without_two_pp=float(np.mean([v for k, v in cd.items() if k not in dropped])))


def pool(e, name, cuts):
    rec = e.P.read(E0/f'{name}.json')
    control = e.old[e.pools[name]]
    job = control['job']
    path = e.historical/e.pools[name]/'predictions.json.gz'
    assert e.C.sha(path) == rec['ref_sha'] == control['prediction_sha256']
    assert job == rec['job'] and job['family'] == [['ECDet', 2.]] and job['tau'] == .001
    saved = e.E.unpack(e.P.read(path))
    folds = [[s for s in e.stems if e.C.STATE['fold'][s] == f] for f in range(5)]
    points, samples = {}, {}
    for arm in ('REF', *ARMS):
        if arm == 'REF':
            pred = {s: saved[s] for s in e.stems}
        else:
            cand = suppress(e.ec, cuts[arm])
            e.C.STATE['candidates']['ECDet'] = cand
            pred = {s: saved[s] if cand[s] == e.ec[s] else e.C.predict((s, job))[1] for s in e.stems}
        pt, samples[arm] = e.pool_scores(pred)
        pts = [100*e.E.metrics({s: e.gt[s] for s in f}, {s: pred[s] for s in f})['mAP50-95'] for f in folds]
        classes = e.E.metrics(e.gt, pred)['per_class']
        points[arm] = dict(**pt, folds=pts, classes={k: 100*v['AP50-95'] for k, v in classes.items()})
        if arm == 'REF':
            assert np.allclose(pt['all'], rec['arms']['REF']['pool_pct']['all'], atol=1e-7, rtol=0)
        print(name, arm, pt['all'][0], flush=True)
    e.C.STATE['candidates']['ECDet'] = e.ec
    diff = {a: compare(points[a], points['REF'], samples[a]-samples['REF']) for a in ARMS}
    rel = compare(points['L5'], points['NATIVE'], samples['L5']-samples['NATIVE'])
    d = diff['L5']['delta_pp']
    eligible = (rel['delta_pp']['all'][0] >= .05 and d['all'][0] >= .05 and d['new'][0] >= 0
                and sum(v > 0 for v in d['folds']) >= 3)
    oracle = rec['arms']['O5']['pool_delta_pp']['all'][0]
    return dict(order=rec['order'], reference=rec['ref_sha'], points_pct=points, versus_ref=diff,
                L5_minus_NATIVE=rel, historical_O5_pp=oracle, capture_ratio=d['all'][0]/oracle, passed=eligible)


def evaluate(e, models, pi, folder):
    # Redirect only the legacy setup manifest. Never write to or rerun a historical job.
    e.out = folder/'legacy-inputs'
    e.out.mkdir()
    shutil.copyfile(E0/'protocol.md', e.out/'protocol.md')
    e.setup()
    rep = e.P.read(BASE/'representative.json')
    assert rep['protocol'] == PROTOCOL and rep['EC_input_sha'] == e.manifest['ecdet_raw_sha']
    assert rep['FA_input_sha'] == sha(FA_H)
    fa = load_raw(FA_H)
    assert set(fa) == set(e.stems)
    f, _, fd = diagnostics({s: fa[s] for s in e.stems}, e.gt, models, pi, e.draws)
    del fa
    ec, cuts, ed = diagnostics(e.ec, e.gt, models, pi, e.draws)
    assert ec['median'] == e.median and ec['rows'] == rep['n_ec'] and f['rows'] == rep['n_fa']
    shift = {a: pair(f['auc'][a]-ec['auc'][a], fd[a]-ed[a]) for a in ed}
    shift['increment'] = pair(f['L5_minus']['NATIVE']['delta']-ec['L5_minus']['NATIVE']['delta'],
                              fd['L5']-fd['NATIVE']-ed['L5']+ed['NATIVE'])
    result = dict(FA=f, EC=ec, FA_minus_EC=shift, G0=g0(ec), representative=rep['measurement'],
                  L5_q='skipped: C-3R close-G1', G1=None, production=False, gpu=0, protocol=PROTOCOL)
    e.C.write(folder/'rows.json', result)
    if not result['G0']['frozen']:
        return dict(**result, verdict='close-G0-single-family')
    result['pools'] = {}
    for name in e.pools:
        result['pools'][name] = pool(e, name, cuts)
        e.C.write(folder/f'{name}.json', result['pools'][name])
    result['G1'] = all(z['passed'] for z in result['pools'].values())
    verdict = ('close-G1' if not result['G1'] else
               'request-only' if result['representative']['passed'] else 'hold-nonrepresentative')
    return dict(**result, verdict=verdict)


def main():
    if not __debug__:
        raise SystemExit('Python checks required')
    if sys.argv[1:] == ['h600-representation']:
        print(json.dumps(h600_only(), indent=2, allow_nan=False))
        return
    if sys.argv[1:] != ['approved-lf-e0']:
        raise SystemExit('No action: select an authorized stage.')
    if not all((BASE/'inputs'/filename).is_file() for filename in ('A.json', 'B.json', 'receipt.json')):
        raise SystemExit('BLOCKED: F_A raw A/B export unavailable; no fit or replay')
    e = replay_lib()
    folder = BASE/'results'
    folder.mkdir()
    start = time.monotonic()
    models, pi, inputs = prepare()
    e.C.write(folder/'training-inputs.json', inputs)
    gc.collect()
    try:
        result = evaluate(e, models, pi, folder)
    except UndefinedAUC as err:
        result = dict(verdict='inconclusive', reason=str(err), gpu=0)
    r = resource.getrusage(resource.RUSAGE_SELF)
    result.update(wall_s=time.monotonic()-start, cpu_s=r.ru_utime+r.ru_stime, peak_kib=r.ru_maxrss)
    e.C.write(folder/'report.json', result)
    print(result['verdict'])


if __name__ == '__main__':
    main()
