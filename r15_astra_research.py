"""Bounded R15 Astra CPU-only fusion study; no image inference or Test inputs."""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
if os.name == 'nt':
    import ctypes
    from ctypes import wintypes
    ctypes.windll.kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    assert ctypes.windll.kernel32.SetPriorityClass(wintypes.HANDLE(-1), 0x4000)

import argparse
from collections import defaultdict
import gc
import importlib.metadata
import sys
from pathlib import Path
import time
sys.path.insert(0, str(Path.cwd()))
import numpy as np
import r14_astra_research as old
import r15_score as protocol
from e05_competition_eval import Box, CLASSES, IOU_THRESHOLDS
from postproc_eval import fuse, submit
from r9_cpu.util import arr, iou_matrix, same_class_iou
from bt1ab_candidate_eval import maximum_matched_count

OUT = Path('runs/val/mmd-r15-astra')
LARGE = Path('runs/val/mmd-r15-jobs/job-20261129-003315/rf-large-1400')
KEYS = list(protocol.KEYS)
TS = [.5, .75, .9, .95]


def save(name, obj):
    old.save(OUT / name, obj)


def record(name, d, rows, config):
    path = OUT / 'predictions' / (name + '.json.gz')
    assert not path.exists(), name
    start = time.monotonic()
    score = protocol.score_metrics(old, d['truth'], rows)
    old.cache(path, rows)
    entry = {'id': name, 'config': config, 'metrics': score,
             'delta_v09_pp': {k: 100 * (score[k] - protocol.V09_METRICS[k]) for k in KEYS},
             'prediction_path': str(path), 'prediction_sha256': old.sha(path),
             'score_seconds': time.monotonic() - start, 'exit_code': 0}
    save('scores/' + name + '.json', entry)
    ledger = old.read(OUT / 'ledger.json') if (OUT / 'ledger.json').exists() else {}
    assert name not in ledger
    ledger[name] = entry
    save('ledger.json', ledger)
    print(name, {k: round(score[k] * 100, 6) for k in KEYS}, flush=True)
    return score


def read_prediction(name):
    return old.unpack(old.read(OUT / 'predictions' / (name + '.json.gz')))


def load_large(d, which='final'):
    report = old.read(LARGE / which / 'report.json')
    assert report['training_images'] == 1400 and not report.get('h600_training_overlap', False)
    path = LARGE / which / 'candidates.json.gz'
    assert old.sha(path) == report['candidate_sha256']
    bank = protocol.read_candidate_rows(path, d['stems'])
    save(which + '_identity.json', {'candidate_path': str(path), 'report': report,
                                  'candidate_hash_verified': True})
    return bank


def baseline():
    d = old.load()
    names, weights = old.components(d, protocol.V09_CONFIG)
    full, result = {}, {}
    for s in d['stems']:
        members = [old.nms(d['banks'][n][s], .7) if n == 'F' else d['banks'][n][s] for n in names]
        full[s] = fuse(members, .75, weights)
        result[s] = submit(full[s], 0)
    expected, reference = protocol.frozen_reference(d['stems'])
    score = record('V09', d, result, protocol.V09_CONFIG)
    protocol.check_reproduction(result, expected, score)
    old.cache(OUT / 'cache/v09_pre_submit.json.gz', full)
    save('reproduction.json', {'passed': True, 'box_parity': True, 'reference': reference,
         'sources': d['sources'], 'metrics': score, 'versions': {p: importlib.metadata.version(p)
         for p in ['numpy', 'scipy', 'scikit-learn', 'ensemble-boxes']}})


def matching_summary(matrix, categories):
    count = []
    for t in TS:
        count.append(maximum_matched_count([list(np.flatnonzero(row >= t)) for row in matrix.T]))
    best = matrix.max(0) if len(matrix) else np.zeros(len(categories))
    return np.asarray(count), best


def diagnose():
    d = old.load()
    d['banks'].pop('B')
    large = load_large(d)
    best_large = load_large(d, 'best')
    baseline = read_prediction('V09')
    full = old.unpack(old.read(OUT / 'cache/v09_pre_submit.json.gz'))
    raw_rd = {n: old.unpack(old.read(d['sources'][n]['candidate']['path'])) for n in ['R', 'D']}
    names = ['V09', 'V09_pre_submit', 'Medium_raw', 'Large_raw', 'Large_n70', 'Large_top100',
             'Large_best_raw', 'old_pool_raw', 'old_pool_n70', 'new_pool_raw', 'new_pool_n70']
    counts = {n: np.zeros(4, int) for n in names}
    hits = {n: [] for n in names}
    rowcounts = defaultdict(int)
    gtmeta = []
    scene = old.read(d['index']['h600']['scene_groups']['path'])['scene_groups']
    oracle_geom, oracle_rank = {}, {}
    classification = defaultdict(lambda: np.zeros(4, int))
    for s in d['stems']:
        raw = sum([raw_rd.get(n, d['banks'][n])[s] for n in d['yolo'] + ['R', 'D', 'F']], [])
        cleaned = sum([d['banks'][n][s] for n in d['yolo'] + ['R', 'D']], []) + old.nms(d['banks']['F'][s], .7)
        ln = old.nms(large[s], .7)
        pools = {'V09': baseline[s], 'V09_pre_submit': full[s], 'Medium_raw': d['banks']['F'][s],
                 'Large_raw': large[s], 'Large_n70': ln, 'Large_top100': submit(large[s], 0),
                 'Large_best_raw': best_large[s], 'old_pool_raw': raw, 'old_pool_n70': cleaned,
                 'new_pool_raw': raw + large[s], 'new_pool_n70': cleaned + ln}
        gt = d['truth'][s]
        cats, gx, _ = arr(gt)
        for j, b in enumerate(gt):
            gtmeta.append({'stem': s, 'gt_index': j, 'class': b.category, 'scene': scene[s],
                           'area': b.xywh[2]*b.xywh[3]})
        for name, rows in pools.items():
            mat = same_class_iou(gt, rows)
            c, q = matching_summary(mat, cats)
            counts[name] += c
            hits[name].extend(q)
            rowcounts[name] += len(rows)
            if name in ['old_pool_raw', 'new_pool_raw']:
                anymat = iou_matrix(arr(rows)[1], gx)
                classification[name] += matching_summary(anymat, cats)[0]
        # Label-access geometry diagnostic: keep V09 class/confidence/cardinality,
        # choose highest same-class GT IoU among local Large + V09 boxes.
        vx = arr(baseline[s])[1]
        lc, lx, _ = arr(large[s])
        near = iou_matrix(vx, lx)
        geom = []
        for i, b in enumerate(baseline[s]):
            choices = [b] + [large[s][j] for j in np.flatnonzero((lc == b.category) & (near[i] >= .5))]
            q = same_class_iou(gt, choices).max(1) if gt else np.zeros(len(choices))
            chosen = choices[int(q.argmax())]
            geom.append(Box(b.category, chosen.xywh, b.confidence))
        oracle_geom[s] = geom
        q = same_class_iou(gt, full[s]).max(1) if gt else np.zeros(len(full[s]))
        oracle_rank[s] = submit([Box(b.category, b.xywh, float(.002 + .997*v)) for b, v in zip(full[s], q)], 0)
    results = {}
    for n in names:
        q = np.asarray(hits[n])
        results[n] = {'rows': rowcounts[n], 'maximum_bipartite_matches': counts[n],
                      'recall': counts[n] / 4028,
                      'per_class_best_iou_coverage': {c: [(q[[m['class']==i for m in gtmeta]] >= t).mean()
                         for t in TS] for i,c in enumerate(CLASSES)}}
    uniqueness = {}
    for a,b in [('Large_raw','old_pool_raw'), ('Large_raw','V09'), ('Medium_raw','Large_raw')]:
        x,y = np.asarray(hits[a])[:,None] >= TS, np.asarray(hits[b])[:,None] >= TS
        uniqueness[a+'--'+b] = {'first_only_GT_coverage_not_matching': (x & ~y).sum(0),
                               'second_only': (y & ~x).sum(0)}
    save('diagnostics.json', {'thresholds': TS, 'results': results, 'uniqueness': uniqueness,
         'class_agnostic_matching': dict(classification), 'gt_count': 4028,
         'warning': 'GT coverage is not one-to-one matching; both are reported separately. Oracles are not deployable.'})
    save('cache/gt_coverage.json', {'gt': gtmeta, 'best_iou': hits})
    record('ORACLE_large_geometry', d, oracle_geom, {'oracle': True, 'fixed': 'V09 labels/scores/top100', 'gate_iou': .5})
    record('ORACLE_v09_ranking', d, oracle_rank, {'oracle': True, 'fixed_geometry': 'V09 pre-submit', 'rank': 'max same-class GT IoU'})
    print('diagnostics complete', flush=True)


def make_folds(d):
    from random import Random
    scene = old.read(d['index']['h600']['scene_groups']['path'])['scene_groups']
    groups = defaultdict(list)
    for s in d['stems']:
        groups[scene[s]].append(s)
    order = sorted(groups)
    Random(1501).shuffle(order)
    order.sort(key=lambda g: -len(groups[g]))
    fold_groups, counts = [[] for _ in range(5)], [0]*5
    for g in order:
        f = min(range(5), key=lambda j: counts[j])
        fold_groups[f].append(g)
        counts[f] += len(groups[g])
    folded = {s: f for f, gs in enumerate(fold_groups) for g in gs for s in groups[g]}
    assert len(folded) == 600 and len(groups) == 364
    save('folds.json', {'seed': 1501, 'fold_by_stem': folded, 'scene_groups': fold_groups,
                        'images': counts, 'uses_labels': False})
    return folded


def features():
    """Features depend only on frozen candidates. Targets are stored separately."""
    d = old.load()
    d['banks'].pop('B')
    large = load_large(d)
    full = old.unpack(old.read(OUT / 'cache/v09_pre_submit.json.gz'))
    folded = make_folds(d)
    families = ['Y', 'R', 'D', 'F', 'L']
    feature_names = ['score', 'logit_score', 'log_area', 'log_aspect', 'cx', 'cy', 'edge',
                     'rank_fraction', 'local_density'] + ['class_'+c for c in CLASSES]
    for n in families:
        feature_names += [n+'_'+k for k in ['iou', 'conf', 'support50', 'support75', 'dx', 'dy', 'dw', 'dh']]
    from array import array
    X, target, metadata, geometry = array('f'), [], [], []
    # Geometry candidate alternatives: unchanged and each source, either raw or
    # halfway interpolation. Matching is label-free same-class maximum IoU >=.5.
    gx, gy, gm = array('f'), [], []
    oracle_all, oracle_rank200 = {}, {}
    for image_id, s in enumerate(d['stems']):
        # Fixed resource/production cap: first 200 score-sorted valid proposals.
        from e05_competition_eval import valid_box
        rows = sorted(filter(valid_box, full[s]), key=lambda b: -b.confidence)[:200]
        full[s] = rows
        vc, vx, vs = arr(rows)
        banks = {'Y': sum([d['banks'][n][s] for n in d['yolo']], []),
                 **{n: d['banks'][n][s] for n in ['R','D','F']}, 'L': large[s]}
        matches, descriptors = {}, []
        for n in families:
            bc, bx, bs = arr(banks[n])
            mat = iou_matrix(vx, bx) * (vc[:,None] == bc[None,:])
            best = mat.argmax(1) if len(bx) else np.zeros(len(rows), int)
            bestiou = mat.max(1) if len(bx) else np.zeros(len(rows))
            matches[n] = [(banks[n][j] if v >= .5 else None) for j,v in zip(best,bestiou)]
            descriptors.append((mat, best, bestiou, bs))
        nearby = iou_matrix(vx, vx) * (vc[:,None] == vc[None,:])
        qmat = same_class_iou(d['truth'][s], rows)
        quality = (qmat.max(1)[:,None] >= np.asarray(IOU_THRESHOLDS)).mean(1)
        oracle_rank200[s] = submit([Box(b.category,b.xywh,float(.002+.997*q))
                                   for b,q in zip(rows,qmat.max(1))],0)
        # Ranking labels use exact score-ordered greedy one-to-one matches at
        # every official threshold; duplicate rows receive no credit.
        order = np.argsort(-vs, kind='stable')
        greedy = np.zeros(len(rows))
        for threshold in IOU_THRESHOLDS:
            used = set()
            for i in order:
                js = np.argsort(-qmat[i], kind='stable')
                j = next((int(j) for j in js if qmat[i,j] >= threshold and j not in used), None)
                if j is not None:
                    used.add(j)
                    greedy[i] += .1
        oracle_rows = []
        submitted = set(submit(rows,0))
        for i,b in enumerate(rows):
            cx,cy,w,h = b.xywh
            f = [b.confidence, np.log(max(b.confidence,1e-6)/max(1-b.confidence,1e-6)),
                 np.log(max(w*h,1e-10)), np.log(max(w,1e-8)/max(h,1e-8)), cx, cy,
                 min(b.xyxy[0], b.xyxy[1], 1-b.xyxy[2], 1-b.xyxy[3]),
                 i/max(len(rows),1), float((nearby[i] >= .3).sum()-1)]
            f += [float(b.category==c) for c in range(12)]
            opts = [b]
            for n,(mat,best,biou,bs) in zip(families, descriptors):
                donor = matches[n][i]
                conf = bs[best[i]] if len(bs) else 0
                offset = (np.asarray(donor.xywh)-b.xywh)/np.array([w,h,w,h]) if donor else np.zeros(4)
                f += [biou[i], conf if donor else 0, float((mat[i]>=.5).sum()),
                      float((mat[i]>=.75).sum()), *offset]
            anchor_id = len(target)
            X.extend(f)
            target.append(greedy[i])
            metadata.append([image_id, i, folded[s]])
            # Geometry alternatives only for the submitted anchors. No top100
            # bottleneck is forced into ranking experiment.
            if b in submitted:
                for source_id,n in enumerate(families):
                    donor = matches[n][i]
                    if donor is None:
                        continue
                    for alpha in [.5, 1.]:
                        xy = tuple((1-alpha)*np.asarray(b.xywh)+alpha*np.asarray(donor.xywh))
                        candidate = Box(b.category, xy, b.confidence)
                        delta = (same_class_iou(d['truth'][s],[candidate]).max() >= np.asarray(IOU_THRESHOLDS)).mean()-quality[i]
                        local = f[21+8*source_id:21+8*(source_id+1)]
                        extra = [float(source_id==j) for j in range(5)] + [alpha] + local
                        gx.extend(f+extra)
                        gy.append(delta)
                        gm.append([anchor_id, source_id, alpha, folded[s]])
                        geometry.append([b.category,*xy,b.confidence])
                        opts.append(candidate)
                qq = same_class_iou(d['truth'][s], opts).max(1)
                oracle_rows.append(opts[int(qq.argmax())])
        oracle_all[s] = submit(oracle_rows,0)
        if image_id%100 == 0:
            print('features', image_id, flush=True)
    old.cache(OUT/'cache/rank200.json.gz',full)
    np.savez(OUT/'cache/features.npz', X=np.asarray(X,np.float32).reshape(-1,len(feature_names)), y=np.asarray(target,np.float32),
             meta=np.asarray(metadata,int), GX=np.asarray(gx,np.float32).reshape(-1,len(feature_names)+14), gy=np.asarray(gy,np.float32),
             gm=np.asarray(gm), geometry=np.asarray(geometry))
    save('feature_schema.json', {'ranking': feature_names, 'geometry_extra': ['source_'+n for n in families]+['alpha']+['donor_'+str(i) for i in range(8)],
         'rows': len(target), 'geometry_rows': len(gy), 'source_order': families,
         'target': 'ranking: mean official greedy TP over 10 IoU thresholds; geometry: local max-GT threshold quality difference',
         'GT_feature_access': False, 'stems': d['stems']})
    record('ORACLE_all_geometry', d, oracle_all, {'oracle': True, 'alternatives': 'V09/Y/R/D/F/L plus halfway',
         'gate_iou': .5, 'fixed_scores': True})
    record('ORACLE_rank200', d, oracle_rank200, {'oracle': True, 'fixed_geometry': 'V09 top200 before submit'})


def learn():
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    d = old.load(members=False)
    config = old.read('mmd_r15_astra_frozen.json')
    save('frozen_config.json', config)
    f = np.load(OUT/'cache/features.npz')
    X, y, meta = f['X'], f['y'], f['meta']
    GX, gy, gm, geometry = f['GX'], f['gy'], f['gm'], f['geometry']
    assert np.isfinite(X).all() and np.isfinite(GX).all()
    proposals = old.unpack(old.read(OUT/'cache/rank200.json.gz'))
    base = read_prediction('V09')
    fold_by_stem = old.read(OUT/'folds.json')['fold_by_stem']
    names = ['OOF_quality_rank', 'OOF_rank_no_large', 'OOF_geometry', 'OOF_geometry_no_large']
    oof = {n: {} for n in names}
    rank_predictions = np.empty(len(X))
    rank_no_large = np.empty(len(X))
    geometry_predictions = np.empty(len(GX))
    models = OUT/'models'
    models.mkdir(exist_ok=True)
    fold_scores = {}
    choice_counts = defaultdict(int)
    for fold in range(5):
        train, test = meta[:,2] != fold, meta[:,2] == fold
        gtrain, gtest = gm[:,3] != fold, gm[:,3] == fold
        train_scenes = set(old.read(OUT/'folds.json')['scene_groups'][fold])
        assert all(fold_by_stem[d['stems'][int(i)]] != fold for i in meta[train,0])
        rc = config['ranking']
        reg = HistGradientBoostingRegressor(**{k: rc[k] for k in ['loss','max_iter','max_leaf_nodes',
                'learning_rate','min_samples_leaf','l2_regularization','early_stopping','random_state']})
        reg.fit(X[train], y[train])
        rank_predictions[test] = reg.predict(X[test])
        joblib.dump(reg, models/f'ranking_fold{fold}.joblib', compress=3)
        reg_without = HistGradientBoostingRegressor(**reg.get_params())
        reg_without.fit(X[train,:-8],y[train])
        rank_no_large[test] = reg_without.predict(X[test,:-8])
        joblib.dump(reg_without, models/f'ranking_no_large_fold{fold}.joblib', compress=3)
        scaler = StandardScaler().fit(GX[gtrain])
        ridge = Ridge(alpha=config['geometry']['alpha'], solver='cholesky')
        ridge.fit(scaler.transform(GX[gtrain]), gy[gtrain])
        geometry_predictions[gtest] = ridge.predict(scaler.transform(GX[gtest]))
        save(f'models/geometry_fold{fold}.json', {'mean': scaler.mean_, 'scale': scaler.scale_,
             'coef': ridge.coef_, 'intercept': float(ridge.intercept_), 'alpha': ridge.alpha,
             'train_rows': int(gtrain.sum()), 'validation_rows': int(gtest.sum())})
        joblib.dump((scaler,ridge), models/f'geometry_fold{fold}.joblib', compress=3)
        test_stems = [s for s in d['stems'] if fold_by_stem[s]==fold]
        # Select geometry per anchor without reading labels or validation scores.
        choices = {n: {} for n in names[2:]}
        for j in np.flatnonzero(gtest):
            anchor,source,alpha,_ = gm[j]
            anchor = int(anchor)
            gain = float(geometry_predictions[j])
            for n in names[2:]:
                if n.endswith('no_large') and int(source)==4:
                    continue
                previous = choices[n].get(anchor)
                if gain > config['geometry']['minimum_predicted_gain'] and (previous is None or gain > previous[0]):
                    choices[n][anchor] = (gain,j)
        for s in test_stems:
            image_id = d['stems'].index(s)
            ids = np.flatnonzero(meta[:,0]==image_id)
            rows = proposals[s]
            assert len(ids)==len(rows)
            scores = np.clip(rank_predictions[ids],.001001,1-1e-12)
            oof[names[0]][s] = submit([Box(b.category,b.xywh,float(q+1e-12*b.confidence))
                                       for b,q in zip(rows,scores)],0)
            scores_without = np.clip(rank_no_large[ids],.001001,1-1e-12)
            oof[names[1]][s] = submit([Box(b.category,b.xywh,float(q+1e-12*b.confidence))
                                       for b,q in zip(rows,scores_without)],0)
            for n in names[2:]:
                replaced = []
                for local,b in enumerate(rows[:len(base[s])]):
                    assert b==base[s][local]
                    choice = choices[n].get(int(ids[local]))
                    if choice is not None:
                        j=choice[1]
                        r=geometry[j]
                        replaced.append(Box(int(r[0]),tuple(r[1:5]),float(r[5])))
                        choice_counts[n+':'+str(int(gm[j,1]))] += 1
                    else:
                        replaced.append(b)
                oof[n][s] = replaced
        fold_scores[str(fold)] = {'train_scenes': 364-len(train_scenes), 'test_scenes': len(train_scenes),
                                 'train_rows': int(train.sum()), 'test_rows': int(test.sum()), 'results': {}}
        for n,bank in [('V09',base)] + [(n,oof[n]) for n in names]:
            truth = {s:d['truth'][s] for s in test_stems}
            pred = {s:bank[s] for s in test_stems}
            sc = protocol.score_metrics(old,truth,pred)
            fold_scores[str(fold)]['results'][n] = sc
            old.cache(OUT/f'fold_predictions/fold{fold}/{n}.json.gz',pred)
        save('fold_results.json',fold_scores)
        print('fold complete',fold,flush=True)
        del reg,reg_without,ridge,scaler
        gc.collect()
    np.savez(OUT/'cache/oof_model_outputs.npz',ranking=rank_predictions,rank_no_large=rank_no_large,geometry=geometry_predictions)
    save('geometry_choices.json', dict(choice_counts))
    for n in names:
        pred = {s:oof[n][s] for s in d['stems']}
        record(n,d,pred,{'frozen_config_sha256':old.sha('mmd_r15_astra_frozen.json'),
               'outer_folds':5,'fit': 'scene-disjoint OOF', 'algorithm': n,
               'limitation':'Detector/architecture and historical H600 selection bias remains'})


def statistics():
    from r4b_evaluate import rank_diagnostics, scene_resamples
    from r9_validate_cpu import weighted_metrics
    d = old.load(members=False)
    ledger = old.read(OUT/'ledger.json')
    # Primary ranking and its pre-frozen source ablation always receive paired
    # inference. Geometry receives expensive resampling only if positive.
    names = ['V09','OOF_quality_rank','OOF_rank_no_large']
    names += [n for n in ['OOF_geometry','OOF_geometry_no_large']
              if ledger[n]['delta_v09_pp']['mAP50-95'] > 0]
    scene = old.read(d['index']['h600']['scene_groups']['path'])['scene_groups']
    groups = defaultdict(list)
    for i,s in enumerate(d['stems']):
        groups[scene[s]].append(i)
    order = sorted(groups)
    samples = scene_resamples([groups[g] for g in order],600,300)
    identity = np.ones(600,int)
    largest = sorted(order,key=lambda g:-len(groups[g]))[:8]
    omissions = []
    for g in largest:
        w=identity.copy()
        w[groups[g]]=0
        omissions.append(w)
    tables, summaries = {}, {}
    novel = {s.casefold() for s in old.read(d['index']['h600']['scene_slices']['path'])['novel']}
    for n in names:
        bank=read_prediction(n)
        rank,counts,sizes=rank_diagnostics(d['truth'],bank,d['dims'])
        table=weighted_metrics(rank,counts,[identity,*samples,*omissions])
        assert max(abs(table[0,i]-ledger[n]['metrics'][k]) for i,k in enumerate(KEYS)) < 1e-12
        tables[n]=table
        summaries[n]={'size_diagnostic':sizes,'slices':{}}
        for label,flag in [('novel',True),('shared',False)]:
            ss=[s for s in d['stems'] if (s.casefold() in novel)==flag]
            sc=protocol.score_metrics(old,{s:d['truth'][s] for s in ss},{s:bank[s] for s in ss})
            summaries[n]['slices'][label]={'images':len(ss),'metrics':sc}
        print('statistics',n,flush=True)
    pairs={}
    for a,b in [(n,'V09') for n in names if n!='V09']+[('OOF_quality_rank','OOF_rank_no_large')]:
        delta=100*(tables[a]-tables[b])
        pairs[a+'--'+b]={'point_delta_pp':dict(zip(KEYS,delta[0])),
            'bootstrap':{k:{'ci95_pp':np.quantile(delta[1:301,i],[.025,.975]),
                            'positive_fraction':float((delta[1:301,i]>0).mean())} for i,k in enumerate(KEYS)},
            'largest_scene_omissions':{g:dict(zip(KEYS,delta[301+j])) for j,g in enumerate(largest)},
            'per_class_delta_pp':{c:100*(ledger[a]['metrics']['per_class'][c]['AP50-95']-
                  ledger[b]['metrics']['per_class'][c]['AP50-95']) for c in CLASSES}}
    save('statistics.json',{'scene_groups':364,'repeats':300,'seed':20261124,'summaries':summaries,
         'pairs':pairs,'limits':'Conditional on fixed OOF fits and historical H600 choices, not fresh blind data or bootstrap refitting.',
         'bootstrap_absent_class_draws':{c:sum(int((counts@w)[i]==0) for w in samples) for i,c in enumerate(CLASSES)}})


def verify():
    """Bounded causal checks and audit, not additional parameter selection."""
    import joblib
    d=old.load(members=False)
    baseline=read_prediction('V09')
    large=load_large(d)
    folds=old.read(OUT/'folds.json')['fold_by_stem']
    scene=old.read(d['index']['h600']['scene_groups']['path'])['scene_groups']
    assert all(len({folds[s] for s in d['stems'] if scene[s]==g})==1 for g in {scene[s] for s in d['stems']})
    data=np.load(OUT/'cache/features.npz')
    outputs=np.load(OUT/'cache/oof_model_outputs.npz')
    checks={}
    for fold in range(5):
        ids=np.flatnonzero(data['meta'][:,2]==fold)[::97]
        model=joblib.load(OUT/f'models/ranking_fold{fold}.joblib')
        diff=np.max(np.abs(model.predict(data['X'][ids])-outputs['ranking'][ids]))
        params=old.read(OUT/f'models/geometry_fold{fold}.json')
        gi=np.flatnonzero(data['gm'][:,3]==fold)[::97]
        z=(data['GX'][gi].astype(float)-np.asarray(params['mean']))/np.asarray(params['scale'])
        gd=np.max(np.abs(z@np.asarray(params['coef'])+params['intercept']-outputs['geometry'][gi]))
        assert diff < 1e-12 and gd < 1e-5
        checks[str(fold)]={'ranking_saved_model_max_error':float(diff),'geometry_json_replay_max_error':float(gd)}
    # Two fixed counterfactuals isolate the observable Large geometry effect:
    # exactly one nearest same-class donor per V09 box, same >=.5 gate already
    # frozen for OOF; preserve every class/score, no refitting or threshold sweep.
    banks={n:{} for n in ['mechanism_Large_raw_geometry','mechanism_Large_half_geometry']}
    change_records=[]
    for s in d['stems']:
        vc,vx,_=arr(baseline[s]);lc,lx,_=arr(large[s])
        mat=iou_matrix(vx,lx)*(vc[:,None]==lc[None,:])
        best=mat.argmax(1)
        for n,alpha in [('mechanism_Large_raw_geometry',1.),('mechanism_Large_half_geometry',.5)]:
            rows=[]
            for i,b in enumerate(baseline[s]):
                donor=large[s][best[i]] if mat[i,best[i]]>=.5 else b
                xy=tuple((1-alpha)*np.asarray(b.xywh)+alpha*np.asarray(donor.xywh))
                rows.append(Box(b.category,xy,b.confidence))
            banks[n][s]=rows
        gt=d['truth'][s]
        a=same_class_iou(gt,baseline[s]).max(1)
        b=same_class_iou(gt,banks['mechanism_Large_raw_geometry'][s]).max(1)
        for i,row in enumerate(baseline[s]):
            if a[i]>=.5 or b[i]>=.5:
                change_records.append({'stem':s,'scene':scene[s],'class':row.category,'rank':i,
                    'score':row.confidence,'area':row.xywh[2]*row.xywh[3],
                    'v09_iou':float(a[i]),'large_donor_iou':float(b[i]),'delta_iou':float(b[i]-a[i])})
    for n,bank in banks.items():
        record(n,d,bank,{'purpose':'post-OOF causal diagnostic, not parameter selection',
                        'fixed':'V09 labels/confidence/top100','donor':'nearest same-class raw Large Final',
                        'gate':.5,'alpha':1. if 'raw' in n else .5})
    save('failure_examples.json', {'largest_gains':sorted(change_records,key=lambda x:-x['delta_iou'])[:30],
          'largest_losses':sorted(change_records,key=lambda x:x['delta_iou'])[:30],
          'warning':'GT-nearest IoU analysis, not independent AP contributions; samples not cherry-picked for model choice'})
    # Paired anchor geometry evidence removes model-specific confidence ranking.
    strata={}
    for label,records in [('all',change_records)]+[(c,[r for r in change_records if r['class']==i]) for i,c in enumerate(CLASSES)]+[
        (name,[r for r in change_records if lo<=r['area']<hi]) for name,lo,hi in [('small',0,.001),('medium',.001,.01),('large',.01,2)]]:
        va=np.array([r['v09_iou'] for r in records]);la=np.array([r['large_donor_iou'] for r in records])
        strata[label]={'anchors':len(records),'mean_iou_change':float((la-va).mean()) if len(records) else None,
                       'large_only_threshold_hits':[((la>=t)&(va<t)).sum() for t in TS],
                       'v09_only_threshold_hits':[((va>=t)&(la<t)).sum() for t in TS]}
    save('geometry_strata.json',{'thresholds':TS,'strata':strata,'warning':'Anchors can refer to duplicate GT; not bipartite recall'})
    public={}
    for which in ['final','best']:
        report=old.read(LARGE/(which+'-score')/'report.json')
        public[which]={'report_sha256':old.sha(LARGE/(which+'-score')/'report.json'),
                       'results':report['results'],'checkpoint_selection_bias':which=='best'}
    save('public_controls.json',public)
    save('verification.json',{'scene_disjoint':True,'saved_model_replay':checks,'uses_test':False,
         'num_folds':5,'prediction_coverage':{n:len(read_prediction(n)) for n in old.read(OUT/'ledger.json')},
         'exit_code':0})


def process_resources():
    result = {}
    if os.name=='nt':
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)] + [
                (n,ctypes.c_size_t) for n in ['PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage',
                 'QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage']]
        c=Counters()
        c.cb=ctypes.sizeof(c)
        ctypes.windll.psapi.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
        assert ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(-1),ctypes.byref(c),c.cb)
        result={'peak_working_set_bytes':c.PeakWorkingSetSize,'working_set_bytes':c.WorkingSetSize}
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=['baseline', 'diagnose', 'features', 'learn', 'statistics', 'verify'])
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t, cpu = time.monotonic(), time.process_time()
    globals()[args.phase]()
    save('resources/' + args.phase + '.json', {'wall_seconds': time.monotonic()-t,
         'cpu_seconds': time.process_time()-cpu, 'pid': os.getpid(), 'threads': 1,
         'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES'], 'exit_code': 0, **process_resources()})


if __name__ == '__main__':
    main()
