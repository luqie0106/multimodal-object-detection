"""R14 Claude CPU replay: V08 proxy reproduction + RF add/replace controls on cached H600 candidates.

No model inference, no Test1000, no training. Run from repo root: python r14_claude_research.py <phase> (R14_OUT, R14_PROCS env)
Outputs go to runs/val/mmd-r14-claude/ (ledger.json is append-only per case name).
"""
import argparse
import gzip
import json
import multiprocessing as mp
import os
import time
from hashlib import sha256
from pathlib import Path

import numpy as np

from e05_competition_eval import Box, score_competition
from postproc_eval import fuse, submit

OUT = Path(os.environ.get('R14_OUT', 'runs/val/mmd-r14-claude/win'))
PROCS = int(os.environ.get('R14_PROCS', '3'))
RF = {'rf_final': 'runs/val/mmd-r12-rf-native/job-20261128-210723/result/candidates.json.gz',
      'rf_best': 'runs/val/mmd-r12-rf-native/job-20261128-212135/result/candidates.json.gz'}
SHA = {RF['rf_final']: 'afc2e94e017b341907d0b561b46605389bbadae357856c92a29abfc5b83af895',
       RF['rf_best']: 'fa054c9c1d6d3c329f20f497f178349dc7647e0e90e3911fe45f4346caf42227'}
P4B = 'runs/val/mmd-r4b-p0/candidates/{}.json.gz'
NEW = {'r1_1280_flip': '224384cc4b51c7ff2f413d284994a05faeb59a43ad0c9e9aa8a7306b56f672b0',
       'r1_1536': 'c73d42a3e4b6bbe77bcaf4918b91a6d5f398e02d7336bb35aadfd36334c5064d',
       'r1_tiles_2x2': 'a515a73c0d4abebcc9bee5960cb46b866b5e724fc963a9ae53f481acea1ddee8',
       'b2long_1280': 'fca713567273d5110f7deb54b0f6e1b091f8f6b5c8e6ab6c71ef120e17c55487'}
RT_PATH = 'runs/val/mmd-r7-rtdetr-jobs/job-20261126-101940/candidate-export/candidates.json.gz'
RT_SHA = '4263af9034293d800b2ba76678bde7eef52f5bec89c295a3ac9c9357a4237725'
NATIVE_PATH = 'runs/val/mmd-r12-jobs/job-20261127-221714/deim-candidates/native/candidates.json.gz'
NATIVE_SHA = 'f2470b0253c23c6d63f5bbc9f050ed83b372e5451529274824f51dd1cbf17c98'
TRUTH = 'runs/val/mmd-r9b/joint-v1/truth.json.gz'
TRUTH_SHA = '3594c504c0e639baf0ffa68aa3a1f0462392aa50733d4341759e8c129a2cc42d'
CHANNELS = ('a1024', 'b2long_1024', 'a1152', 'b1152', 'b1024_flip', 'a1024_flip', 'r0_1024', 'r1_1280',
            'r1_1280_flip', 'r1_1536', 'r1_tiles_2x2', 'b2long_1280')
F1W = (0.5, 1, 0.5, 1, 1, 0.5, 1, 2, 1, 1, 0.5, 1)  # frozen F1 weights (sum 11); V08 proxy scales by 7/11
V08_PROXY = 0.5465620324  # saved native_nms0.7_w4 mAP50-95 (R14 asset index: 54.6562032%)
D = None
_NMS = {}


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path, expect):
    assert expect is None or sha(path) == expect, path
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        raw = json.load(f)
    return {s: [Box(int(r[0]), tuple(r[1:5]), float(r[5])) for r in rows] for s, rows in raw.items()}


def nms(rows, thr):
    """Class-aware greedy NMS (suppress IoU > thr); same rule as r9_cpu.d2_rt_duplicates_lib.nms."""
    out = []
    for c in {b.category for b in rows}:
        cand = sorted((b for b in rows if b.category == c), key=lambda b: -b.confidence)
        xy = np.array([b.xyxy for b in cand])
        x1 = np.maximum(xy[:, None, 0], xy[None, :, 0]); y1 = np.maximum(xy[:, None, 1], xy[None, :, 1])
        x2 = np.minimum(xy[:, None, 2], xy[None, :, 2]); y2 = np.minimum(xy[:, None, 3], xy[None, :, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        area = (xy[:, 2] - xy[:, 0]) * (xy[:, 3] - xy[:, 1])
        union = area[:, None] + area[None, :] - inter
        m = np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)
        alive = np.ones(len(cand), bool)
        for i in range(len(cand)):
            if alive[i]:
                alive[i + 1:] &= ~(m[i, i + 1:] > thr)
                out.append(cand[i])
    return out


def load():
    from r4b_evaluate import load_history  # verifies the 8 historical caches by SHA against the R3 report
    stems_map, members, _ = load_history()
    d = {'stems': list(stems_map), 'members': dict(members)}
    for name, expect in NEW.items():
        d['members'][name] = read_rows(P4B.format(name), expect)
    assert tuple(d['members']) != () and set(CHANNELS) <= set(d['members'])
    d['channels'] = list(CHANNELS)
    d['weights'] = list(F1W)
    d['rt'] = {s: nms(r, .70) for s, r in read_rows(RT_PATH, RT_SHA).items()}
    d['native'] = read_rows(NATIVE_PATH, NATIVE_SHA)
    for k, p in RF.items():
        d[k] = read_rows(p, SHA[p])
    assert sha(TRUTH) == TRUTH_SHA
    with gzip.open(TRUTH, 'rt') as f:
        raw = json.load(f)['truth']
    d['truth'] = {s: [Box(int(r[0]), tuple(r[1:5]), 1.0) for r in rows] for s, rows in raw.items()}
    for k in ['members', 'rt', 'native', *RF]:
        for v in (d['members'].values() if k == 'members' else [d[k]]):
            assert set(v) == set(d['stems']), k
    return d


def metrics(truth, rows):
    sc = score_competition(truth, rows)
    return {**sc, 'AP90': sc['by_iou']['0.90'], 'AP95': sc['by_iou']['0.95']}


def init_worker():
    global D
    os.environ['OMP_NUM_THREADS'] = '1'
    D = load()


def bank(name, thr=None):
    key = (name, thr)
    if key not in _NMS:
        base = D[name]
        _NMS[key] = base if thr is None else {s: nms(r, thr) for s, r in base.items()}
    return _NMS[key]


def run_case(item):
    name, cfg = item
    t = time.monotonic()
    yolo_scale = cfg.get('yolo', 7) / 11
    yolo = cfg.get('channels', list(D['channels']))
    w_y = [D['weights'][list(D['channels']).index(c)] * yolo_scale for c in yolo]
    banks = [(bank(b, thr), w) for b, thr, w in cfg['hetero']]
    iou_thr = cfg.get('iou', .75)
    out = {}
    for s in D['stems']:
        if cfg.get('hier') and yolo:
            members = [fuse([D['members'][c][s] for c in yolo], iou_thr, w_y)]
            ws = [sum(w_y)] + [w for _, w in banks]
            per = members + [b[s] for b, _ in banks]
        else:
            per = [D['members'][c][s] for c in yolo] + [b[s] for b, _ in banks]
            ws = w_y + [w for _, w in banks]
        out[s] = submit(fuse(per, iou_thr, ws), 0) if len(per) > 1 else submit(per[0], 0)
    m = metrics(D['truth'], out)
    return name, {'config': cfg, 'metrics': {k: m[k] for k in ['mAP50-95', 'mAP50', 'AP75', 'AP90', 'AP95']},
                  'per_class': {c: v['AP50-95'] for c, v in m['per_class'].items()}, 'seconds': time.monotonic() - t}, out


def save_pred(name, rows):
    raw = {s: [[int(b.category), *map(float, b.xywh), float(b.confidence)] for b in r] for s, r in rows.items()}
    (OUT / 'predictions').mkdir(parents=True, exist_ok=True)
    (OUT / 'predictions' / f'{name}.json.gz').write_bytes(gzip.compress(json.dumps(raw, allow_nan=False).encode(), mtime=0))


def run_cases(cases, procs=PROCS):
    OUT.mkdir(parents=True, exist_ok=True)
    ledger_path = OUT / 'ledger.json'
    ledger = json.loads(ledger_path.read_bytes()) if ledger_path.exists() else {}
    todo = [(n, c) for n, c in cases.items() if n not in ledger]
    with mp.get_context('spawn').Pool(procs, initializer=init_worker) as pool:
        for name, rec, rows in pool.imap_unordered(run_case, todo):
            save_pred(name, rows)
            ledger[name] = rec
            ledger_path.write_text(json.dumps(ledger, indent=1) + '\n')
            m = rec['metrics']
            print(f"{name:40s} {100 * m['mAP50-95']:.4f} AP50 {100 * m['mAP50']:.2f} AP75 {100 * m['AP75']:.2f} "
                  f"AP90 {100 * m['AP90']:.2f} AP95 {100 * m['AP95']:.2f} d={100 * (m['mAP50-95'] - V08_PROXY):+.3f}pp "
                  f"{rec['seconds']:.0f}s", flush=True)
    return ledger


def phase_e0():
    """Reproduce V08 proxy + simple RF add/replace/fixed-budget controls (all member weights stated)."""
    N = .7
    c = {}
    c['V08_proxy'] = dict(hetero=[('rt', None, 4), ('native', N, 4)])
    # additive (new member budget): V08 + RF
    for rf in ['rf_final', 'rf_best']:
        for w in [2, 4]:
            c[f'V08+{rf}_w{w}_nms.7'] = dict(hetero=[('rt', None, 4), ('native', N, 4), (rf, N, w)])
        c[f'V08+{rf}_w4_raw'] = dict(hetero=[('rt', None, 4), ('native', N, 4), (rf, None, 4)])
        # replace (fixed budget 15): RF takes DEIM's / RT's slot or both
        c[f'{rf}_replaces_DEIM_nms.7'] = dict(hetero=[('rt', None, 4), (rf, N, 4)])
        c[f'{rf}_replaces_RT_nms.7'] = dict(hetero=[('native', N, 4), (rf, N, 4)])
        c[f'{rf}_replaces_both_w8_nms.7'] = dict(hetero=[(rf, N, 8)])
        c[f'{rf}_only_w4_YOLO7'] = dict(hetero=[(rf, N, 4)])
        # fixed hetero budget 8, three heterogenous members (YOLO7 + 15 total)
        c[f'fixed15_RT2_D2_{rf}4'] = dict(hetero=[('rt', None, 2), ('native', N, 2), (rf, N, 4)])
        c[f'fixed15_RT3_D3_{rf}2'] = dict(hetero=[('rt', None, 3), ('native', N, 3), (rf, N, 2)])
    # both checkpoints of RF
    c['V08+rf_final_w2+rf_best_w2'] = dict(hetero=[('rt', None, 4), ('native', N, 4), ('rf_final', N, 2), ('rf_best', N, 2)])
    c['fixed15_RT2_D2_rfF2_rfB2'] = dict(hetero=[('rt', None, 2), ('native', N, 2), ('rf_final', N, 2), ('rf_best', N, 2)])
    # RF without YOLO (heterogeneous only)
    c['hetero_only_RT_D_rfB_w1'] = dict(channels=[], hetero=[('rt', None, 1), ('native', N, 1), ('rf_best', N, 1)])
    c['hetero_only_RT_D_rfF_w1'] = dict(channels=[], hetero=[('rt', None, 1), ('native', N, 1), ('rf_final', N, 1)])
    ledger = run_cases(c)
    base = ledger['V08_proxy']['metrics']['mAP50-95']
    assert abs(base - V08_PROXY) < 1e-8, base
    print('V08 proxy reproduced', base)


def phase_e1():
    """YOLO budget / hetero weights / WBF IoU / RF NMS sensitivity. Finite, fixed before scores. Final is primary."""
    N = .7
    c = {}
    for rf in ['rf_final', 'rf_best']:
        for y in [0, 3.5, 11]:
            for tag, (a, b, r) in {'444': (4, 4, 4), '224': (2, 2, 4)}.items():
                ch = [] if y == 0 else None
                cfg = dict(yolo=y, hetero=[('rt', None, a), ('native', N, b), (rf, N, r)])
                if ch is not None:
                    cfg['channels'] = ch
                c[f'y{y}_{tag}_{rf}'] = cfg
        for iou in [.65, .70, .80]:
            c[f'iou{iou}_V08+{rf}4'] = dict(iou=iou, hetero=[('rt', None, 4), ('native', N, 4), (rf, N, 4)])
        for thr in [.5, .6, .8, .9]:
            c[f'rfnms{thr}_V08+{rf}4'] = dict(hetero=[('rt', None, 4), ('native', N, 4), (rf, thr, 4)])
    run_cases(c)


def phase_e2():
    """Leave-one-out marginal contribution around V08+RF-Final w4 and fixed15_RT2_D2_RF4 (YOLO families removed whole)."""
    N = .7
    fam = {'A': ['a1024', 'a1152', 'a1024_flip'], 'B': ['b1152', 'b1024_flip'], 'B2': ['b2long_1024', 'b2long_1280'],
           'R0': ['r0_1024'], 'R1': ['r1_1280', 'r1_1280_flip', 'r1_1536', 'r1_tiles_2x2']}
    c = {}
    for rf in ['rf_final', 'rf_best']:
        for base, het in {'V08rf4': [('rt', None, 4), ('native', N, 4), (rf, N, 4)],
                          'F15': [('rt', None, 2), ('native', N, 2), (rf, N, 4)]}.items():
            for f, drop in fam.items():
                ch = [x for x in CHANNELS if x not in drop]
                c[f'loo_{base}_{rf}_noYOLO-{f}'] = dict(channels=ch, yolo=7, hetero=het)
            c[f'loo_{base}_{rf}_noRT'] = dict(hetero=[h for h in het if h[0] != 'rt'])
            c[f'loo_{base}_{rf}_noDEIM'] = dict(hetero=[h for h in het if h[0] != 'native'])
            c[f'loo_{base}_{rf}_noRF'] = dict(hetero=[h for h in het if h[0] != rf])
    run_cases(c)


def phase_stats():
    """Scene-paired bootstrap (200 draws, fixed seed in scene_resamples) for a frozen candidate list. No fitting."""
    from collections import defaultdict
    from r4b_evaluate import rank_diagnostics, scene_resamples
    from r9_validate_cpu import weighted_metrics
    ledger = json.loads((OUT / 'ledger.json').read_bytes())
    names = ['V08_proxy', 'V08+rf_final_w4_nms.7', 'fixed15_RT2_D2_rf_final4', 'y3.5_224_rf_final', 'y3.5_444_rf_final',
             'V08+rf_best_w4_nms.7', 'fixed15_RT2_D2_rf_best4', 'y3.5_224_rf_best', 'loo_F15_rf_final_noYOLO-R1',
             'fixed15_RT2_D2_rfF2_rfB2', 'hetero_only_RT_D_rfF_w1']
    pairs = [(n, 'V08_proxy') for n in names[1:]] + [('fixed15_RT2_D2_rf_final4', 'V08+rf_final_w4_nms.7'),
             ('y3.5_224_rf_final', 'fixed15_RT2_D2_rf_final4'), ('y3.5_224_rf_best', 'fixed15_RT2_D2_rf_best4'),
             ('loo_F15_rf_final_noYOLO-R1', 'fixed15_RT2_D2_rf_final4')]
    with gzip.open(TRUTH, 'rt') as f:
        raw = json.load(f)['truth']
    truth = {s: [Box(int(r[0]), tuple(r[1:5]), 1.0) for r in rows] for s, rows in raw.items()}
    dims = json.loads(Path('runs/val/mmd-r9b/joint-v1/dimensions.json').read_bytes())
    stems = list(truth)
    scene = json.loads(Path('runs/val/mmd-r4a-scene-reviewed.json').read_bytes())['scene_groups']
    novel = set(json.loads(Path('runs/val/mmd-r4-claude-diagnostics/scene_lists.json').read_bytes())['novel'])
    groups = defaultdict(list)
    for i, s in enumerate(stems):
        groups[scene[s]].append(i)
    samples = scene_resamples(list(groups.values()), len(stems), 200)
    largest = sorted(groups, key=lambda g: -len(groups[g]))[:8]
    omissions = []
    for g in largest:
        v = np.ones(len(stems), int)
        v[groups[g]] = 0
        omissions.append(v)
    resamples = [np.ones(len(stems), int), *samples, *omissions]
    keys = ['mAP50-95', 'mAP50', 'AP75', 'AP90', 'AP95']
    tables = {}
    for n in names:
        rows = read_rows(OUT / 'predictions' / f'{n}.json.gz', None)
        rows = {s: rows[s] for s in stems}
        rank, counts, _ = rank_diagnostics(truth, rows, dims)
        tables[n] = weighted_metrics(rank, counts, resamples)
        assert max(abs(tables[n][0, i] - ledger[n]['metrics'][k]) for i, k in enumerate(keys)) < 1e-12, n
    out = {'scene_groups': len(groups), 'repeats': 200, 'pairs': {}}
    for a, b in pairs:
        d = 100 * (tables[a] - tables[b])
        out['pairs'][f'{a} - {b}'] = {
            'point_pp': dict(zip(keys, d[0].tolist())),
            'ci95_pp': {k: np.quantile(d[1:201, i], [.025, .975]).tolist() for i, k in enumerate(keys)},
            'positive_fraction_mAP': float((d[1:201, 0] > 0).mean()),
            'largest_scene_omission_mAP_pp': d[201:, 0].tolist()}
        ns = [s for s in stems if s in novel]
        sh = [s for s in stems if s not in novel]
        sl = {}
        for label, ss in [('novel', ns), ('shared', sh)]:
            vals = []
            for n in (a, b):
                rows = read_rows(OUT / 'predictions' / f'{n}.json.gz', None)
                vals.append(metrics({s: truth[s] for s in ss}, {s: rows[s] for s in ss})['mAP50-95'])
            sl[label] = {'images': len(ss), 'delta_pp': 100 * (vals[0] - vals[1])}
        out['pairs'][f'{a} - {b}']['slices'] = sl
        out['pairs'][f'{a} - {b}']['per_class_pp'] = {c: 100 * (ledger[a]['per_class'][c] - ledger[b]['per_class'][c])
                                                       for c in ledger[a]['per_class']}
    (OUT / 'statistics.json').write_text(json.dumps(out, indent=1) + '\n')
    for k, v in out['pairs'].items():
        lo, hi = v['ci95_pp']['mAP50-95']
        print(f"{k:70s} {v['point_pp']['mAP50-95']:+.3f} [{lo:+.3f},{hi:+.3f}] pos={v['positive_fraction_mAP']:.2f} "
              f"novel {v['slices']['novel']['delta_pp']:+.2f} shared {v['slices']['shared']['delta_pp']:+.2f} "
              f"omit-min {min(v['largest_scene_omission_mAP_pp']):+.2f}", flush=True)


def phase_e3():
    """Hierarchical fusion: 12 YOLO views -> one WBF member, then WBF with RT/DEIM/RF (vs flat). Finite, fixed up front."""
    N = .7
    c = {}
    for rf in ['rf_final', 'rf_best']:
        for y in [3.5, 7]:
            for tag, (a, b, r) in {'444': (4, 4, 4), '224': (2, 2, 4)}.items():
                c[f'hier_y{y}_{tag}_{rf}'] = dict(hier=True, yolo=y, hetero=[('rt', None, a), ('native', N, b), (rf, N, r)])
    run_cases(c)


def phase_nested():
    """Nested scene-fold selection: choose the best config on 4/5 of scene groups, score it on the held-out 1/5.
    Pooled OOF predictions are scored once with the official scorer. Pool = every RF-including weight/budget variant."""
    from collections import defaultdict
    from r4b_evaluate import rank_diagnostics
    from r9_validate_cpu import weighted_metrics
    ledger = json.loads((OUT / 'ledger.json').read_bytes())
    pool = [n for n in ledger if not n.startswith('loo_') and not n.startswith('hetero_only') and '_only_' not in n
            and 'replaces' not in n and not n.startswith('hier_')]
    with gzip.open(TRUTH, 'rt') as f:
        raw = json.load(f)['truth']
    truth = {s: [Box(int(r[0]), tuple(r[1:5]), 1.0) for r in rows] for s, rows in raw.items()}
    dims = json.loads(Path('runs/val/mmd-r9b/joint-v1/dimensions.json').read_bytes())
    stems = list(truth)
    scene = json.loads(Path('runs/val/mmd-r4a-scene-reviewed.json').read_bytes())['scene_groups']
    groups = defaultdict(list)
    for i, s in enumerate(stems):
        groups[scene[s]].append(i)
    order = sorted(groups)
    perm = np.random.default_rng(20261128).permutation(len(order))
    fold_of = np.empty(len(stems), int)
    for rank_, gi in enumerate(perm):
        fold_of[groups[order[gi]]] = rank_ % 5
    masks = []
    for k in range(5):
        masks += [(fold_of != k).astype(int), (fold_of == k).astype(int)]
    tab = {}
    for n in pool:
        rows = read_rows(OUT / 'predictions' / f'{n}.json.gz', None)
        rank, counts, _ = rank_diagnostics(truth, {s: rows[s] for s in stems}, dims)
        tab[n] = weighted_metrics(rank, counts, masks)[:, 0]
        print('table', n, flush=True)
    res = {'pool_size': len(pool), 'folds': [], 'seed': 20261128}
    oof = {}
    for k in range(5):
        tr = {n: tab[n][2 * k] for n in pool}
        best = max(tr, key=tr.get)
        te_best, te_base = tab[best][2 * k + 1], tab['V08_proxy'][2 * k + 1]
        res['folds'].append({'fold': k, 'selected': best, 'train': tr[best], 'test': te_best, 'V08_test': te_base,
                             'test_delta_pp': 100 * (te_best - te_base),
                             'in_sample_delta_pp': 100 * (tr[best] - tab['V08_proxy'][2 * k]), 'images': int((fold_of == k).sum())})
        rows = read_rows(OUT / 'predictions' / f'{best}.json.gz', None)
        for i, s in enumerate(stems):
            if fold_of[i] == k:
                oof[s] = rows[s]
    m = metrics(truth, oof)
    base = metrics(truth, read_rows(OUT / 'predictions' / 'V08_proxy.json.gz', None))
    res['pooled_oof'] = {k: m[k] for k in ['mAP50-95', 'mAP50', 'AP75', 'AP90', 'AP95']}
    res['pooled_oof_delta_pp_vs_V08'] = 100 * (m['mAP50-95'] - base['mAP50-95'])
    res['mean_in_sample_delta_pp'] = float(np.mean([f['in_sample_delta_pp'] for f in res['folds']]))
    res['mean_test_delta_pp'] = float(np.mean([f['test_delta_pp'] for f in res['folds']]))
    (OUT / 'nested.json').write_text(json.dumps(res, indent=1) + '\n')
    for f in res['folds']:
        print(f"fold {f['fold']} n={f['images']} sel={f['selected']:34s} in-sample {f['in_sample_delta_pp']:+.2f} held-out {f['test_delta_pp']:+.2f}")
    print(f"mean in-sample {res['mean_in_sample_delta_pp']:+.3f}  mean held-out {res['mean_test_delta_pp']:+.3f}  "
          f"pooled OOF {100 * m['mAP50-95']:.3f} ({res['pooled_oof_delta_pp_vs_V08']:+.3f}pp vs V08 proxy)", flush=True)


PHASES = {'e3': phase_e3, 'nested': phase_nested, 'stats': phase_stats, 'e0': phase_e0, 'e1': phase_e1, 'e2': phase_e2}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=list(PHASES))
    a = p.parse_args()
    PHASES[a.phase]()  # workers load the candidate banks; the parent only schedules cases


if __name__ == '__main__':
    main()
