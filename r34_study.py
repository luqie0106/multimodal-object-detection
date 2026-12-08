"""Bounded R34 training-internal candidate study. No fitting, Oracle or Test access.

Reuses the completed fixed-slot evaluation and compares two mechanisms only:
retain old X + full X at 4 each, or share the original X weight 2+2.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import time

import r15_score as P


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    P.configure_cpu_environment()
    import r32_astra as M
    import r33_score as S
    import r34_evaluate as E
    from r34_production_fusion import ARMS, streams
    from r38_r39_credit import credited
    from r38_r39_evaluate import quality, coverage
    from r9_cpu.util import arr, iou_matrix, same_class_iou, spearman
    import numpy as np

    start = time.monotonic()
    M.psutil.Process().nice(M.psutil.BELOW_NORMAL_PRIORITY_CLASS)
    args.output.mkdir(parents=True, exist_ok=False)
    original = P.read(args.evaluation / 'report.json')
    if original['protocol'] != 'r34-h600-x-slot-diagnostic-v1' or original['exit_code'] != 0:
        raise ValueError('Need completed R34 fixed-slot diagnostic')
    pins = {}

    def check(path, digest):
        pins[str(path)] = M.require_hash(path, digest)

    for path, digest in original['verified_sha256'].items():
        check(path, digest)
    _, manifest = P.manifest_context()
    report, bank, endpoint = E.verify_export(M, Path('runs/ops/r34-x-full/endpoint'), manifest)
    if endpoint != original['endpoint']:
        raise ValueError('Primary endpoint identity differs')
    d, stems, truth, names, weights, local = M.base()
    fid, _ = M.folds(d)
    heads = S.load_heads(M, check)
    witnesses, _ = M.witness_inputs(stems)
    old = P.read_candidate_rows(S.R28 / 'final/candidates.json.gz', stems)
    base, base_rec = S.load_reference(M, check, 'V16', stems)
    cases = {'baseline': base}
    for name, record in original['results'].items():
        path = args.evaluation / (name + '.json.gz')
        check(path, record['prediction_sha256'])
        cases['replace' if name == 'R34' else name] = M.R.unpack(P.read(path))
    cases.update(add4={}, share2={})
    weights = [*weights, .5, .5, 4]
    qs = defaultdict(list)
    confidence = defaultdict(list)
    pairs = []
    overlap = defaultdict(lambda: np.zeros(4, dtype=int))
    top_ranks = defaultdict(list)
    new_nms = {}
    input_unique = {str(t): dict(raw=0, nms=0, retained={a: 0 for a in ARMS}) for t in (.5, .75, .9, .95)}
    with M.threadpool_limits(limits=2):
        for i, s in enumerate(stems):
            if i % 50 == 0:
                M.H.safe_memory()
            gt = truth[s]
            cross = M.base_per(d, s, names, local) + [M.R.nms(b[s], .7) for b in witnesses]
            nx, no = M.R.nms(bank[s], .7), M.R.nms(old[s], .7)
            new_nms[s] = nx
            per = [*cross, no]
            q = {'old_raw': quality(gt, old[s]), 'old_nms': quality(gt, no),
                 'new_raw': quality(gt, bank[s]), 'new_nms': quality(gt, nx),
                 'old_input': quality(gt, sum(per, [])),
                 'baseline': quality(gt, base[s])}
            for arm in ARMS:
                members, ww = streams(per, weights, nx, arm)
                full = M.fuse(members, .75, ww)
                final = credited(full, cross[-2], cross[-1], heads[fid[i]])
                if arm == 'replace':
                    if final != cases[arm][s]:
                        raise ValueError('Production interface differs from primary replacement: ' + s)
                else:
                    cases[arm][s] = final
                q[arm] = quality(gt, final)
                q[arm + '_full'] = quality(gt, full)
                q[arm + '_pre200'] = quality(gt, M.pretop(full))
            for key, values in q.items():
                qs[key].extend(values.tolist())
            for t in (.5, .75, .9, .95):
                raw_new = (q['old_input'] < t) & (q['new_raw'] >= t)
                new = raw_new & (q['new_nms'] >= t)
                r = input_unique[str(t)]
                r['raw'] += int(raw_new.sum()); r['nms'] += int(new.sum())
                for arm in ARMS:
                    r['retained'][arm] += int((new & (q[arm] >= t)).sum())
            for key, source in [('old', no), ('new', nx)]:
                rows = sorted(source, key=lambda b: -b.confidence)
                matrix = same_class_iou(gt, rows)
                best = matrix.max(1) if len(gt) else np.zeros(len(rows))
                confidence[key].extend((b.confidence, float(v), rank) for rank, (b, v) in enumerate(zip(rows, best)))
                for t in (.75, .9, .95):
                    for j in range(len(gt)):
                        hits = np.where(matrix[:, j] >= t)[0]
                        top_ranks[key + str(t)].append(int(hits[0]) + 1 if len(hits) else 301)
            c, x, p = arr(nx); cc, xx, pp = arr(no)
            mat = iou_matrix(x, xx) * (c[:, None] == cc[None, :])
            if len(nx) and len(no):
                for key, rows, m in [('new_to_old', nx, mat), ('old_to_new', no, mat.T)]:
                    high = np.array([b.confidence >= .05 for b in rows])
                    best = m.max(1)
                    overlap[key] += [int(high.sum()), int((high & (best >= .5)).sum()),
                                     int((high & (best >= .75)).sum()), int((high & (best >= .9)).sum())]
                for j, k in enumerate(mat.argmax(1)):
                    if p[j] >= .05 and mat[j, k] >= .5:
                        pairs.append((p[j], pp[k], mat[j, k]))

        results = {'baseline': base_rec}
        results.update({('replace' if k == 'R34' else k): v for k, v in original['results'].items()})
        for arm in ('add4', 'share2'):
            path = args.output / (arm + '.json.gz')
            M.R.cache(path, cases[arm])
            results[arm] = dict(metrics=P.score_metrics(M.R, truth, cases[arm]), prediction_sha256=P.sha(path),
                                prediction_path=str(path), rows=sum(map(len, cases[arm].values())))
        # Coverage by original pixel area is a descriptive size diagnostic, not COCO APs.
        size = coverage(truth, d['dims'], {**cases, 'old_native_nms': {s: M.submit(M.R.nms(old[s], .7), 0) for s in stems}})

    q = {k: np.array(v) for k, v in qs.items()}
    def transition(a, b):
        return {str(t): dict(old=int((q[a] >= t).sum()), new=int((q[b] >= t).sum()),
                             gained=int(((q[a] < t) & (q[b] >= t)).sum()),
                             lost=int(((q[a] >= t) & (q[b] < t)).sum())) for t in (.5, .75, .9, .95)}
    distributions = {}
    for key, values in confidence.items():
        v = np.array(values)
        bands = {}
        for low, high in [(0, .001), (.001, .01), (.01, .05), (.05, .1), (.1, .5), (.5, 1.000001)]:
            mask = (v[:, 0] >= low) & (v[:, 0] < high)
            bands[f'{low}-{min(high, 1)}'] = {'rows': int(mask.sum()),
                'gt_overlap_fraction': {str(t): float((v[mask, 1] >= t).mean()) if mask.any() else None for t in (.5, .75, .9, .95)}}
        distributions[key] = {'rows': len(values), 'score_quantiles_0_25_50_75_90_99_100': np.quantile(v[:, 0], [0, .25, .5, .75, .9, .99, 1]).tolist(),
                              'bins': bands, 'score_iou_spearman_ge05': spearman(v[v[:, 0] >= .05, 0], v[v[:, 0] >= .05, 1])}
    pairs = np.array(pairs)
    out = dict(protocol='r34-bounded-production-study-v1', utc=datetime.now(timezone.utc).isoformat(),
        training_overlap=True, independent_generalization=False, head_fits=0, variants=['replace', 'add4', 'share2'],
        primary_evaluation=str(args.evaluation), primary_sha256=P.sha(args.evaluation / 'report.json'), endpoint=endpoint,
        results=results, delta_vs_V16_pp={a: E.delta(P.KEYS, results[a]['metrics'], base_rec['metrics']) for a in ARMS},
        coverage=size, new_vs_actual_V16_input=input_unique,
        transitions={'old_to_new_native': transition('old_nms', 'new_nms'),
                     **{'V16_to_' + a: transition('baseline', a) for a in ARMS},
                     **{a + '_full_to_final': transition(a + '_full', a) for a in ARMS}},
        native_gt_iou_pearson=float(np.corrcoef(q['old_nms'], q['new_nms'])[0, 1]),
        native_gt_iou_spearman=spearman(q['old_nms'], q['new_nms']),
        candidate_overlap_ge05={k: dict(zip(['rows', 'match50', 'match75', 'match90'], map(int, v))) for k, v in overlap.items()},
        matched_score_pairs=dict(rows=len(pairs), spearman=spearman(pairs[:, 0], pairs[:, 1]),
                                new_minus_old_median=float(np.median(pairs[:, 0] - pairs[:, 1]))),
        confidence=distributions,
        first_correct_rank={k: {'top10': sum(x <= 10 for x in v), 'top100': sum(x <= 100 for x in v),
                                'any': sum(x <= 300 for x in v)} for k, v in top_ranks.items()},
        verified_sha256=pins, source_sha256={n: P.sha(n) for n in ('r34_study.py', 'r34_production_fusion.py', 'r38_r39_credit.py', 'r38_r39_evaluate.py')},
        seconds=time.monotonic() - start, exit_code=0,
        interpretation='All new-model H600 comparisons are training-internal. GT-wise coverage is not one-to-one recall or attainable AP. Correlations/score-bin overlap are descriptive, not calibration or independent evidence.')
    P.write(args.output / 'report.json', out)
    print(args.output / 'report.json')


if __name__ == '__main__':
    main()
