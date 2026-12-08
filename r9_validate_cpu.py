"""Validate saved R9 CPU predictions with paired scene resampling and fixed folds.

Fixed algorithms have no fit stage: fold slices are stability checks, not a new
independent test set. Learned rules must supply genuinely out-of-fold predictions.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from random import Random

import numpy as np

from e05_competition_eval import Box, CLASSES, score_competition
from r4b_evaluate import rank_diagnostics, scene_resamples, weighted_ap
import r9_heterogeneous as r9


def rows_file(path):
    with gzip.open(path, 'rt') as f:
        return {n: {s: [Box(int(b[0]), tuple(b[1:5]), float(b[5])) for b in rows] for s, rows in data.items()}
                for n, data in json.load(f).items()}


def weighted_metrics(rank, counts, resamples):
    # Shared precomputed greedy matches; shared strict-recall AP, no new grader.
    out = []
    for weights in resamples:
        ap = np.zeros((12, 10))
        targets = counts @ weights
        for category, (images, matches, ties) in rank.items():
            if not targets[category]:
                continue
            repetitions = weights[images]
            expanded = np.repeat(matches, repetitions, axis=1)
            starts = np.cumsum(repetitions) - repetitions
            for start, length in ties:
                n = repetitions[start]
                if n > 1:
                    left = starts[start]
                    expanded[:, left:left + n * length] = np.tile(matches[:, start:start + length], n)
            ap[category] = [weighted_ap(flags, targets[category]) for flags in expanded]
        out.append([ap.mean(), ap[:, 0].mean(), ap[:, 5].mean(), ap[:, 8].mean(), ap[:, 9].mean()])
    return np.asarray(out)


def validate(args):
    comparison = r9.read(args.source / 'comparison.json')
    if r9.digest(args.source / 'predictions.json.gz') != comparison['prediction_sha256']:
        raise ValueError('Saved prediction hash differs')
    predictions = rows_file(args.source / 'predictions.json.gz')
    truth = rows_file(args.source / 'truth.json.gz')['truth']
    dimensions = r9.read(args.source / 'dimensions.json')
    metrics = comparison['metrics']
    # Bounded follow-up: at most two positive deployable algorithms, picked once.
    selected = args.variants or sorted((n for n in predictions if n not in ('F1', 'RT', 'parent5-control')
                                       and metrics[n]['mAP50-95'] > metrics['F1']['mAP50-95']),
                                      key=lambda n: -metrics[n]['mAP50-95'])[:2]
    if not selected:
        r9.save(args.output, {'status': 'stopped_no_positive_scheme', 'selected': []})
        return
    names = list(dict.fromkeys(['F1', *selected, *([args.secondary_reference] if args.secondary_reference else [])]))
    stems = list(truth)
    scenes = r9.read(r9.SCENES)['scene_groups']
    blocks = defaultdict(list)
    for i, s in enumerate(stems):
        blocks[scenes[s]].append(i)
    scene_names = sorted(blocks)
    groups = [blocks[g] for g in scene_names]
    resamples = scene_resamples(groups, len(stems), args.repeats)
    if args.repeats < 200:
        raise ValueError('At least 200 scene bootstrap draws')
    identity = np.ones(len(stems), dtype=int)
    # Group-balanced folds use scene identity and image count only, no GT/score.
    ordering = scene_names.copy()
    Random(9).shuffle(ordering)
    ordering.sort(key=lambda g: -len(blocks[g]))
    fold_groups = [[] for _ in range(5)]
    fold_sizes = [0] * 5
    for g in ordering:
        f = min(range(5), key=lambda j: fold_sizes[j])
        fold_groups[f].append(g)
        fold_sizes[f] += len(blocks[g])
    folded = {stems[i]: f for f, gs in enumerate(fold_groups) for g in gs for i in blocks[g]}
    by_name = {}
    rank_outputs = {}
    key_order = ('mAP50-95', 'AP50', 'AP75', 'AP90', 'AP95')
    for name in names:
        rank, counts, sizes = rank_diagnostics(truth, predictions[name], dimensions)
        parity = weighted_metrics(rank, counts, [identity])[0]
        if max(abs(parity[j] - metrics[name][k]) for j, k in enumerate(key_order)) > 1e-10:
            raise ValueError(f'Precomputed official greedy/AP parity failed: {name}')
        print(f'R9 official scorer parity verified: {name}', flush=True)
        draws = weighted_metrics(rank, counts, resamples)
        # Leave-one-scene-out is sensitivity only, not 364 independent tests.
        omission = []
        for group in groups:
            weight = identity.copy()
            weight[group] = 0
            omission.append(weight)
        loo = weighted_metrics(rank, counts, omission)
        rank_outputs[name] = (draws, loo)
        by_name[name] = {'size_diagnostic_AP': sizes,
                         'size_geometry_coverage': r9.size_coverage(truth, predictions[name], dimensions)}
    result = {'protocol': 'r9-saved-candidate-stability-v1', 'selected': selected,
              'selection_rule': 'At most two positive fixed algorithms chosen on H600, then conditional stability; not selection-corrected',
              'scope': ('Historical exploratory H600; learned calibration predictions are scene OOF, detector selection remains historical' if comparison['protocol'] == 'r9-scene-oof-quality-v1'
                        else 'Historical exploratory H600; fixed methods not fitted; fold slices are not independent OOF evidence'),
              'bootstrap': {'repeats': args.repeats, 'seed': 20261124, 'scene_groups': len(groups), 'variants': {}},
              'folds': [], 'fold_by_stem': folded, 'by_name': by_name,
              'source_prediction_sha256': comparison['prediction_sha256']}
    absent = Counter()
    count_matrix = np.zeros((12, len(stems)), dtype=int)
    for i, s in enumerate(stems):
        for g in truth[s]:
            count_matrix[g.category, i] += 1
    for sample in resamples:
        absent.update(CLASSES[c] for c in range(12) if (count_matrix @ sample)[c] == 0)
    result['bootstrap']['absent_class_draws'] = dict(absent)
    for name in selected:
        draws = (rank_outputs[name][0] - rank_outputs['F1'][0]) * 100
        loo = (rank_outputs[name][1] - rank_outputs['F1'][1]) * 100
        result['bootstrap']['variants'][name] = {
            k: {'ci95_pp': np.percentile(draws[:, j], [2.5, 97.5]).tolist(),
                'mean_pp': float(draws[:, j].mean()), 'positive_fraction': float((draws[:, j] > 0).mean()),
                'leave_one_scene_out_delta_range_pp': [float(loo[:, j].min()), float(loo[:, j].max())]}
            for j, k in enumerate(key_order)}
    if args.secondary_reference:
        result['bootstrap_vs_secondary_reference'] = {'reference': args.secondary_reference, 'variants': {}}
        for name in selected:
            draws = (rank_outputs[name][0] - rank_outputs[args.secondary_reference][0]) * 100
            result['bootstrap_vs_secondary_reference']['variants'][name] = {
                k: {'ci95_pp': np.percentile(draws[:, j], [2.5, 97.5]).tolist(),
                    'mean_pp': float(draws[:, j].mean()), 'positive_fraction': float((draws[:, j] > 0).mean())}
                for j, k in enumerate(key_order)}
    for fold in range(5):
        ss = [s for s in stems if folded[s] == fold]
        gt = {s: truth[s] for s in ss}
        fold_scores = {n: score_competition(gt, {s: predictions[n][s] for s in ss}) for n in names}
        result['folds'].append({'fold': fold, 'images': len(ss), 'scene_groups': len(fold_groups[fold]),
                               'gt_count': dict(Counter(CLASSES[b.category] for s in ss for b in truth[s])),
                               'metrics': {n: r9.metrics(v) for n, v in fold_scores.items()}})
    novel = set(r9.read(Path('runs/val/mmd-r4-claude-diagnostics/scene_lists.json'))['novel'])
    result['novel_seen'] = {}
    common = set.intersection(*[{b.category for s in stems if (s in novel) == flag for b in truth[s]} for flag in (True, False)])
    for key, flag in [('novel', True), ('seen', False)]:
        ss = [s for s in stems if (s in novel) == flag]
        scores = {n: score_competition({s: truth[s] for s in ss}, {s: predictions[n][s] for s in ss}) for n in names}
        result['novel_seen'][key] = {'images': len(ss), 'common_classes': [CLASSES[c] for c in sorted(common)],
                                      'metrics': {n: r9.metrics(v) for n, v in scores.items()},
                                      'common_class_macro': {n: float(np.mean([v['per_class'][CLASSES[c]]['AP50-95'] for c in common])) for n, v in scores.items()}}
    r9.save(args.output, result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--variants', nargs='+')
    p.add_argument('--secondary-reference')
    p.add_argument('--repeats', type=int, default=200)
    validate(p.parse_args())
