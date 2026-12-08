"""Targeted paired scene statistics for the single worthwhile F1 TTA replacement."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from e05_competition_eval import CLASSES, score_competition
from r4b_evaluate import rank_diagnostics, scene_resamples, weighted_ap
from r9_validate_cpu import rows_file
from r4b_collect_candidates import digest
from r7_11m_complement import load_rows
from r9_cpu.d2_rt_duplicates_lib import nms
from r8_e0 import hits
from e05_competition_eval import top_predictions

NAMES = ('F1', 'F1-delete-R1_TTA_subset', 'F1-replace-R1_TTA_subset-with-YOLO26')
COMMON = [i for i, c in enumerate(CLASSES) if c not in ('boat', 'ball', 'tricycle')]
METRICS = ('mAP50-95', 'AP50', 'AP75', 'AP90', 'AP95', 'macro9')


def sampled_metrics(rank, counts, draws):
    result = []
    for weights in draws:
        ap = np.zeros((12, 10))
        targets = counts @ weights
        for category, (images, matches, ties) in rank.items():
            if not targets[category]:
                continue
            repeats = weights[images]
            expanded = np.repeat(matches, repeats, axis=1)
            starts = np.cumsum(repeats) - repeats
            for start, length in ties:
                n = repeats[start]
                if n > 1:
                    left = starts[start]
                    expanded[:, left:left + n * length] = np.tile(matches[:, start:start + length], n)
            ap[category] = [weighted_ap(flags, targets[category]) for flags in expanded]
        result.append([ap.mean(), ap[:, 0].mean(), ap[:, 5].mean(),
                       ap[:, 8].mean(), ap[:, 9].mean(), ap[COMMON].mean()])
    return np.asarray(result)


def run(a):
    if a.output.exists():
        raise FileExistsError(a.output)
    cases = rows_file(a.predictions)
    truth = rows_file(Path('runs/val/mmd-r9b/joint-v1/truth.json.gz'))['truth']
    dims = json.loads(Path('runs/val/mmd-r9b/joint-v1/dimensions.json').read_bytes())
    mapping_path = Path('runs/val/mmd-r4a-scene-reviewed.json')
    mapping = json.loads(mapping_path.read_bytes())['scene_groups']
    stems = list(truth)
    by_scene = defaultdict(list)
    for i, s in enumerate(stems):
        by_scene[mapping[s]].append(i)
    blocks = list(by_scene.values())
    draws = scene_resamples(blocks, len(stems), a.repeats)
    # Target only the eight largest scene omissions, as a bounded concentration check.
    largest = sorted(by_scene, key=lambda s: (-len(by_scene[s]), str(s)))[:8]
    omissions = []
    for scene in largest:
        w = np.ones(len(stems), dtype=int); w[by_scene[scene]] = 0; omissions.append(w)
    weights = [np.ones(len(stems), dtype=int), *draws, *omissions]
    tables, sizes, point, counts = {}, {}, {}, None
    for name in NAMES:
        rows = {s: cases[name][s] for s in stems}
        rank, count, size = rank_diagnostics(truth, rows, dims)
        tables[name] = sampled_metrics(rank, count, weights)
        sizes[name] = size
        point[name] = score_competition(truth, rows)
        expected = point[name]
        expected_metrics = [expected['mAP50-95'], expected['mAP50'], expected['AP75'],
            expected['by_iou']['0.90'], expected['by_iou']['0.95'],
            np.mean([expected['per_class'][CLASSES[i]]['AP50-95'] for i in COMMON])]
        if np.max(np.abs(tables[name][0] - expected_metrics)) > 1e-12:
            raise ValueError('Weighted official ranking does not reproduce direct scorer')
        counts = count
        print('Prepared official matches:', name, flush=True)
    replacement = NAMES[-1]
    comparisons = {}
    for base in NAMES[:2]:
        delta = (tables[replacement] - tables[base]) * 100
        comparisons[base] = {
            'point_delta_pp': dict(zip(METRICS, map(float, delta[0]))),
            'paired_scene_bootstrap': {metric: {
                'ci95_pp': np.quantile(delta[1:a.repeats+1, j], [.025, .975]).tolist(),
                'positive_fraction': float((delta[1:a.repeats+1, j] > 0).mean())}
                for j, metric in enumerate(METRICS)},
            'largest_scene_omission_delta_pp': {str(scene): dict(zip(METRICS, map(float,
                delta[1+a.repeats+i]))) for i, scene in enumerate(largest)},
            'per_class_delta_pp': {c: 100 * (point[replacement]['per_class'][c]['AP50-95'] -
                point[base]['per_class'][c]['AP50-95']) for c in CLASSES}}
    count_matrix = np.asarray([counts @ w for w in draws])
    raw26_path = Path('runs/val/mmd-r8-night/job-20261126-180528/yolo26-candidates/candidates.json.gz')
    rawrt_path = Path('runs/val/mmd-r9-cache/rt-export/candidates.json.gz')
    raw26 = load_rows(raw26_path, stems)
    rawrt = load_rows(rawrt_path, stems)
    enhanced = rows_file(Path('runs/val/mmd-r9b/joint-v1/predictions.json.gz'))['flat-w4']
    bounded26 = {s: top_predictions(raw26[s]) for s in stems}
    boundedrt = {s: top_predictions(nms(rawrt[s], .7)) for s in stems}
    coverage = {}
    for threshold in (.5, .75, .9, .95):
        counts_by = defaultdict(int)
        for s, gt in truth.items():
            sets = {name: hits(gt, rows[s], threshold, unique=True) for name, rows in
                    {'F1': cases['F1'], 'RT': boundedrt, 'YOLO26': bounded26,
                     'enhanced': enhanced}.items()}
            novel = sets['YOLO26'] - (sets['F1'] | sets['RT'])
            counts_by['ground_truth'] += len(gt)
            counts_by['missed_by_F1_and_RT'] += len(gt) - len(sets['F1'] | sets['RT'])
            counts_by['YOLO26_exclusive_vs_F1_and_RT'] += len(novel)
            counts_by['exclusive_already_recovered_by_enhanced_geometry'] += len(novel & sets['enhanced'])
            for i in novel:
                counts_by['exclusive_by_class_' + CLASSES[gt[i].category]] += 1
        coverage[f'{threshold:.2f}'] = dict(counts_by)
    result = {'protocol': 'r10-yolo26-targeted-scene-statistics-v1',
        'selected': list(NAMES), 'repeats': a.repeats, 'seed': 20261124,
        'scene_groups': len(blocks), 'images': len(stems), 'comparisons': comparisons,
        'fixed_classes': list(CLASSES), 'macro9_classes': [CLASSES[i] for i in COMMON],
        'absent_class_draws': {c: int((count_matrix[:, i] == 0).sum()) for i, c in enumerate(CLASSES)},
        'size_AP_diagnostics': sizes,
        'unique_target_diagnostics': {'rule': 'Per-source score-order one-to-one matches, each source top100; '
            'RT raw300 class-aware NMS.70 then top100. Source GT-set union is coverage, not union AP '
            'and not a causal attribution. YOLO26 exclusives against F1 final100 and RT final100.',
            'by_iou': coverage},
        'source_sha256': {str(p): digest(p) for p in (a.predictions, mapping_path,
            Path(__file__), Path('r4b_evaluate.py'), raw26_path, rawrt_path)},
        'scope': 'Post-screening historical H600 conditional scene uncertainty; fixed twelve classes, '
                 'absent classes scored zero. No selection/multiplicity correction or training-seed uncertainty.'}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False); f.write('\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--repeats', type=int, default=200)
    run(p.parse_args())
