"""One fixed five-fold scene OOF quality-calibration experiment for late NMS.

Each source gets ten monotone score bins, fitted on the other four folds only.
No class-specific parameters, threshold sweep, geometry fitting or Test1000.
"""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from e05_competition_eval import IOU_THRESHOLDS, iou, score_competition
from r9_resume_cpu import write_rows
from r9_validate_cpu import rows_file
import r9_heterogeneous as r9


def quality_targets(targets, rows):
    """Average official one-to-one TP across ten thresholds; duplicates get zero."""
    used = [set() for _ in IOU_THRESHOLDS]
    result = []
    for b in sorted(rows, key=lambda b: -b.confidence):
        edges = sorted(((j, iou(b.xyxy, g.xyxy)) for j, g in enumerate(targets) if b.category == g.category), key=lambda x: -x[1])
        hits = 0
        for t, threshold in enumerate(IOU_THRESHOLDS):
            match = next((j for j, overlap in edges if overlap >= threshold and j not in used[t]), None)
            if match is not None:
                used[t].add(match)
                hits += 1
        result.append((b.confidence, hits / 10))
    return result


def fit_mapping(examples, folds, heldout):
    centers = (np.arange(10) + .5) / 10
    # Fixed weak pseudo-count: two observations at original bin-center score.
    sums, counts = centers * 2, np.ones(10) * 2
    for s, rows in examples.items():
        if folds[s] == heldout:
            continue
        for confidence, quality in rows:
            index = min(int(confidence * 10), 9)
            sums[index] += quality
            counts[index] += 1
    # Pooled adjacent violators keeps the mapping monotone within each source.
    blocks = []
    for i in range(10):
        blocks.append([i, i + 1, sums[i], counts[i]])
        while len(blocks) >= 2 and blocks[-2][2] / blocks[-2][3] > blocks[-1][2] / blocks[-1][3]:
            right, left = blocks.pop(), blocks.pop()
            blocks.append([left[0], right[1], left[2] + right[2], left[3] + right[3]])
    levels = np.empty(10)
    for lo, hi, total, count in blocks:
        levels[lo:hi] = total / count
    return {'centers': centers.tolist(), 'levels': levels.tolist(), 'training_bin_counts_with_prior': counts.tolist()}


def mapped(rows, spec):
    return [replace(b, confidence=float(np.interp(b.confidence, spec['centers'], spec['levels']))) for b in rows]


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    comparison = r9.read(args.source / 'comparison.json')
    if r9.digest(args.source / 'predictions.json.gz') != comparison['prediction_sha256']:
        raise ValueError('Source predictions changed')
    cases = rows_file(args.source / 'predictions.json.gz')
    truth = rows_file(args.source / 'truth.json.gz')['truth']
    folds = r9.read(args.stability)['fold_by_stem']
    if set(folds) != set(truth) or set(folds.values()) != set(range(5)):
        raise ValueError('Expected complete five-fold scene assignment')
    scenes = r9.read(r9.SCENES)['scene_groups']
    if r9.digest(r9.RT_CACHE) != r9.read(r9.RT_JOB / 'candidate-export/report.json')['candidate_sha256']:
        raise ValueError('RT candidate cache changed')
    sources = {'F1': cases['F1'], 'RT': r9.load_rows(r9.RT_CACHE, list(truth))}
    examples = {n: {s: quality_targets(truth[s], rows) for s, rows in data.items()} for n, data in sources.items()}
    output, parameters = {}, {}
    for f in range(5):
        train = [s for s in truth if folds[s] != f]
        test = [s for s in truth if folds[s] == f]
        if {scenes[s] for s in train} & {scenes[s] for s in test}:
            raise ValueError('Scene leakage between fit and heldout fold')
        specs = {n: fit_mapping(examples[n], folds, f) for n in sources}
        parameters[str(f)] = {'train_stems': train, 'heldout_stems': test, 'source_maps': specs}
        for s in test:
            output[s] = r9.late_nms([b for n in sources for b in mapped(sources[n][s], specs[n])])
        print(f'R9 OOF fold {f}: fit {len(train)}, heldout {len(test)}', flush=True)
    cases['late-nms-oof-quality'] = {s: output[s] for s in truth}
    scores = comparison['scores'].copy()
    scores['late-nms-oof-quality'] = score_competition(truth, cases['late-nms-oof-quality'])
    print('late-nms-oof-quality', r9.metrics(scores['late-nms-oof-quality']), flush=True)
    write_rows(args.output / 'predictions.json.gz', cases)
    write_rows(args.output / 'truth.json.gz', {'truth': truth})
    r9.save(args.output / 'dimensions.json', r9.read(args.source / 'dimensions.json'))
    r9.save(args.output / 'fit_parameters.json', parameters)
    r9.save(args.output / 'comparison.json', {
        'protocol': 'r9-scene-oof-quality-v1', 'scores': scores,
        'metrics': {n: r9.metrics(v) for n, v in scores.items()},
        'fit_rule': 'Fixed 10 bins/source, prior count2, monotone PAV, linear interpolation; ten-threshold unique greedy TP target',
        'scope': 'Five-fold scene OOF for calibrator only; detector checkpoints/H600 were historically selected. Not a fully independent test.',
        'source_prediction_sha256': comparison['prediction_sha256'],
        'prediction_sha256': r9.digest(args.output / 'predictions.json.gz'),
        'input_sha256': {str(p): r9.digest(p) for p in [r9.RT_CACHE, args.stability, Path(__file__)]}})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--stability', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    run(p.parse_args())
