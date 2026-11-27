"""Bounded R9 resume: pinned raw inputs, CPU screening and saved predictions.

No training/model loading/inference. Reuses the project's scorer and WBF.
"""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from time import perf_counter

from e05_competition_eval import score_competition, top_predictions
from postproc_eval import fuse, submit
import r9_heterogeneous as r9


def write_rows(path, cases):
    with gzip.open(path, 'wt', encoding='utf-8') as f:
        json.dump({n: {s: [[b.category, *b.xywh, b.confidence] for b in bs] for s, bs in rows.items()}
                   for n, rows in cases.items()}, f, separators=(',', ':'), allow_nan=False)


def screen(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    start = perf_counter()
    stems, channels, weights, members, rt, truth, dimensions = r9.load_inputs(args.train_zip)
    print('Verified all raw input identities and H600 split', flush=True)
    config = r9.read(r9.CONFIG)
    groups = defaultdict(list)
    for row in config['versions']['best']['members']:
        groups[row['model']].append((row['channel'], row['wbf_weight']))
    cases = {'F1': {}, 'RT': {s: top_predictions(rt[s]) for s in stems}}
    for s in stems:
        cases['F1'][s] = submit(fuse([members[c][s] for c in channels], .75, weights), 0)
    scores = {n: score_competition(truth, rows) for n, rows in cases.items()}
    reference = r9.read(r9.E0)
    for name, expected in [('F1', reference['scores']['F1']), ('RT', reference['single_models']['RT'])]:
        actual = r9.metrics(scores[name])
        if any(abs(v - r9.metrics(expected)[k]) > 1e-7 for k, v in actual.items()):
            raise ValueError(f'{name} failed baseline reproduction: {actual}')
        print(name, json.dumps(actual), flush=True)
    r9.save(args.output / 'baselines.json', {'scores': scores, 'elapsed_seconds': perf_counter() - start})
    names = [*r9.EXPERIMENTS, 'parent5-control', 'parent6-with-rt']
    cases.update({n: {} for n in names})
    for i, s in enumerate(stems):
        for n, rows in r9.variants(cases['F1'][s], rt[s]).items():
            cases[n][s] = rows
        # Same within-parent view weights as F1, then one vote per parent.
        parents = [fuse([members[c][s] for c, _ in views], .75, [w for _, w in views]) for views in groups.values()]
        cases['parent5-control'][s] = submit(fuse(parents, .75), 0)
        cases['parent6-with-rt'][s] = submit(fuse([*parents, rt[s]], .75), 0)
        if (i + 1) % 100 == 0:
            print(f'R9 fixed candidates {i + 1}/600', flush=True)
    write_rows(args.output / 'predictions.json.gz', cases)
    for n in names:
        scores[n] = score_competition(truth, cases[n])
        print(n, json.dumps(r9.metrics(scores[n])), flush=True)
    r9.save(args.output / 'comparison.json', {
        'protocol': 'r9-resume-screen-v1', 'scope': 'Repeated exploratory H600; no full models or Test1000',
        'scores': scores, 'metrics': {n: r9.metrics(v) for n, v in scores.items()},
        'delta_vs_f1_pp': {n: {k: (v - r9.metrics(scores['F1'])[k]) * 100 for k, v in r9.metrics(sc).items()} for n, sc in scores.items()},
        'parent_models': dict(groups), 'elapsed_seconds': perf_counter() - start,
        'input_sha256': {str(p): r9.digest(p) for p in [*r9.requirements(), r9.VAL, r9.CONFIG, r9.SCENES, Path(__file__), Path(r9.__file__)]},
        'prediction_sha256': r9.digest(args.output / 'predictions.json.gz')})
    # Context for validation only; all truths remain in official training data.
    write_rows(args.output / 'truth.json.gz', {'truth': truth})
    r9.save(args.output / 'dimensions.json', dimensions)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--train-zip', type=Path, default=Path.home() / 'Downloads/Train2000.zip')
    screen(p.parse_args())


if __name__ == '__main__':
    main()
