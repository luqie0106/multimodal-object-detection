"""Finite R9-B matched controls and fixed scene-OOF joint calibration.

Reuses original loaders, scorer, WBF trace, calibration and saved predictions.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import pickle

import numpy as np
from e05_competition_eval import score_competition
from postproc_eval import fuse, submit
from r9_cpu.d2_rt_duplicates_lib import nms
from r9_cpu.wbf_trace import trace, to_box, cluster_score
from r9_oof_calibration_cpu import quality_targets, fit_mapping, mapped
from r9_resume_cpu import write_rows
from r9_validate_cpu import rows_file
import r9_heterogeneous as r9
from r9b_fusion import fuse_rows


def run(a):
    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    stems, channels, weights, members, rt, truth, dims = r9.load_inputs(a.train_zip)
    # Locally produced pickle snapshots only, not untrusted uploaded pickle.
    with Path('runs/val/mmd-r9-cpu/d3_cases.pkl').open('rb') as f:
        prior = pickle.load(f)
    with Path('runs/val/mmd-r9-cpu/d7_cases.pkl').open('rb') as f:
        hierarchical = pickle.load(f)
    cases = {'F1': prior['F1'], 'flat-w1': prior['add-w1'], 'hier-equal': hierarchical['RT+hier-equal']}
    gt = rows_file(Path('runs/val/mmd-r9/resume-v1/truth.json.gz'))['truth']
    if truth != gt:
        raise ValueError('Official GT differs from prior R9')
    spec = r9.read(r9.CONFIG)['versions']['best']['members']
    sums = defaultdict(float)
    for row in spec:
        sums[row['model']] += row['wbf_weight']
    normalized = [row['wbf_weight'] / sums[row['model']] for row in spec]
    cleaned = {s: nms(rt[s], .7) for s in stems}
    f1 = cases['F1']
    folds = r9.read(Path('runs/val/mmd-r9/stability-v1.json'))['fold_by_stem']
    examples = {n: {s: quality_targets(truth[s], rows[s]) for s in stems}
                for n, rows in {'F1': f1, 'RT': cleaned}.items()}
    scenes = r9.read(r9.SCENES)['scene_groups']
    fit = {}
    for fold in range(5):
        fit[str(fold)] = {n: fit_mapping(x, folds, fold) for n, x in examples.items()}
        train = {scenes[s] for s in stems if folds[s] != fold}
        test = {scenes[s] for s in stems if folds[s] == fold}
        if train & test:
            raise ValueError('Calibration scene overlap')
    new = ('flat-w4', 'flat-mass-2.2', 'flat-family-normalized', 'late-clean-control',
           'late-clean-oof', 'two-stream-clean-control', 'two-stream-clean-oof-score')
    cases.update({n: {} for n in new})
    for i, s in enumerate(stems):
        base = [members[c][s] for c in channels]
        for label, ww, rw in [('flat-w4', weights, 4), ('flat-mass-2.2', weights, 2.2),
                              ('flat-family-normalized', normalized, 1)]:
            cases[label][s] = submit(fuse([*base, cleaned[s]], .75, [*ww, rw]), 0)
        maps = fit[str(folds[s])]
        calibrated = [mapped(f1[s], maps['F1']), mapped(cleaned[s], maps['RT'])]
        cases['late-clean-control'][s] = r9.late_nms([*f1[s], *cleaned[s]])
        cases['late-clean-oof'][s] = r9.late_nms([*calibrated[0], *calibrated[1]])
        cases['two-stream-clean-control'][s] = submit(fuse([f1[s], cleaned[s]], .75), 0)
        clusters, ww = trace([f1[s], cleaned[s]], [1, 1])
        # Raw cluster memberships and raw-score WBF geometry stay fixed.
        scored = []
        for cluster in clusters:
            rows = cluster['rows']
            changed = rows.copy()
            for source, name in [(0, 'F1'), (1, 'RT')]:
                mask = rows[:, 3] == source
                changed[mask, 1] = np.interp(rows[mask, 1], maps[name]['centers'], maps[name]['levels'])
            scored.append(to_box(cluster['label'], (rows[:, 1, None] * rows[:, 4:]).sum(0) / rows[:, 1].sum(), cluster_score(changed, ww)))
        cases['two-stream-clean-oof-score'][s] = submit(scored, 0)
        if (i + 1) % 100 == 0:
            print(f'R9B matched cases {i + 1}/600', flush=True)
    scores = {n: score_competition(truth, rows) for n, rows in cases.items()}
    old = r9.read(Path('docs/evidence/r9_claude/d8_weight_folds.json'))
    for name, expected in [('F1', .4984485990872848), ('flat-w1', .5128557212994302),
                           ('flat-w4', .4984485990872848 + old['4']['full_mAP_pp'] / 100),
                           ('hier-equal', .5216496401289338)]:
        if abs(scores[name]['mAP50-95'] - expected) > 1e-7:
            raise ValueError(f'Existing case identity failed: {name}')
    for n, v in scores.items():
        print(n, json.dumps(r9.metrics(v)), flush=True)
    write_rows(a.output / 'predictions.json.gz', cases)
    write_rows(a.output / 'truth.json.gz', {'truth': truth})
    r9.save(a.output / 'dimensions.json', dims)
    r9.save(a.output / 'fit_parameters.json', {'maps': fit, 'fold_by_stem': folds,
         'rule': 'Unchanged ten bins, prior2, monotone PAV; F1 and NMS.7 RT sources; scene OOF'})
    r9.save(a.output / 'comparison.json', {'protocol': 'r9b-fixed-joint-v1', 'scores': scores,
       'metrics': {n: r9.metrics(v) for n, v in scores.items()},
       'prediction_sha256': r9.digest(a.output / 'predictions.json.gz'),
       'input_sha256': {str(p): r9.digest(p) for p in [*r9.requirements(), r9.CONFIG, Path(__file__),
           Path('r9_oof_calibration_cpu.py'), Path('runs/val/mmd-r9-cpu/d3_cases.pkl'),
           Path('runs/val/mmd-r9-cpu/d7_cases.pkl')]},
       'scope': 'Historical H600. Calibration is five-fold scene OOF; structure/weight choices exploratory.'})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--train-zip', type=Path, default=Path.home() / 'Downloads/Train2000.zip')
    run(p.parse_args())
