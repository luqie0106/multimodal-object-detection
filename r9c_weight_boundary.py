"""R9-C: exactly three new weights, using the frozen R9-B fusion function.

Existing scores/predictions are reused, and frozen deployment files are pinned.
No remote access, GPU/model loading, fitting or Test1000 data access.
"""
import argparse
from collections import Counter
from pathlib import Path

from e05_competition_eval import CLASSES, score_competition
from r7_11m_complement import f1_holdout
from r9_resume_cpu import write_rows
from r9_validate_cpu import rows_file
from r9b_fusion import fuse_rows
import r9_heterogeneous as r9

WEIGHTS = (6, 8, 11)
SOURCE = Path('runs/val/mmd-r9b/joint-v1')
FROZEN = tuple(map(Path, ('mmd_r9b_default.json', 'mmd_r9b_enhanced.json', 'r9b_submission.py',
                         'r9b_fusion.py', 'run_mmd_r9b_submit_windows.ps1', 'r7_f2_v1.json',
                         'mmd_r4b_frozen.json', 'r8_f3.py', 'run_mmd_r8_night_windows.ps1')))


def macro9(score):
    names = [c for c in CLASSES if c not in ('boat', 'ball', 'tricycle')]
    return sum(score['per_class'][c]['AP50-95'] for c in names) / len(names)


def selection(scores):
    """At most two gains worth checking vs w4; policy fixed before screening."""
    ref = scores['flat-w4']
    eligible = [f'flat-w{w}' for w in WEIGHTS if
                scores[f'flat-w{w}']['mAP50-95'] - ref['mAP50-95'] >= .002
                and scores[f'flat-w{w}']['by_iou']['0.90'] >= ref['by_iou']['0.90'] - .005
                and macro9(scores[f'flat-w{w}']) >= macro9(ref)]
    return sorted(eligible, key=lambda n: -scores[n]['mAP50-95'])[:2]


def run(a):
    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    pinned = {str(p): r9.digest(p) for p in FROZEN}
    original = r9.read(SOURCE / 'comparison.json')
    if r9.digest(SOURCE / 'predictions.json.gz') != original['prediction_sha256']:
        raise ValueError('Original R9-B prediction cache changed')
    saved = rows_file(SOURCE / 'predictions.json.gz')
    truth = rows_file(SOURCE / 'truth.json.gz')['truth']
    stems, channels, weights, members = f1_holdout(Path('datasets/Train2000'), r9.VAL)
    if set(stems) != set(truth):
        raise ValueError('H600 IDs differ')
    if r9.digest(r9.RT_CACHE) != r9.read(r9.RT_JOB / 'candidate-export/report.json')['candidate_sha256']:
        raise ValueError('RT raw cache digest changed')
    rt = r9.load_rows(r9.RT_CACHE, stems)
    cases = {n: saved[n] for n in ('F1', 'flat-w4')}
    cases.update({f'flat-w{w}': {} for w in WEIGHTS})
    for i, s in enumerate(stems):
        base = [members[c][s] for c in channels]
        for w in WEIGHTS:
            cases[f'flat-w{w}'][s] = fuse_rows(base, weights, rt[s], rt_weight=w, nms_iou=.7)
        if (i + 1) % 100 == 0:
            print(f'R9C weights 6/8/11 {i + 1}/600', flush=True)
    scores = {n: original['scores'][n] for n in ('F1', 'flat-w4')}
    for w in WEIGHTS:
        name = f'flat-w{w}'
        scores[name] = score_competition(truth, cases[name])
        print(name, r9.metrics(scores[name]), 'macro9', macro9(scores[name]), flush=True)
    write_rows(a.output / 'predictions.json.gz', cases)
    write_rows(a.output / 'truth.json.gz', {'truth': truth})
    r9.save(a.output / 'dimensions.json', r9.read(SOURCE / 'dimensions.json'))
    result = {'protocol': 'r9c-weight-boundary-v1', 'new_weights': list(WEIGHTS),
              'scores': scores, 'metrics': {n: r9.metrics(v) for n, v in scores.items()},
              'macro9': {n: macro9(v) for n, v in scores.items()},
              'delta_pp': {n: {ref: {k: (v - r9.metrics(scores[ref])[k]) * 100 for k, v in r9.metrics(sc).items()}
                                  for ref in ('F1', 'flat-w4')} for n, sc in scores.items()},
              'selected_for_bootstrap': selection(scores),
              'selection_policy': 'At most two new candidates: delta_mAP_vs_w4 >= .20pp, AP90 drop <= .5pp, macro9 not worse. No further weights.',
              'frozen_sha256': pinned, 'scope': 'Historically reused H600; exploratory selection; F1 parents only, no Test1000',
              'source_prediction_sha256': original['prediction_sha256'],
              'prediction_sha256': r9.digest(a.output / 'predictions.json.gz'),
              'code_sha256': {str(p): r9.digest(p) for p in (Path(__file__), Path('r9_validate_cpu.py'), Path('r9b_fusion.py'))}}
    if {str(p): r9.digest(p) for p in FROZEN} != pinned:
        raise ValueError('Frozen deployment or R8 files changed during R9-C')
    r9.save(a.output / 'comparison.json', result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    run(p.parse_args())
