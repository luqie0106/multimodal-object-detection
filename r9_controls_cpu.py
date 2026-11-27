"""Matched RT self-suppression controls after R9 late-NMS showed a gain."""
import argparse
from pathlib import Path

from e05_competition_eval import score_competition
from postproc_eval import fuse, submit
from r7_11m_complement import f1_holdout
from r9_resume_cpu import write_rows
from r9_validate_cpu import rows_file
import r9_heterogeneous as r9


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    comparison = r9.read(args.source / 'comparison.json')
    if r9.digest(args.source / 'predictions.json.gz') != comparison['prediction_sha256']:
        raise ValueError('Source prediction digest differs')
    saved = rows_file(args.source / 'predictions.json.gz')
    truth = rows_file(args.source / 'truth.json.gz')['truth']
    stems, channels, weights, members = f1_holdout(Path('datasets/Train2000'), r9.VAL)
    if r9.digest(r9.RT_CACHE) != r9.read(r9.RT_JOB / 'candidate-export/report.json')['candidate_sha256']:
        raise ValueError('RT cache digest differs')
    rt = r9.load_rows(r9.RT_CACHE, stems)
    cases = {n: saved[n] for n in ('F1', 'RT', 'late-nms')}
    cases.update({n: {} for n in ('rt-self-nms', 'flat-add-rt-self-nms')})
    for s in stems:
        # Identical .75 class-aware NMS/top100 to the successful late-NMS rule.
        bounded = r9.late_nms(rt[s])
        cases['rt-self-nms'][s] = bounded
        cases['flat-add-rt-self-nms'][s] = submit(fuse([members[c][s] for c in channels] + [bounded], .75, list(weights) + [1]), 0)
    scores = {n: score_competition(truth, rows) for n, rows in cases.items()}
    for n, v in scores.items():
        print(n, r9.metrics(v), flush=True)
    write_rows(args.output / 'predictions.json.gz', cases)
    write_rows(args.output / 'truth.json.gz', {'truth': truth})
    r9.save(args.output / 'dimensions.json', r9.read(args.source / 'dimensions.json'))
    r9.save(args.output / 'comparison.json', {
        'protocol': 'r9-matched-rt-self-nms-controls-v1',
        'scores': scores, 'metrics': {n: r9.metrics(v) for n, v in scores.items()},
        'interpretation': 'NMS .75 fixed from first-stage late-NMS, no threshold search. RT source is raw300; self-NMS control is capped100.',
        'source_prediction_sha256': comparison['prediction_sha256'],
        'prediction_sha256': r9.digest(args.output / 'predictions.json.gz'),
        'raw_rt_boxes': sum(map(len, rt.values())),
        'self_nms_retained_top100': sum(map(len, cases['rt-self-nms'].values())),
        'input_sha256': {str(r9.RT_CACHE): r9.digest(r9.RT_CACHE), str(Path(__file__)): r9.digest(Path(__file__))}})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    run(p.parse_args())
