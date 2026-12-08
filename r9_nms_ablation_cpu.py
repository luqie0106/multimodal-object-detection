"""Two matched CPU controls separate RT query suppression from pre-fusion cap100."""
import argparse
from pathlib import Path

from e05_competition_eval import score_competition, top_predictions
from postproc_eval import fuse, submit
from r7_11m_complement import f1_holdout
from r9_resume_cpu import write_rows
from r9_validate_cpu import rows_file
import r9_heterogeneous as r9


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    source = r9.read(args.source / 'comparison.json')
    if r9.digest(args.source / 'predictions.json.gz') != source['prediction_sha256']:
        raise ValueError('Source prediction digest differs')
    cases = rows_file(args.source / 'predictions.json.gz')
    truth = rows_file(args.source / 'truth.json.gz')['truth']
    stems, channels, weights, members = f1_holdout(Path('datasets/Train2000'), r9.VAL)
    if r9.digest(r9.RT_CACHE) != r9.read(r9.RT_JOB / 'candidate-export/report.json')['candidate_sha256']:
        raise ValueError('RT candidate digest differs')
    rt = r9.load_rows(r9.RT_CACHE, stems)
    cases.update({n: {} for n in ('flat-rt-top100', 'flat-rt-nms-uncapped')})
    counts = []
    for s in stems:
        cleaned = r9.nms_candidates(rt[s])
        counts.append(len(cleaned))
        base = [members[c][s] for c in channels]
        for n, candidate in [('flat-rt-top100', top_predictions(rt[s])), ('flat-rt-nms-uncapped', cleaned)]:
            cases[n][s] = submit(fuse([*base, candidate], .75, list(weights) + [1]), 0)
    scores = source['scores'].copy()
    for n in ('flat-rt-top100', 'flat-rt-nms-uncapped'):
        scores[n] = score_competition(truth, cases[n])
        print(n, r9.metrics(scores[n]), flush=True)
    write_rows(args.output / 'predictions.json.gz', cases)
    write_rows(args.output / 'truth.json.gz', {'truth': truth})
    r9.save(args.output / 'dimensions.json', r9.read(args.source / 'dimensions.json'))
    r9.save(args.output / 'comparison.json', {
        'protocol': 'r9-rt-nms-cap-ablation-v1', 'scores': scores,
        'metrics': {n: r9.metrics(v) for n, v in scores.items()},
        'rt_nms_uncapped_counts': {'sum': sum(counts), 'min': min(counts), 'max': max(counts)},
        'source_prediction_sha256': source['prediction_sha256'],
        'prediction_sha256': r9.digest(args.output / 'predictions.json.gz'),
        'input_sha256': {str(r9.RT_CACHE): r9.digest(r9.RT_CACHE), str(Path(__file__)): r9.digest(Path(__file__)), str(Path(r9.__file__)): r9.digest(Path(r9.__file__))}})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    run(p.parse_args())
