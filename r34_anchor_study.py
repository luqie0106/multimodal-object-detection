"""One Full-led mechanism check, using existing H600 candidates only."""
import argparse
from collections import Counter
from pathlib import Path
import time
import r15_score as P


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evaluation', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args(); P.configure_cpu_environment()
    import r32_astra as M
    import r33_score as S
    import r34_evaluate as E
    from r34_anchor import anchor_union
    from r38_r39_evaluate import coverage, quality
    from r4b_evaluate import rank_diagnostics
    import numpy as np
    start = time.monotonic(); a.output.mkdir(parents=True, exist_ok=False)
    _, stems = P.manifest_context()
    primary = P.read(a.evaluation / 'report.json')
    for path, h in primary['verified_sha256'].items(): M.require_hash(path, h)
    report, bank, endpoint = E.verify_export(M, Path('runs/ops/r34-x-full/endpoint'), stems)
    if endpoint != primary['endpoint']: raise ValueError('Primary endpoint differs')
    truth, _ = P.health_truth(P.read(P.INDEX), stems)
    dims_record = P.read(P.INDEX)['h600']['dimensions']; P.verify(dims_record); dims = P.read(dims_record['path'])
    baseline, base_rec = S.load_reference(M, M.require_hash, 'V16', stems)
    cases = {'baseline': baseline}; counts = Counter(); rows = {}
    for name in ('single_raw', 'single_nms70', 'R34'):
        rec = primary['results'][name]; path = a.evaluation / (name + '.json.gz')
        M.require_hash(path, rec['prediction_sha256']); cases[name] = M.R.unpack(P.read(path))
    with M.threadpool_limits(limits=2):
        for s in stems:
            rows[s], c = anchor_union(bank[s], baseline[s], details=True); counts.update(c)
        cases['anchor'] = rows
        target = a.output / 'anchor.json.gz'; M.R.cache(target, rows)
        score = P.score_metrics(M.R, truth, rows)
        _, _, sizes = rank_diagnostics(truth, rows, dims)
        cov = coverage(truth, dims, cases)
        q = {k: np.concatenate([quality(truth[s], b[s]) for s in stems]) for k, b in cases.items()}
    transitions = {k: {str(t): {'gained': int(((q[k] < t) & (q['anchor'] >= t)).sum()),
                               'lost': int(((q[k] >= t) & (q['anchor'] < t)).sum())} for t in (.5, .75, .9, .95)}
                   for k in ('single_nms70', 'R34', 'baseline')}
    result = dict(protocol='r34-full-anchor-study-v1', training_overlap=True, independent_generalization=False,
        mechanism='Full raw -> NMS70 once; replace associated V16 boxes by Full anchors unchanged (same class IoU >=.50); disjoint V16 final boxes at original score*.5; standard cutoff/top100',
        basis='Full .90/.95 new localization is diminished by WBF; historical V16 independently useful and has nonidentical coverage. Half-score fallback is a fixed conservative convention, not a fitted calibration.',
        results={'single_raw': primary['results']['single_raw'],
                 'anchor': dict(metrics=score, prediction_path=str(target), prediction_sha256=P.sha(target), rows=sum(map(len, rows.values())))},
        area_restricted=sizes, coverage=cov, transitions=transitions, lineage=dict(counts),
        endpoint=endpoint, baseline_prediction_sha256=base_rec['prediction_sha256'], head_fits=0,
        source_sha256={n: P.sha(n) for n in ('r34_anchor.py', 'r34_anchor_study.py')}, seconds=time.monotonic()-start, exit_code=0)
    P.write(a.output / 'report.json', result)
    print(a.output / 'report.json')


if __name__ == '__main__':
    main()
