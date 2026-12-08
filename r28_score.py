"""R28 CPU: independent H600 single model first, then exactly add4/replace4 V10 controls."""
import argparse
import json
import os
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import r15_score as P
from r11_deim import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preview', action='store_true')
    a = parser.parse_args()
    index, stems = P.manifest_context()
    report, candidate, validation = P.validate_candidate_dir(a.candidate_dir, stems, 'deim', a.preview)
    native = P.native_artifact(a.candidate_dir, report)
    R = P.runtime()
    truth, truth_source = P.health_truth(index, list(candidate))
    a.output.mkdir(parents=True, exist_ok=True)
    cases = {}

    def record(name, rows):
        path = a.output / (name + '.json.gz')
        P.save_candidates(path, rows)
        cases[name] = {'metrics': P.score_metrics(R, truth, rows), 'prediction_sha256': P.sha(path)}
        write_json(a.output / 'scores.json', cases)

    record('single_raw', {s: P.submit(candidate[s], 0) for s in candidate})
    record('single_nms70', {s: P.submit(R.nms(candidate[s], .7), 0) for s in candidate})
    if not a.preview:
        d = R.load()
        recipe = P.read('mmd_r20_v10.json')
        old_path = Path(recipe['reference_report']).parent / 'candidates.json.gz'
        if P.sha(old_path) != recipe['deimv2']['candidate_sha256']:
            raise ValueError('Frozen V10 parent identity differs')
        d['banks']['W'] = P.read_candidate_rows(old_path, stems)
        d['banks']['X'] = candidate
        names, weights = R.components(d, dict(Y=3.5, R=2, D=2, F=4))
        def fused(ns, ws):
            return {s: P.submit(P.fuse([R.nms(d['banks'][n][s], .7) if n in ('F', 'W', 'X')
                                      else d['banks'][n][s] for n in ns], .75, ws), 0) for s in stems}
        baseline = fused(names + ['W'], weights + [4])
        score = P.score_metrics(R, truth, baseline)
        if abs(score['mAP50-95'] - .5846211900083598) > 1e-12:
            raise ValueError('Frozen V10 reproduction differs')
        record('V10', baseline)
        record('replace_W4', fused(names + ['X'], weights + [4]))
        record('add_X4', fused(names + ['W', 'X'], weights + [4, 4]))
    write_json(a.output / 'report.json', {'candidate': report, 'validation': validation,
        'native_score': native, 'truth': truth_source, 'results': cases, 'preview': a.preview,
        'selection_bias': 'H600 historical reuse; best EMA uses native H600 checkpoint selection',
        'submission_authorized': False, 'exit_code': 0})


if __name__ == '__main__':
    main()
