"""Size-restricted AP and corrected confidence-rank diagnostics on saved H600 only."""
import argparse
from pathlib import Path
import time
import r15_score as P


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evaluation', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); P.configure_cpu_environment()
    import r32_astra as M
    from r4b_evaluate import rank_diagnostics
    from r9_cpu.util import same_class_iou
    import numpy as np
    start = time.monotonic(); a.output.mkdir(parents=True, exist_ok=False)
    study = P.read('runs/ops/r34-delivery/study-01/output/report.json')
    _, stems = P.manifest_context()
    index = P.read(P.INDEX)
    truth, truth_record = P.health_truth(index, stems)
    dimensions = P.read(index['h600']['dimensions']['path'])
    scores = {}; ranks = {}
    with M.threadpool_limits(limits=2):
        for name in ('baseline', 'single_raw', 'single_nms70', 'replace', 'add4', 'share2'):
            rec = study['results'][name]; path = Path(rec['prediction_path'])
            if not path.is_file() and name == 'baseline':
                path = Path('runs/research/mmd-r32-astra/study/x-01/predictions/Refit-Final-transfer.json.gz')
            M.require_hash(path, rec['prediction_sha256'])
            rows = M.R.unpack(P.read(path))
            _, _, scores[name] = rank_diagnostics(truth, rows, dimensions)
        for name, path in [('old', Path('runs/ops/r28-jobs/mmd-r28-x-1024-cpu3/managed/final/candidates.json.gz')),
                           ('new', Path('runs/ops/r34-x-full/endpoint/candidates.json.gz'))]:
            bank = P.read_candidate_rows(path, stems)
            values = {str(t): [] for t in (.75, .9, .95)}
            for s in stems:
                rows = sorted(M.R.nms(bank[s], .7), key=lambda b: -b.confidence)
                matrix = same_class_iou(truth[s], rows)
                for t in (.75, .9, .95):
                    for j in range(len(truth[s])):
                        hits = np.where(matrix[:, j] >= t)[0]
                        values[str(t)].append(int(hits[0]) + 1 if len(hits) else 301)
            ranks[name] = {t: dict(top10=sum(x <= 10 for x in v), top100=sum(x <= 100 for x in v), any=sum(x <= 300 for x in v)) for t, v in values.items()}
    P.write(a.output / 'report.json', dict(training_overlap=True, independent_generalization=False,
        area_restricted=scores, confidence_sorted_first_correct_rank=ranks,
        correction='study-01 first_correct_rank used NMS class-group order. This file supersedes only that ranking field; score/AP, confidence bins, coverage and fusion were unaffected. r34_study.py now sorts diagnostic rows by confidence.',
        size_definition='Existing r4b area-restricted diagnostic; original pixel area 32^2/96^2, not standard COCO APs/m/l',
        source_sha256=P.sha(__file__), study_sha256=P.sha('runs/ops/r34-delivery/study-01/output/report.json'),
        truth_source=truth_record, seconds=time.monotonic()-start, exit_code=0))
    print(a.output / 'report.json')


if __name__ == '__main__':
    main()
