"""Standard-library audit of committed R8/R9 raw score reports, without inference."""
import argparse
import csv
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
SOURCES = {
    'r8': 'runs/val/mmd-r8-night/job-20261126-180528/yolo26-comparison.json',
    'r9b': 'runs/val/mmd-r9b/joint-v1/comparison.json',
    'rt1400': 'runs/rgbdt/mmd-r7-rtdetr-20261126-101940-night/r7_rtdetr_complete.json',
}
TRAIN_CSV = 'runs/rgbdt/mmd-r8-yolo26-20261126-180528-train/results.csv'


def audit():
    docs = {key: json.loads((ROOT / name).read_bytes()) for key, name in SOURCES.items()}
    y, r = docs['r8'], docs['r9b']
    f1, enhanced = r['scores']['F1'], r['scores']['flat-w4']
    if any(abs(f1[key] - y['scores']['F1'][key]) > 1e-12
           for key in ('mAP50', 'mAP50-95', 'AP75')):
        raise ValueError('Historical F1 score reports differ')
    classes = list(f1['per_class'])
    if len(classes) != 12 or set(classes) != set(enhanced['per_class']):
        raise ValueError('Fixed twelve-class score set differs')
    per_class = {name: {
        'F1_AP': f1['per_class'][name]['AP50-95'],
        'enhanced_AP': enhanced['per_class'][name]['AP50-95'],
        'delta_pp': 100 * (enhanced['per_class'][name]['AP50-95'] - f1['per_class'][name]['AP50-95']),
        'macro_contribution_pp': 100 / 12 * (enhanced['per_class'][name]['AP50-95'] - f1['per_class'][name]['AP50-95']),
    } for name in classes}
    with (ROOT / TRAIN_CSV).open() as f:
        rows = list(csv.DictReader(f))
    if [int(row['epoch']) for row in rows] != list(range(1, 151)):
        raise ValueError('YOLO26 CSV is not a complete 150-epoch log')
    if not all(isfinite(float(v)) for row in rows for v in row.values()):
        raise ValueError('YOLO26 CSV contains nonfinite values')
    elapsed = [float(row['time']) for row in rows]
    intervals = [b-a for a, b in zip(elapsed, elapsed[1:])]
    return {'protocol': 'mmd-r10-evidence-audit-v1',
        'official_scores_user_reported': {'01': .501, '02': .508, '03': .523, '04': .516},
        'official_source': 'User platform submission records; not independently browsed',
        'historical_H600': {'F1': r['metrics']['F1'], 'enhanced': r['metrics']['flat-w4'],
            'YOLO26': {key: y['single_models']['YOLO26'][key] for key in ('mAP50-95', 'mAP50', 'AP75', 'by_iou')},
            'yolo26_variants': {name: {'mAP50-95': s['mAP50-95'], 'AP75': s['AP75'],
                'AP90': s['by_iou']['0.90'], 'AP95': s['by_iou']['0.95']}
                for name, s in y['scores'].items()},
            'yolo26_bootstrap': y['bootstrap'], 'enhanced_class_contributions': per_class},
        'rt1400_complete': docs['rt1400'],
        'yolo26_training_csv': {'epochs': len(rows), 'all_numeric_values_finite': True,
            'median_epoch_interval_seconds': median(intervals),
            'min_epoch_interval_seconds': min(intervals), 'max_epoch_interval_seconds': max(intervals),
            'final_row': rows[-1], 'memory_peak': None,
            'limitation': 'CSV does not establish VRAM peak or absence of warnings in missing stage stderr'},
        'rtfull_planning_seconds': docs['rt1400']['elapsed_seconds'] * 2000 / 1400,
        'inference': 'AP50 to AP95 collapse motivates localization/label-quality diagnosis; '
                     'does not isolate a causal bottleneck or justify oracle gain forecasts.',
        'source_sha256': {name: sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in [*SOURCES.values(), TRAIN_CSV]},
        'new_fusion_run': False,
        'limitations': 'Historical selected H600. Train2000 models overlap H600. '
                      'No new raw-box scores or platform validation in this report extraction.'}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    result = audit()
    with a.output.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')
    print('R10 historical evidence audit complete:', a.output)
