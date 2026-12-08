"""Portable H600 evaluation of R38/R39 native Final100 EMA candidate exports.

Default: frozen V16 + new parent x4, unchanged RealCredit OOF heads.
--single-only --labels-dir PATH permits immediate server scoring without the
historical fusion bank. Full fusion can subsequently run on the asset owner.
--baseline-spec PATH explicitly selects a frozen production recipe; there is
no automatic R34 promotion, head fitting, weight search or Test1000 scoring.
"""
import argparse
import gzip
from importlib.metadata import version
import json
from pathlib import Path
import re
import time

import r15_score as P
from e05_competition_eval import Box, CLASSES, read_labels, score_competition, validation_images

DEFAULT_SPEC = Path(__file__).with_name('mmd_r38_r39_v16.json')
NATIVE_CONTRACT = {'version': 'mmd-native-rgb1024-v1', 'weights': 'Final100-EMA',
                   'color': 'RGB', 'input_size': [1024, 1024], 'precision': 'FP32',
                   'topk': 300, 'nms': False, 'coordinates': 'clipped-original-normalized-cxcywh'}
MODELS = {'R38-DEIMv2-X': 'ImageNet', 'R39-DEIM-D-FINE-X': 'unit-range'}


def checked(root, record):
    path = Path(record['path'])
    if not path.is_absolute():
        path = root / path
    if P.sha(path) != record['sha256']:
        raise ValueError(f'Asset SHA256 mismatch: {path}')
    return path


def unpack(raw):
    return {s: [Box(int(r[0]), tuple(r[1:5]), float(r[5])) for r in rows]
            for s, rows in raw.items()}


def asset_bank(root, record, stems):
    raw = P.read(checked(root, record))
    for key in record.get('selector', '').split('.'):
        if key:
            raw = raw[key]
    if set(raw) != set(stems):
        raise ValueError(f'Baseline coverage differs: {record["path"]}')
    # Historical banks keep their geometry; new exports use strict validation.
    bank = unpack(raw)
    return {s: bank[s] for s in stems}


def export(folder, stems):
    folder = Path(folder)
    if folder.name == 'candidates.json.gz':
        folder = folder.parent
    report = P.read(folder / 'report.json')
    if (report.get('split') != 'H600' or report.get('training_images') != 1400
            or report.get('h600_training_overlap') is not False
            or report.get('checkpoint_epoch') != 100 or report.get('preview', False)):
        raise ValueError('Expected complete Train1400 Final100 EMA H600 export')
    if (report.get('classes') != list(CLASSES) or report.get('images') != len(stems)
            or set(report.get('image_stems', [])) != set(stems)
            or len(report['image_stems']) != len(stems)):
        raise ValueError('Class mapping or H600 image identity differs')
    for key in ('candidate_sha256', 'checkpoint_sha256'):
        if not re.fullmatch('[0-9a-f]{64}', report.get(key, '')):
            raise ValueError(f'Missing export identity: {key}')
    if not report.get('identity') or not report.get('inference'):
        raise ValueError('Missing model/preprocessing provenance')
    contract = report.get('candidate_contract', {})
    model = contract.get('model')
    if (model not in MODELS or contract != {**NATIVE_CONTRACT, 'model': model,
                                           'normalization': MODELS.get(model)}):
        raise ValueError('Not the agreed R38/R39 RGB1024 FP32 native Final100 EMA export contract')
    path = folder / 'candidates.json.gz'
    if P.sha(path) != report['candidate_sha256']:
        raise ValueError('Candidate SHA256 differs from exporter receipt')
    bank = P.read_candidate_rows(path, stems)
    return report, bank, {'report_sha256': P.sha(folder / 'report.json'),
                          'checkpoint_hash_source': 'native exporter receipt; checkpoint not required locally',
                          'candidate_hash_verified': True}


def metrics(truth, rows):
    score = score_competition(truth, rows)
    return {**score, 'AP50': score['mAP50'], 'AP90': score['by_iou']['0.90'],
            'AP95': score['by_iou']['0.95']}


def save_bank(path, rows):
    raw = {s: [[b.category, *b.xywh, b.confidence] for b in boxes] for s, boxes in rows.items()}
    path.write_bytes(gzip.compress(json.dumps(raw, allow_nan=False).encode(), mtime=0))


def quality(gt, rows):
    import numpy as np
    from r9_cpu.util import same_class_iou
    return same_class_iou(gt, rows).max(0) if rows else np.zeros(len(gt))


def coverage(truth, dims, cases, old_pool=None, new_raw=None, new_nms=None):
    """GT-wise same-class max IoU, not one-to-one recall, causal gain, or APs."""
    import numpy as np
    thresholds = (.5, .75, .9, .95)
    counts = {band: {'gt': 0, 'hits': {name: [0]*4 for name in cases}}
              for band in ('all', 'small', 'medium', 'large')}
    unique = {str(t): {'raw_new_vs_input_pool': 0, 'after_nms': 0,
                      'retained_after_actual_fusion': 0} for t in thresholds}
    for stem, gt in truth.items():
        w, h = dims[stem]
        area = np.array([b.xywh[2] * w * b.xywh[3] * h for b in gt])
        masks = {'all': np.ones(len(gt), bool), 'small': area < 32**2,
                 'medium': (area >= 32**2) & (area < 96**2), 'large': area >= 96**2}
        qs = {name: quality(gt, rows[stem]) for name, rows in cases.items()}
        for band, mask in masks.items():
            counts[band]['gt'] += int(mask.sum())
            for name, q in qs.items():
                for j, t in enumerate(thresholds):
                    counts[band]['hits'][name][j] += int(((q >= t) & mask).sum())
        if old_pool is not None:
            old = quality(gt, old_pool[stem])
            raw, nms = quality(gt, new_raw[stem]), quality(gt, new_nms[stem])
            for t in thresholds:
                added = (old < t) & (raw >= t)
                unique[str(t)]['raw_new_vs_input_pool'] += int(added.sum())
                unique[str(t)]['after_nms'] += int((added & (nms >= t)).sum())
                unique[str(t)]['retained_after_actual_fusion'] += int((added & (qs['add4'] >= t)).sum())
    return {'thresholds': thresholds, 'size_definition': 'original pixel area <32^2 / <96^2 / >=96^2',
            'interpretation': 'GT-wise coverage, not COCO APs/recall. Retention means the same GT remains covered by actual fused output, not candidate identity survival.',
            'by_size': counts, 'new_coverage_retention': unique if old_pool is not None else None}


def fusion(root, spec, stems, candidate, replace_x=False):
    import joblib
    from r9_cpu.d2_rt_duplicates_lib import nms
    from postproc_eval import fuse
    from r38_r39_credit import credited

    if version('scikit-learn') != '1.7.2':
        raise RuntimeError('Original RealCredit heads require scikit-learn 1.7.2; use a separate scoring environment')

    records = baseline_streams(spec)
    names = [r['name'] for r in records]
    weights = [r['weight'] for r in records]
    banks = []
    for record in records:
        bank = asset_bank(root, record, stems)
        if record.get('nms') is not None:
            bank = {s: nms(bank[s], record['nms']) for s in stems}
        banks.append(bank)
    folds = P.read(checked(root, spec['folds']))['folds']
    fold_id = {row['stem']: j for j, fold in enumerate(folds) for row in fold}
    if len(fold_id) != len(stems) or sum(map(len, folds)) != len(stems) or set(fold_id) != set(stems):
        raise ValueError('OOF folds must cover H600 exactly once')
    heads = [joblib.load(checked(root, r)) for r in spec['heads']]
    if any(getattr(h, 'n_features_in_', None) != 32 for h in heads):
        raise ValueError('Expected frozen 32-feature RealCredit OOF heads')
    r6, r7 = [names.index(name) for name in spec['witnesses']]
    new = {s: nms(candidate[s], .7) for s in stems}
    base, added, replacement, old_pool = {}, {}, {}, {}
    for s in stems:
        per = [b[s] for b in banks]
        args = (per[r6], per[r7], heads[fold_id[s]])
        base[s] = credited(fuse(per, .75, weights), *args)
        added[s] = credited(fuse([*per, new[s]], .75, [*weights, 4]), *args)
        if replace_x:
            index = names.index(spec['replace_stream'])
            replaced = per.copy()
            replaced[index] = new[s]
            replacement[s] = credited(fuse(replaced, .75, weights), *args)
        old_pool[s] = sum(per, [])
    cases = {'baseline': base, 'add4': added}
    if replace_x:
        cases['replace'] = replacement
    replay = None
    if spec.get('reference'):
        saved = asset_bank(root, spec['reference'], stems)
        replay = {'exact_images': sum(base[s] == saved[s] for s in stems),
                  'images': len(stems), 'policy': 'diagnostic only; preserve actual numerical output'}
    return cases, old_pool, new, replay


def baseline_streams(spec):
    """Reuse the pinned R14 member index, in original V16 order and weights."""
    if not spec.get('streams_from_r14'):
        return spec['streams']
    index_path = Path(__file__).with_name('docs') / 'MMD_R14_assets.json'
    if P.sha(index_path) != spec['r14_index_sha256']:
        raise ValueError('Frozen R14 member index changed')
    assets = P.read(index_path)['train1400_assets']
    yolo = [a for a in assets if a['id'].startswith('F1/')]
    denom = sum(a['f1_weight'] for a in yolo)
    records = [{**a['candidate'], 'name': a['id'], 'selector': a.get('json_selector') or '',
                'weight': a['f1_weight'] * 3.5 / denom} for a in yolo]
    for name, weight in [('RT1400-1024', 2), ('DEIM-Native-Final', 2), ('RF-native-Final', 4)]:
        a = next(a for a in assets if a['id'] == name)
        records.append({**a['candidate'], 'name': name, 'weight': weight, 'nms': .7})
    return records + spec['streams']


def truth_inputs(root, spec, stems, labels_dir=None, dimensions=None, dimensions_from_coco=None):
    if labels_dir:
        truth = {s: read_labels(labels_dir / (s + '.txt'))[0] for s in stems}
    else:
        truth = asset_bank(root, spec['truth'], stems)
    if sum(map(len, truth.values())) != 4028:
        raise ValueError('Expected original H600 4028 GT')
    if dimensions_from_coco:
        dims = {Path(im['file_name']).stem: [im['width'], im['height']]
                for im in P.read(dimensions_from_coco)['images']}
    else:
        dims = P.read(dimensions or checked(root, spec['dimensions']))
    if not set(stems) <= set(dims) or any(len(dims[s]) != 2 or min(dims[s]) <= 0 for s in stems):
        raise ValueError('Image dimensions do not cover H600')
    return truth, dims


def check_assets(root, spec, single_only=False, labels_dir=None, dimensions=None, dimensions_from_coco=None):
    """Check existing bytes before a long training job, without rescoring H600."""
    records = [spec['manifest']]
    if not labels_dir:
        records.append(spec['truth'])
    if not dimensions and not dimensions_from_coco:
        records.append(spec['dimensions'])
    if not single_only:
        records += [spec['folds'], *spec['heads'], *baseline_streams(spec)]
        if spec.get('reference'):
            records.append(spec['reference'])
    seen = {}
    for record in records:
        if record['path'] in seen:
            if seen[record['path']] != record['sha256']:
                raise ValueError('Conflicting asset identity: ' + record['path'])
            continue
        checked(root, record)
        seen[record['path']] = record['sha256']
    stems = [p.stem for p in validation_images(checked(root, spec['manifest']), Path('.'))]
    truth_inputs(root, spec, stems, labels_dir, dimensions, dimensions_from_coco)
    if labels_dir:
        seen.update({str(labels_dir / (s + '.txt')): P.sha(labels_dir / (s + '.txt')) for s in stems})
    for path in (dimensions, dimensions_from_coco):
        if path:
            seen[str(path)] = P.sha(path)
    return {'passed': True, 'baseline': spec['name'], 'verified': seen,
            'scope': 'asset bytes only; no new predictions or AP'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidates', type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--check', action='store_true', help='verify scoring assets before training; no candidate needed')
    p.add_argument('--asset-root', type=Path, default=Path('.'))
    p.add_argument('--baseline-spec', type=Path, default=DEFAULT_SPEC)
    p.add_argument('--single-only', action='store_true')
    p.add_argument('--labels-dir', type=Path)
    p.add_argument('--dimensions', type=Path)
    p.add_argument('--dimensions-from-coco', type=Path, help='image dimensions only; GT still comes from original labels')
    p.add_argument('--replace-x', action='store_true', help='one optional predeclared replacement control')
    args = p.parse_args()
    if args.check == bool(args.candidates):
        p.error('choose --check OR --candidates')
    if args.single_only and args.replace_x:
        p.error('--replace-x requires fusion')
    P.configure_cpu_environment()
    from threadpoolctl import threadpool_limits
    from postproc_eval import submit
    from r9_cpu.d2_rt_duplicates_lib import nms
    start = time.monotonic()
    spec = P.read(args.baseline_spec)
    root = args.asset_root.resolve()
    if args.check:
        result = check_assets(root, spec, args.single_only, args.labels_dir, args.dimensions, args.dimensions_from_coco)
        args.output.mkdir(parents=True, exist_ok=False)
        P.write(args.output / 'report.json', result)
        print(args.output / 'report.json')
        return
    stems = [p.stem for p in validation_images(checked(root, spec['manifest']), Path('.'))]
    truth, dims = truth_inputs(root, spec, stems, args.labels_dir, args.dimensions, args.dimensions_from_coco)
    report, bank, validation = export(args.candidates, stems)
    args.output.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=2):
        native_nms = {s: nms(bank[s], .7) for s in stems}
        cases = {'single_raw': {s: submit(bank[s], 0) for s in stems},
                 'single_nms70': {s: submit(native_nms[s], 0) for s in stems}}
        old_pool, replay = None, None
        if not args.single_only:
            more, old_pool, native_nms, replay = fusion(root, spec, stems, bank, args.replace_x)
            cases.update(more)
        results = {}
        for name, rows in cases.items():
            path = args.output / (name + '.json.gz')
            save_bank(path, rows)
            results[name] = {'metrics': metrics(truth, rows), 'prediction_sha256': P.sha(path),
                             'prediction_path': str(path), 'rows': sum(map(len, rows.values()))}
        diagnostics = coverage(truth, dims, cases, old_pool, bank, native_nms)
    result = {'protocol': 'mmd-r38-r39-evaluation-v1', 'input_report': report, 'validation': validation,
              'baseline': spec['name'], 'baseline_spec_sha256': P.sha(args.baseline_spec),
              'baseline_contains_train2000': spec.get('training_overlap', False),
              'new_parent_training_overlap': False, 'strict_causal_claim': False,
              'limitation': 'Historical H600: image holdout for new Train1400 parent, repeated selection and shared scenes. Train2000 baseline comparisons are training-internal on that baseline side.',
              'results': results, 'coverage': diagnostics, 'baseline_replay': replay,
              'head_fits': 0, 'versions': {n: version(n) for n in ('numpy', 'scikit-learn', 'joblib', 'ensemble-boxes')},
              'seconds': time.monotonic() - start, 'code_sha256': P.sha(__file__),
              'source_sha256': {name: P.sha(Path(__file__).with_name(name)) for name in
                                ('r38_r39_credit.py', 'e05_competition_eval.py', 'postproc_eval.py', 'r15_score.py')}}
    if 'baseline' in results:
        result['delta_vs_baseline_pp'] = {name: {k: 100 * (results[name]['metrics'][k] - results['baseline']['metrics'][k])
                                                for k in P.KEYS} for name in cases if name != 'baseline'}
    P.write(args.output / 'report.json', result)
    print(args.output / 'report.json')


if __name__ == '__main__':
    main()
