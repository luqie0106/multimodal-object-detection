"""Fold-local calibration and soft competitive fusion on cached H600 detections."""
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
if os.name != 'nt':
    raise RuntimeError('Windows CPU research only')
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import time

import joblib
import numpy as np
from sklearn.isotonic import IsotonicRegression
from threadpoolctl import threadpool_limits

import r15_score as P
import r38_r39_evaluate as E
from e05_competition_eval import Box, CLASSES
from r9_cpu.d2_rt_duplicates_lib import nms
from r9_cpu.util import same_class_iou
from research.r38_round8.increment import assets, resource
from research.r38_round8.joint import add_errors, empty_errors, errors, transitions
from research.r43.analyze import load
from research.r44.calibrated_ops import contract_checks, linear_soft_nms, score_vote
from research.r44.run import families
from research.round8.box_api import quality

PROTOCOL = Path('research/r44/calibrated_protocol.json')
R43 = Path('runs/research/mmd-r43/analysis-01/evidence')
METHODS = ('RawSoft', 'CalibratedSoft', 'CalibratedVote', 'CalibratedFamilyVote')
TABLE_COLUMNS = ('source_id', 'category', 'cx', 'cy', 'width', 'height', 'score', 'target_iou')


def clip_valid(rows, min_score):
    """Clip normalized corners and retain every nonempty, finite candidate."""
    result = []
    for box in rows:
        if (not 0 <= int(box.category) < len(CLASSES)
                or not np.isfinite((*box.xywh, box.confidence)).all()
                or not (min_score < box.confidence <= 1)
                or box.xywh[2] <= 0 or box.xywh[3] <= 0):
            continue
        x1, y1, x2, y2 = np.clip(np.asarray(box.xyxy, dtype=np.float64), 0, 1)
        if x2 <= x1 or y2 <= y1:
            continue
        result.append(Box(int(box.category), ((x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1),
                          float(box.confidence)))
    return result


def candidate_labels(gt, rows):
    """Maximum same-class GT IoU; unmatched classes and empty images get zero."""
    if not rows or not gt:
        return np.zeros(len(rows), dtype=np.float64)
    matrix = same_class_iou(gt, rows)
    return matrix.max(axis=1)


def build_task(task):
    shard, stems, truth, records, extras, family_ids, min_score, out = task
    start = time.monotonic()
    dest = Path(out) / f'shard-{shard}'
    dest.mkdir()

    # Existing parent-specific NMS is retained. The new C4 parent uses .90;
    # C3 and Best keep the .70 convention used in the frozen R44 study.
    source_records = list(records) + [extras[n] for n in ('C3', 'Best', 'C4')]
    banks = [load(rec, stems) for rec in records]
    extra = {name: load(extras[name], stems) for name in ('C3', 'Best', 'C4')}
    extra['C3'] = {s: nms(clip_valid(extra['C3'][s], min_score), .7) for s in stems}
    extra['Best'] = {s: nms(clip_valid(extra['Best'][s], min_score), .7) for s in stems}
    extra['C4'] = {s: nms(clip_valid(extra['C4'][s], min_score), .9) for s in stems}
    banks.extend(extra[n] for n in ('C3', 'Best', 'C4'))
    names = [rec['name'] for rec in records] + ['C3', 'Best', 'C4']
    assert len(names) == len(family_ids) == 22

    rows_by_image = []
    offsets = [0]
    counts = Counter()
    for stem in stems:
        image_rows = []
        gt = truth[stem]
        for sid, bank in enumerate(banks):
            candidates = clip_valid(bank[stem], min_score)
            labels = candidate_labels(gt, candidates)
            for box, target in zip(candidates, labels):
                image_rows.append((sid, box.category, *box.xywh, box.confidence, float(target)))
            counts[names[sid]] += len(candidates)
        rows_by_image.extend(image_rows)
        offsets.append(len(rows_by_image))

    table = np.asarray(rows_by_image, dtype=np.float64).reshape(-1, len(TABLE_COLUMNS))
    np.savez_compressed(dest / 'candidates.npz', table=table,
                        offsets=np.asarray(offsets, dtype=np.int64),
                        stems=np.asarray(stems, dtype='U'))
    report = dict(shard=shard, stems=stems, rows=len(table), source_rows=dict(counts),
                  seconds=time.monotonic()-start, resource=resource(), exit_code=0)
    P.write(dest / 'build.json', report)
    return str(dest)


def fit_models(shards, folds_by_stem, source_names, out):
    """Fit one score-to-localization calibrator per source and held-out fold."""
    start = time.monotonic()
    source_data = {sid: dict(score=[], target=[], fold=[]) for sid in range(len(source_names))}
    for folder in map(Path, shards):
        with np.load(folder / 'candidates.npz', allow_pickle=False) as z:
            table, offsets, stems = z['table'], z['offsets'], z['stems'].tolist()
        for image_index, stem in enumerate(stems):
            lo, hi = int(offsets[image_index]), int(offsets[image_index+1])
            if hi <= lo:
                continue
            rows = table[lo:hi]
            fold = folds_by_stem[stem]
            for sid in np.unique(rows[:, 0].astype(np.int32)):
                selected = rows[:, 0].astype(np.int32) == sid
                source_data[int(sid)]['score'].append(rows[selected, 6])
                source_data[int(sid)]['target'].append(rows[selected, 7])
                source_data[int(sid)]['fold'].append(np.full(int(selected.sum()), fold, dtype=np.int8))

    records = []
    models_dir = Path(out) / 'models'
    models_dir.mkdir()
    for sid, source in enumerate(source_names):
        scores = np.concatenate(source_data[sid]['score']) if source_data[sid]['score'] else np.empty(0)
        targets = np.concatenate(source_data[sid]['target']) if source_data[sid]['target'] else np.empty(0)
        folds = np.concatenate(source_data[sid]['fold']) if source_data[sid]['fold'] else np.empty(0, np.int8)
        if not len(scores):
            raise ValueError(f'No candidates available to calibrate source {source}')
        for held_fold in range(5):
            train = folds != held_fold
            test = folds == held_fold
            if not train.any() or not test.any():
                raise ValueError(f'Empty calibration partition for {source}, fold {held_fold}')
            model = IsotonicRegression(y_min=0., y_max=1., out_of_bounds='clip')
            model.fit(scores[train], targets[train])
            path = models_dir / f'score-{sid:02d}-{held_fold}.joblib'
            joblib.dump(model, path)
            records.append(dict(source=source, source_id=sid, held_fold=held_fold,
                                path=str(path), sha256=P.sha(path), train_rows=int(train.sum()),
                                heldout_rows=int(test.sum()), target='maximum_same_class_gt_iou'))
    P.write(Path(out) / 'calibration_models.json', dict(records=records, seconds=time.monotonic()-start,
                                                        source_names=source_names, exit_code=0))
    return records


def score_task(task):
    shard, folds_by_stem, model_records, family_ids, protocol, truth, baseline, out = task
    with threadpool_limits(limits=1):
        return score_shard(shard, folds_by_stem, model_records, family_ids,
                           protocol, truth, baseline, out)


def score_shard(shard, folds_by_stem, model_records, family_ids, protocol, truth, baseline, out):
    start = time.monotonic()
    folder = Path(shard)
    with np.load(folder / 'candidates.npz', allow_pickle=False) as z:
        table, offsets, stems = z['table'], z['offsets'], z['stems'].tolist()
    models = {(r['source_id'], r['held_fold']): joblib.load(r['path']) for r in model_records}
    methods = {name: {} for name in METHODS}
    counts = Counter()
    oof_scores = np.empty(len(table), dtype=np.float64)
    for image_index, stem in enumerate(stems):
        lo, hi = int(offsets[image_index]), int(offsets[image_index+1])
        rows = table[lo:hi]
        proposals_raw, proposals_cal, proposal_families = [], [], []
        if len(rows):
            source_ids = rows[:, 0].astype(np.int32)
            calibrated = rows[:, 6].copy()
            for sid in np.unique(source_ids):
                ix = np.flatnonzero(source_ids == sid)
                calibrated[ix] = models[(int(sid), folds_by_stem[stem])].predict(rows[ix, 6])
            oof_scores[lo:hi] = np.clip(calibrated, 0, 1)
            for row, cal_score in zip(rows, calibrated):
                sid, category = int(row[0]), int(row[1])
                xywh = tuple(map(float, row[2:6]))
                proposals_raw.append(Box(category, xywh, float(row[6])))
                proposals_cal.append(Box(category, xywh, float(np.clip(cal_score, 0, 1))))
                proposal_families.append(family_ids[sid])

        raw = linear_soft_nms(proposals_raw, threshold=protocol['soft_threshold'],
                              min_score=protocol['min_score'], max_output=protocol['max_output'])
        calibrated = linear_soft_nms(proposals_cal, threshold=protocol['soft_threshold'],
                                     min_score=protocol['min_score'], max_output=protocol['max_output'])
        family_vote = score_vote(calibrated, proposals_cal, family_ids=proposal_families,
                                 sigma=protocol['vote_sigma'])
        vote = score_vote(calibrated, proposals_cal, sigma=protocol['vote_sigma'])
        methods['RawSoft'][stem] = raw
        methods['CalibratedSoft'][stem] = calibrated
        methods['CalibratedVote'][stem] = vote
        methods['CalibratedFamilyVote'][stem] = family_vote
        counts['all_pool_rows'] += len(rows)
        for name in METHODS:
            counts[name + '_output_rows'] += len(methods[name][stem])

    coverage = {'baseline': np.concatenate([quality(truth[s], baseline[s]) for s in stems])}
    for name in METHODS:
        E.save_bank(folder / f'{name}.json.gz', methods[name])
        coverage[name] = np.concatenate([quality(truth[s], methods[name][s]) for s in stems])
    np.savez_compressed(folder / 'coverage.npz', **coverage)
    np.savez_compressed(folder / 'calibrated_oof.npz', scores=oof_scores,
                        offsets=offsets, stems=np.asarray(stems, dtype='U'))
    report = dict(stems=stems, counts=dict(counts), seconds=time.monotonic()-start,
                  calibrated_oof_sha256=P.sha(folder / 'calibrated_oof.npz'),
                  coverage_sha256=P.sha(folder / 'coverage.npz'),
                  calibrated_ops_sha256=P.sha('research/r44/calibrated_ops.py'),
                  resource=resource(), torch_imported='torch' in sys.modules, exit_code=0)
    P.write(folder / 'score.json', report)
    return str(folder)


def main(out):
    started = time.monotonic()
    protocol = P.read(PROTOCOL)
    delivery = P.read('runs/ops/r43-production/mac-delivery-receipt.json')
    assert delivery['exit_code'] == 0
    out.mkdir(parents=True, exist_ok=False)
    checks = contract_checks()
    P.write(out / 'contract_checks.json', checks)

    spec = P.read('mmd_r38_r39_v16.json')
    verified = E.check_assets(Path('.'), spec)
    previous = P.read(R43 / 'report.json')
    assert previous['exit_code'] == 0
    baseline_result = previous['results']['CB-V16-C4']
    baseline_path = R43 / 'CB-V16-C4.json.gz'
    assert P.sha(baseline_path) == baseline_result['prediction_sha256']
    baseline = E.unpack(P.read(baseline_path))
    objects, truth, dims, _, pins = assets()
    stems = list(truth)

    desc = P.read('research/round8/box_inputs.json')
    best_record = next(r for r in desc['banks'] if r['name'] == 'Best')
    extras = {
        'C3': dict(path='runs/ops/r38-c3/endpoint/candidates.json.gz',
                   sha256='168e1c920eed4ef801ebb4ce8435debaf43f839ab4abf1fce173bd291466d9cc',
                   name='C3'),
        'Best': {**best_record, 'name': 'Best'},
        'C4': dict(path='runs/incoming/r43-c4/endpoint/candidates.json.gz',
                   sha256='875e5e7a9f569e150c9606fedb6a87e922781157d28b7b8150b2d7eb4d183e08',
                   name='C4'),
    }
    for record in extras.values():
        E.checked(Path('.'), record)
    folds_path = E.checked(Path('.'), spec['folds'])
    fold_records = P.read(folds_path)['folds']
    folds_by_stem = {r['stem']: fold for fold, rows in enumerate(fold_records) for r in rows}
    assert len(folds_by_stem) == len(stems) and set(folds_by_stem) == set(stems)
    scene_sets = [{r['scene'] for r in fold} for fold in fold_records]
    assert all(not scene_sets[i] & scene_sets[j] for i in range(5) for j in range(i))

    records = E.baseline_streams(spec)
    source_names = [r['name'] for r in records] + ['C3', 'Best', 'C4']
    family_ids = families(source_names)
    assert len(source_names) == len(family_ids) == 22
    tasks = [(i, list(chunk), {s: truth[s] for s in chunk}, records, extras,
              family_ids, protocol['min_score'], str(out))
             for i, chunk in enumerate(np.array_split(stems, 4))]
    with ProcessPoolExecutor(max_workers=4) as pool:
        shards = list(pool.map(build_task, tasks))
    model_records = fit_models(shards, folds_by_stem, source_names, out)
    score_tasks = [(folder, folds_by_stem, model_records, family_ids, protocol,
                    {s: truth[s] for s in P.read(Path(folder) / 'build.json')['stems']},
                    {s: baseline[s] for s in P.read(Path(folder) / 'build.json')['stems']}, str(out))
                   for folder in shards]
    with ProcessPoolExecutor(max_workers=4) as pool:
        scored_shards = list(pool.map(score_task, score_tasks))

    predictions = {name: {} for name in METHODS}
    shard_reports = []
    candidate_counts = Counter()
    for folder in map(Path, scored_shards):
        build_report = P.read(folder / 'build.json')
        score_report = P.read(folder / 'score.json')
        shard_reports.append(dict(build=build_report, score=score_report))
        candidate_counts.update(build_report['source_rows'])
        for name in METHODS:
            predictions[name].update(E.unpack(P.read(folder / f'{name}.json.gz')))

    baseline_quality = np.concatenate([quality(truth[s], baseline[s]) for s in stems])
    masks = {}
    for field in ('size', 'scene_slice', 'fold'):
        values = [folds_by_stem[r['stem']] if field == 'fold' else r[field] for r in objects]
        masks[field] = {str(value): np.asarray([x == value for x in values])
                        for value in sorted(set(values))}
    result = {}
    for name, bank in predictions.items():
        score = E.metrics(truth, bank)
        candidate_quality = np.concatenate([quality(truth[s], bank[s]) for s in stems])
        error_counts = empty_errors()
        for stem in stems:
            add_errors(error_counts, errors(truth[stem], bank[stem])[0])
        prior_errors = baseline_result['errors']
        error_delta = {}
        for threshold, bands in error_counts.items():
            old = prior_errors[threshold]
            error_delta[threshold] = {}
            for band, counts in bands.items():
                current = dict(counts)
                before = old.get(band, {})
                error_delta[threshold][band] = {key: current.get(key, 0)-before.get(key, 0)
                                                for key in set(current) | set(before)}
        slices = {field: {key: dict(gt=int(mask.sum()),
                                    changes=transitions(baseline_quality[mask], candidate_quality[mask]))
                          for key, mask in groups.items()} for field, groups in masks.items()}
        path = out / f'{name}.json.gz'
        E.save_bank(path, bank)
        result[name] = dict(metrics=score,
                            delta_pp={key: 100*(score[key]-baseline_result['metrics'][key])
                                      for key in P.KEYS},
                            prediction_sha256=P.sha(path),
                            per_class_delta_pp={c: 100*(v['AP50-95']-
                                baseline_result['metrics']['per_class'][c]['AP50-95'])
                                for c, v in score['per_class'].items()},
                            final_changes=transitions(baseline_quality, candidate_quality),
                            slices=slices, errors=error_counts, top20_error_delta=error_delta)

    report = dict(protocol=protocol, protocol_sha256=P.sha(PROTOCOL), source_sha256=P.sha(__file__),
                  calibrated_ops_sha256=P.sha('research/r44/calibrated_ops.py'),
                  baseline_metrics=baseline_result['metrics'], baseline_prediction_sha256=baseline_result['prediction_sha256'],
                  contract_checks=checks, verified_assets=verified, asset_pins=pins,
                  input_sha256={r['name']: r['sha256'] for r in source_names_records(records, extras)},
                  source_names=source_names, family_ids=family_ids, fold_manifest=spec['folds'],
                  models=model_records, candidate_counts=dict(candidate_counts), shard_reports=shard_reports,
                  results=result, detector_forwards=0, test_reads=0, seconds=time.monotonic()-started,
                  torch_imported='torch' in sys.modules, exit_code=0)
    P.write(out / 'report.json', report)
    print(out / 'report.json', flush=True)


def source_names_records(records, extras):
    return list(records) + [extras[n] for n in ('C3', 'Best', 'C4')]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        main(args.output)
