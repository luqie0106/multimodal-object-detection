"""Score R6 checkpoints against the frozen F1 using cached Historical600 candidates."""
import argparse
import csv
import gzip
import json
from pathlib import Path, PureWindowsPath
from hashlib import sha256
from e05_competition_eval import Box, CLASSES, iou, read_labels, score_competition, write_json
from e06_inference_eval import INFERENCE
from make_results_zip import write_archive, check_archive
from postproc_eval import fuse, submit
from r4b_collect_candidates import digest, inputs, load_cached, save_candidates, runtime_sha256
from r5a_f1_replacement import frozen_state, historical_inputs, recall, candidate_stats

ROOT = Path('runs/val/mmd-r6-score/candidates')
DATASET = Path('datasets/Train2000')
SPLIT = Path('runs/val/mmd-r5a-split.json')


def stems(rows):
    return {PureWindowsPath(row).stem.casefold() for row in rows}


def scopes(split, historical):
    old = stems(Path('.e02-split/multimodal_train_70.txt').read_text().splitlines())
    evaluate = stems(split['splits']['evaluate'])
    groups = split['groups']
    trained_groups = {groups[x] for x in old}
    e84 = historical & evaluate
    return {'historical_600': sorted(historical), 'E84_image_holdout': sorted(e84),
            'scene_isolated_subset': sorted(x for x in e84 if groups[x] not in trained_groups)}, {
                'E300_old_train_overlap': len(evaluate & old),
                'E300_images': len(evaluate), 'E84_count': len(e84),
                'warning': 'Historical600 used for fusion selection. E84 was part of historical validation/search. Scene grouping is approximate.'}


def preflight(stamp, output):
    import torch
    images, fingerprint = inputs('holdout', DATASET)
    recipe, channels, weights, report = frozen_state()
    historical_inputs(images, channels, report)
    split = json.loads(SPLIT.read_bytes())
    subsets, audit = scopes(split, {p.stem.casefold() for p in images})
    records = {}
    for experiment in ('P0', 'P3'):
        run = Path(f'runs/rgbdt/mmd-r6-{experiment.lower()}-{stamp}')
        marker = json.loads((run / 'r6_complete.json').read_bytes())
        frozen = json.loads(Path('mmd_r4b_frozen.json').read_bytes())
        if marker['checkpoint_sha256'] != frozen['models']['r1']['sha256']:
            raise ValueError(f'Unexpected R1 parent: {run}')
        if marker['completed_epochs'] != 20 or marker['source'] != 'r1' or marker['split_sha256'] != digest(SPLIT) or marker['config_sha256'] != digest(Path('mmd_r6_experiments.json')):
            raise ValueError(f'Incomplete or mismatched training: {run}')
        exit_path = Path(f'runs/val/mmd-r5a-r6/job-{stamp}/train/{experiment}/exit_code.txt')
        if exit_path.read_text().strip() != '0':
            raise ValueError(f'Unsuccessful training: {exit_path}')
        with (run / 'results.csv').open() as stream:
            rows = list(csv.DictReader(stream, skipinitialspace=True))
        if len(rows) != 20:
            raise ValueError(f'Expected 20 training rows: {run}')
        best_epoch = max(range(len(rows)), key=lambda n: float(rows[n]['metrics/mAP50-95(B)'])) + 1
        for kind in ('best', 'last'):
            path = run / f'weights/{kind}.pt'
            weight_hash = digest(path)
            if weight_hash != marker['weights_sha256'][path.name]:
                raise ValueError(f'Checkpoint hash differs: {path}')
            checkpoint = torch.load(path, map_location='cpu', weights_only=False)
            model = checkpoint.get('ema') or checkpoint['model']
            state_hash = sha256()
            for name, tensor in model.state_dict().items():
                state_hash.update(name.encode())
                state_hash.update(tensor.detach().cpu().contiguous().numpy().tobytes())
            records[f'{experiment}-{kind}'] = {
                'checkpoint': path.as_posix(), 'checkpoint_sha256': weight_hash,
                'state_sha256': state_hash.hexdigest(), 'best_epoch_from_csv': best_epoch,
                'checkpoint_epoch': checkpoint.get('epoch'), 'complete_sha256': digest(run / 'r6_complete.json')}
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, {'protocol': 'r6-plan-v1', 'records': records, 'image_hash': fingerprint,
                        'subsets': subsets, 'audit': audit, 'split_sha256': digest(SPLIT),
                        'frozen_sha256': digest(Path('mmd_r4b_frozen.json'))})


def cache_record(plan, name):
    record = plan['records'][name]
    return {'channel': record['state_sha256'], 'checkpoint_state_sha256': record['state_sha256'],
            'image_list_sha256': plan['image_hash'], 'grid': 0, 'imgsz': 1280,
            'inference_options': {**INFERENCE, 'imgsz': 1280}, 'protocol': 'r6-candidates-v1',
            'runtime_sha256': runtime_sha256(Path(__file__).resolve().parent),
            'collector_sha256': digest(Path(__file__))}


def collect(plan, name, device):
    images, fingerprint = inputs('holdout', DATASET)
    if fingerprint != plan['image_hash']:
        raise ValueError('Input images changed')
    expected = cache_record(plan, name)
    if load_cached(ROOT, expected) is not None:
        return
    record = plan['records'][name]
    if digest(Path(record['checkpoint'])) != record['checkpoint_sha256']:
        raise ValueError('Checkpoint changed after preflight')
    from ultralytics import YOLO
    model = YOLO(record['checkpoint'])
    if model.names != dict(enumerate(CLASSES)) or model.model.model[0].conv.in_channels != 3:
        raise ValueError('Unexpected classes or channels')
    from r4b_collect_candidates import read_predictions
    predictions = {}
    for index, image in enumerate(images, 1):
        result = model.predict(str(image), device=device, save=False, verbose=False,
                               **expected['inference_options'])[0]
        predictions[image.stem] = read_predictions(result)
        if index % 100 == 0:
            print(f'{name}: {index}/{len(images)}', flush=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    target = ROOT / f"{expected['channel']}.json.gz"
    temporary = target.with_suffix('.tmp')
    save_candidates(temporary, predictions)
    temporary.replace(target)
    write_json(ROOT / f"{expected['channel']}.json", {**expected, 'status': 'complete',
               'candidate_sha256': digest(target)})


def diagnostics(truth, predictions):
    duplicates = 0
    overlaps = []
    for stem, rows in predictions.items():
        used = set()
        for box in sorted(rows, key=lambda b: -b.confidence):
            edges = [(iou(box.xyxy, gt.xyxy), n) for n, gt in enumerate(truth[stem]) if gt.category == box.category]
            overlap, index = max(edges, default=(0, -1))
            overlaps.append(overlap)
            if overlap >= .5:
                duplicates += index in used
                used.add(index)
    return {'duplicate_FP_IoU50': duplicates, 'mean_best_same_class_IoU': sum(overlaps)/max(1,len(overlaps)),
            'recall': recall(truth, predictions), 'candidate_counts': candidate_stats(predictions)}


def score(plan, output):
    if plan['split_sha256'] != digest(SPLIT) or plan['frozen_sha256'] != digest(Path('mmd_r4b_frozen.json')):
        raise ValueError('Scoring inputs changed after preflight')
    images, _ = inputs('holdout', DATASET)
    recipe, channels, weights, report = frozen_state()
    members, _ = historical_inputs(images, channels, report)
    truth = {p.stem: read_labels(DATASET / 'labels' / f'{p.stem}.txt')[0] for p in images}
    variants = {name: load_cached(ROOT, cache_record(plan, name), load_rows=True)[1] for name in plan['records']}
    cases = {'R1': members['r1_1280'], **variants}
    for name, replacement in [('F1', None), *((f'F1-{k}', v) for k,v in variants.items())]:
        cases[name] = {s: submit(fuse([replacement[s] if c == 'r1_1280' and replacement is not None else members[c][s]
                                      for c in channels], .75, weights), 0) for s in truth}
    # A1 has the smallest observed E84 replacement loss. A2 is the best E300 single model.
    for aid in ('A1', 'A2'):
        from r5a_f1_replacement import CACHE_ROOT, expected_cache
        _, image_hash = inputs('holdout', DATASET)
        loaded = load_cached(CACHE_ROOT, expected_cache(aid, images, image_hash), load_rows=True)
        if loaded is None:
            raise FileNotFoundError(f'Missing historical {aid} cache')
        a_rows = loaded[1]
        for name, replacement in variants.items():
            cases[f'F1-{aid}-{name}'] = {s: submit(fuse([
                a_rows[s] if c == 'r0_1024' else replacement[s] if c == 'r1_1280' else members[c][s]
                for c in channels], .75, weights), 0) for s in truth}
    output.mkdir(parents=True, exist_ok=False)
    records = {}
    for name, rows in cases.items():
        folder = output / name
        folder.mkdir()
        write_archive({s: submit(r, 0) for s,r in rows.items()}, folder / 'results.zip')
        official = check_archive(folder / 'results.zip', truth.keys())
        records[name] = {}
        for scope, selected in plan['subsets'].items():
            targets = {s: truth[s] for s in selected}
            predicted = {s: official[s] for s in selected}
            records[name][scope] = {'competition_score': score_competition(targets, predicted),
                                   'diagnostics': diagnostics(targets, predicted)}
        print(name, records[name]['E84_image_holdout']['competition_score']['mAP50-95'], flush=True)
    if records['F1']['historical_600']['competition_score'] != report['cases']['F1']['competition_score']:
        raise ValueError('Frozen F1 replay differs')
    for name, record in records.items():
        baseline = records['F1'] if name.startswith('F1') else records['R1']
        for scope, value in record.items():
            value['delta_map_pp'] = 100*(value['competition_score']['mAP50-95'] - baseline[scope]['competition_score']['mAP50-95'])
    write_json(output / 'comparison.json', {'protocol': 'r6-score-v1', 'cases': records,
        'plan': plan, 'replacement_slot': 'r1_1280',
        'interpretation': 'E84 image holdout already used in historical selection. Scene subset is descriptive only.'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('preflight','collect','score'))
    parser.add_argument('--stamp', default='20261125-124253')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--checkpoint', choices=('P0-best','P0-last','P3-best','P3-last'))
    parser.add_argument('--device', default='0')
    args = parser.parse_args()
    if args.mode == 'preflight':
        preflight(args.stamp, args.output)
    else:
        plan = json.loads(args.plan.read_bytes())
        if args.mode == 'collect':
            collect(plan, args.checkpoint, args.device)
        else:
            score(plan, args.output)

if __name__ == '__main__':
    main()
