"""R9 CPU-only evidence audit and bounded heterogeneous replay; never runs a model.

audit needs only the standard library. replay uses the project's installed WBF.
Raw caches are mandatory: E0 statistics are never used to synthesize candidates.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path, PureWindowsPath
from random import Random
from statistics import mean

from e05_competition_eval import CLASSES, Box, iou, score_competition, top_predictions, validation_images
from postproc_eval import fuse, submit

E0 = Path('runs/val/mmd-r8-e0/job-20261126-172344/comparison.json')
RT_JOB = Path('runs/val/mmd-r7-rtdetr-jobs/job-20261126-101940')
RT_RUN = Path('runs/rgbdt/mmd-r7-rtdetr-20261126-101940-night')
RT_CACHE = RT_JOB / 'candidate-export/candidates.json.gz'
VAL = Path('.e02-split/multimodal_val_30.txt')
CONFIG = Path('mmd_r4b_frozen.json')
HISTORY = Path('runs/val/mmd-r3-r0r1-b2long-150ep-score')
BT = Path('runs/val/bt1ab-candidate-eval/candidates.json.gz')
FLIP = Path('runs/val/bt1-followups/tta/a1024_flip.json.gz')
SCENES = Path('runs/val/mmd-r4a-scene-reviewed.json')
NEW = ('r1_1280_flip', 'r1_1536', 'r1_tiles_2x2', 'b2long_1280')
# Fixed mechanism comparisons, not a parameter sweep. No fitted parameters.
EXPERIMENTS = ('two-stage-wbf', 'two-stage-yolo-geometry', 'two-stage-rt-geometry', 'late-nms', 'novel-injection')


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, value):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def metrics(score):
    return {'mAP50-95': score['mAP50-95'], 'AP50': score['mAP50'],
            **{f'AP{t}': score['by_iou'][f'{t / 100:.2f}'] for t in (75, 90, 95)}}


def requirements():
    paths = [RT_CACHE, RT_JOB / 'candidate-export/report.json',
             RT_JOB / 'train-attempt-1/exit_code.txt', RT_RUN / 'r7_rtdetr_complete.json',
             RT_RUN / 'r7_rtdetr_provenance.json', *[RT_RUN / 'data' / n for n in ('data.yaml', 'train.txt', 'val.txt')],
             BT, FLIP, HISTORY / 'comparison.json',
             *[HISTORY / f'{c}_candidates.json.gz' for c in ('r0_1024', 'r1_1280', 'b2long_1024')],
             Path('runs/val/mmd-r4b-p0/candidates/r1_tiles_2x2.tiles.json.gz')]
    for channel in NEW:
        paths += [Path('runs/val/mmd-r4b-p0/candidates') / f'{channel}{suffix}' for suffix in ('.json', '.json.gz')]
    return paths


def audit(output):
    e0, config = read(E0), read(CONFIG)
    checked = {}
    for key, expected in e0['evidence_hashes'].items():
        p = Path(key.replace('\\', '/'))
        checked[str(p)] = {'exists': p.is_file(), 'matches': p.is_file() and digest(p) == expected}
    required = requirements()
    missing = [str(p) for p in required if not p.is_file()]
    scores = {n: metrics(s) for n, s in (e0['scores'] | {'RT': e0['single_models']['RT']}).items()}
    result = {'protocol': 'r9-local-audit-v1', 'source_sha256': digest(E0),
              'status': 'blocked_raw_inputs' if missing else 'raw_inputs_present_replay_required',
              'scores_from_original_e0_not_replayed': scores, 'evidence_hashes': checked,
              'missing': missing, 'candidate_report_equals_e0_copy': read(RT_JOB / 'candidate-export/report.json') == e0['provenance']['candidate'],
              'family_weights': dict(Counter()), 'e0_bootstrap': e0['bootstrap'],
              'post_fusion_coverage': e0['post_fusion_coverage'], 'per_class_delta_pp': e0['per_class_delta_pp'],
              'interpretation': 'Original result audit only. No new candidate-level fusion or causal mechanism measurement.'}
    for row in config['versions']['best']['members']:
        family = row['model']
        result['family_weights'][family] = result['family_weights'].get(family, 0) + row['wbf_weight']
    save(output, result)
    command = 'python3 sync_windows.py pull' + ''.join(' \\\n  --file ' + p for p in missing)
    output.with_suffix('.pull.zsh').write_text(command + '\n')
    print(json.dumps({'status': result['status'], 'missing': len(missing), 'output': str(output)}))


def load_rows(path, stems):
    with gzip.open(path, 'rt') as stream:
        rows = json.load(stream)
    if set(rows) != set(stems):
        raise ValueError(f'Candidate IDs differ: {path}')
    return {s: [Box(int(r[0]), tuple(r[1:5]), float(r[5])) for r in rows[s]] for s in stems}


def best_overlap(box, rows):
    return max((iou(box.xyxy, b.xyxy) for b in rows if b.category == box.category), default=0.)


def nms_candidates(rows):
    kept = []
    for b in sorted(rows, key=lambda b: -b.confidence):
        if best_overlap(b, kept) <= .75:
            kept.append(b)
    return kept


def late_nms(rows):
    return submit(nms_candidates(rows), 0)


def geometry_swap(fused, source):
    # Scores/count/order remain fixed. Reuse each source at most once.
    used, out = set(), []
    for b in fused:
        overlap, index = max(((iou(b.xyxy, a.xyxy), j) for j, a in enumerate(source)
                              if j not in used and a.category == b.category), default=(0., -1))
        if overlap > .75:
            used.add(index)
            b = replace(b, xywh=source[index].xywh)
        out.append(b)
    return out


def variants(yolo, rt):
    staged = submit(fuse([yolo, rt], .75, [1, 1]), 0)
    return {'two-stage-wbf': staged, 'two-stage-yolo-geometry': geometry_swap(staged, yolo),
            'two-stage-rt-geometry': geometry_swap(staged, rt), 'late-nms': late_nms([*yolo, *rt]),
            'novel-injection': submit([*yolo, *[b for b in rt if best_overlap(b, yolo) <= .5]], 0)}


def quality_diagnostics(truth, predictions):
    bins = defaultdict(list)
    high_bad = low_good = 0
    for s, rows in predictions.items():
        for b in rows:
            overlap = best_overlap(b, truth[s])
            bins[min(int(b.confidence * 10), 9)].append((b.confidence, overlap))
            high_bad += b.confidence >= .75 and overlap < .5
            low_good += b.confidence < .25 and overlap >= .75
    # Deliberately a geometry-coverage diagnostic, not calibrated one-to-one TP probability.
    return {'label': 'same-class maximum IoU; allows duplicates; not detection ECE',
            'high_score_bad_geometry': high_bad, 'low_score_good_geometry': low_good,
            'bins': {str(k): {'n': len(v), 'mean_conf': mean(a for a, _ in v),
                             'mean_best_iou': mean(b for _, b in v),
                             'coverage75_fraction': mean(b >= .75 for _, b in v)} for k, v in sorted(bins.items())}}


def size_coverage(truth, predictions, dimensions):
    """GT-area geometry coverage, not area AP or one-to-one recall."""
    groups = defaultdict(list)
    for s, targets in truth.items():
        width, height = dimensions[s]
        for gt in targets:
            side = (gt.xywh[2] * width * gt.xywh[3] * height) ** .5
            band = 'small' if side < 32 else 'medium' if side < 96 else 'large'
            groups[band].append(best_overlap(gt, predictions[s]))
    return {band: {'gt_count': len(values), 'best_iou_mean': mean(values),
                   'coverage': {str(t): mean(v >= t for v in values) for t in (.5, .75, .9, .95)}}
            for band, values in groups.items()}


def bootstrap(truth, cases, scenes, repeats):
    if repeats < 200:
        raise ValueError('Require at least 200 scene bootstrap draws')
    groups = defaultdict(list)
    for s in truth:
        groups[scenes[s]].append(s)
    blocks = [groups[g] for g in sorted(groups)]
    rng, deltas, absent = Random(9), defaultdict(list), Counter()
    for iteration in range(repeats):
        sampled = [s for block in rng.choices(blocks, k=len(blocks)) for s in block]
        gt = dict(enumerate(truth[s] for s in sampled))
        present = {g.category for gs in gt.values() for g in gs}
        absent.update(CLASSES[c] for c in range(12) if c not in present)
        scores = {n: metrics(score_competition(gt, dict(enumerate(rows[s] for s in sampled)))) for n, rows in cases.items()}
        for n in EXPERIMENTS:
            deltas[n].append({k: (v - scores['F1'][k]) * 100 for k, v in scores[n].items()})
        if (iteration + 1) % 20 == 0:
            print(f'R9 bootstrap {iteration + 1}/{repeats}', flush=True)
    def interval(values):
        xs = sorted(values)
        return [xs[int((len(xs) - 1) * q)] for q in (.025, .975)]
    return {'seed': 9, 'repeats': repeats, 'blocks': len(blocks), 'absent_class_draws': dict(absent),
            'method': 'Paired scene percentile, floor empirical quantiles; exploratory, no selection correction',
            'variants': {n: {k: {'ci95_pp': interval([v[k] for v in vs]),
                                 'positive_fraction': mean(v[k] > 0 for v in vs)} for k in vs[0]} for n, vs in deltas.items()}}


def load_inputs(train_zip):
    missing = [str(p) for p in requirements() if not p.is_file()]
    if missing:
        raise FileNotFoundError('Missing raw evidence; run audit for pull command: ' + ', '.join(missing))
    # Reuse authoritative F1 loaders, identity checks, scorer and WBF unchanged.
    from r7_11m_complement import f1_holdout
    stems, channels, weights, members = f1_holdout(Path('datasets/Train2000'), VAL)
    e0 = read(E0)
    for key, expected in e0['provenance']['hashes'].items():
        portable = key.replace('\\', '/')
        if portable.startswith('C:/Users/96451/projects/mmd/'):
            portable = portable[len('C:/Users/96451/projects/mmd/'):]
        if digest(Path(portable)) != expected:
            raise ValueError(f'Original E0 evidence changed: {portable}')
    train, val = [[PureWindowsPath(s).stem.casefold() for s in (RT_RUN / 'data' / name).read_text(encoding='utf-8-sig').splitlines() if s.strip()]
                  for name in ('train.txt', 'val.txt')]
    if len(train) != 1400 or len(set(train)) != 1400 or len(val) != 600 or set(train) & set(val) or set(val) != {s.casefold() for s in stems}:
        raise ValueError('RT 1400/600 split differs')
    for name, expected in e0['provenance']['complete']['split_sha256'].items():
        if digest(RT_RUN / 'data' / name) != expected:
            raise ValueError(f'RT split bytes changed: {name}')
    rt = load_rows(RT_CACHE, stems)
    from r4a_quality_geometry import read_truth_archive
    images = {p.stem: p.name for p in validation_images(VAL, Path('.'))}
    truth, dimensions = read_truth_archive(train_zip, images)
    return stems, channels, weights, members, rt, truth, dimensions


def replay(args):
    stems, channels, weights, members, rt, truth, dimensions = load_inputs(args.train_zip)
    cases = {'F1': {}, **{n: {} for n in EXPERIMENTS}}
    for s in stems:
        yolo = submit(fuse([members[c][s] for c in channels], .75, weights), 0)
        cases['F1'][s] = yolo
        for n, rows in variants(yolo, rt[s]).items():
            cases[n][s] = rows
    scores = {n: score_competition(truth, rows) for n, rows in cases.items()}
    if abs(scores['F1']['mAP50-95'] - .4984485990872848) > 1e-7:
        raise ValueError('Frozen F1 baseline failed reproduction')
    scenes = read(SCENES)['scene_groups']
    per_scene = {}
    for group in sorted({scenes[s] for s in stems}):
        ss = [s for s in stems if scenes[s] == group]
        per_scene[group] = {'images': len(ss), 'gt': dict(Counter(CLASSES[g.category] for s in ss for g in truth[s])),
                            'scores': {n: metrics(score_competition({s: truth[s] for s in ss}, {s: rows[s] for s in ss})) for n, rows in cases.items()}}
    save(args.output, {'protocol': 'r9-heterogeneous-replay-v1', 'status': 'exploratory_replayed',
         'scope': 'H600 historically reused; no full models or Test1000', 'experiments': list(EXPERIMENTS),
         'checkpoint_verification': 'Candidate/complete/provenance pinned to original E0; checkpoint binary is not rehashed locally',
         'scores': scores, 'metrics': {n: metrics(v) for n, v in scores.items()},
         'quality': {n: quality_diagnostics(truth, rows) for n, rows in {'F1': cases['F1'], 'RT': {s: top_predictions(rt[s]) for s in stems}}.items()},
         'size_coverage_not_AP': {n: size_coverage(truth, rows, dimensions) for n, rows in cases.items()},
         'per_scene': per_scene, 'bootstrap': bootstrap(truth, cases, scenes, args.repeats),
         'input_sha256': {str(p): digest(p) for p in [*requirements(), VAL, CONFIG, SCENES, Path(__file__)]}})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('audit', 'replay'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--train-zip', type=Path, default=Path.home() / 'Downloads/Train2000.zip')
    p.add_argument('--repeats', type=int, default=200)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    audit(args.output) if args.mode == 'audit' else replay(args)


if __name__ == '__main__':
    main()
