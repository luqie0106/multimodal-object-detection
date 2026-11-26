"""CPU-only exploratory evaluation of YOLO26 one-to-many candidates on H600."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import r8_e0 as e0
from e05_competition_eval import CLASSES, read_labels, valid_box
from r4b_collect_candidates import digest
from r7_11m_complement import load_rows
from train_bt import atomic_write

PROTOCOL = 'r8-yolo26-o2m-candidates-v1'
OPTIONS = {'imgsz': 1024, 'conf': .001, 'iou': .7, 'max_det': 1000,
           'rect': True, 'half': False, 'batch': 1, 'nms': True}


def inspect_run(run_name, weights_sha256, *, repo=Path('.'), runner=subprocess.run):
    """Delegate full marker/checkpoint admission to YOLO26's CPU inspect command."""
    marker = repo / 'runs' / 'rgbdt' / run_name / 'r8_yolo26_complete.json'
    if not marker.is_file():
        raise ValueError(f'Missing completed YOLO26 marker: {marker}')
    cmd = [sys.executable, str(repo / 'r8_yolo26.py'), 'inspect', '--name', run_name,
           '--weights-sha256', weights_sha256, '--complete']
    completed = runner(cmd, cwd=repo, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if completed.returncode != 0:
        raise ValueError(f'YOLO26 CPU inspect failed: {completed.stderr.strip()}')
    try:
        record = json.loads(marker.read_bytes())
    except (ValueError, UnicodeError) as exc:
        raise ValueError('Invalid YOLO26 completion marker') from exc
    if record.get('run') != run_name:
        raise ValueError('Completion marker run identity differs')
    if record.get('initial_weights_sha256') != weights_sha256:
        raise ValueError('Completion marker initial weights SHA256 differs')
    if record.get('completed_epochs') != record.get('planned_epochs'):
        raise ValueError('Completion marker does not report a complete schedule')
    marker_line = next((line for line in completed.stdout.splitlines()
                        if line.startswith('R8_YOLO26_CHECKPOINT ')), None)
    if marker_line is None:
        raise ValueError('YOLO26 complete inspect returned no checkpoint record')
    try:
        inspected = json.loads(marker_line.removeprefix('R8_YOLO26_CHECKPOINT '))
    except ValueError as exc:
        raise ValueError('YOLO26 inspect returned invalid checkpoint JSON') from exc
    if inspected != record:
        raise ValueError('YOLO26 inspected checkpoint differs from completion marker')
    return {'marker': record, 'inspected': inspected,
            'inspect_stdout': completed.stdout.strip(), 'inspect_command': cmd}


def validate_report(cache, report, stems, run_name, checkpoint_sha256):
    identity = json.loads(report.read_bytes())
    if (identity.get('protocol') != PROTOCOL or identity.get('candidate_name') != run_name
            or identity.get('scope') != 'holdout' or identity.get('preview') is not False
            or identity.get('images') != len(stems) or identity.get('image_stems') != list(stems)
            or identity.get('classes') != list(CLASSES)
            or identity.get('candidate_sha256') != digest(cache)
            or identity.get('checkpoint_sha256') != checkpoint_sha256
            or identity.get('nms') is not True or identity.get('head') != 'one2many'
            or identity.get('prediction_options') != OPTIONS
            or identity.get('mapping_audit', {}).get('passed') is not True
            or identity.get('mapping_audit', {}).get('image_count') != len(stems)):
        raise ValueError('YOLO26 candidate scope, provenance, head, or options differ')
    return identity


def run(args, *, inspector=inspect_run):
    if args.repeats < 200:
        raise ValueError('Formal E0 requires at least 200 paired scene draws')
    if args.output.exists():
        raise FileExistsError(args.output)
    stems, channels, weights, members = e0.f1_holdout(args.dataset, args.val_list)
    from bt1ab_candidate_eval import decode_members, load_cache
    from r3_evaluate import CACHE
    from r4b_collect_candidates import HOLDOUT_HASH
    members.update(decode_members(load_cache(CACHE, HOLDOUT_HASH, set(stems)), ('b1024',)))
    # Exact model marker admission is run through the owning module's inspect command,
    # which performs the full checkpoint validation with map_location=CPU.
    run_identity = inspector(args.run_name, args.weights_sha256, repo=args.repo)
    cache, report = args.candidate_dir / 'candidates.json.gz', args.candidate_dir / 'report.json'
    identity = validate_report(cache, report, stems, args.run_name, run_identity['marker']['checkpoint_sha256'])
    candidate = load_rows(cache, stems)
    if any(not valid_box(box) for rows in candidate.values() for box in rows):
        raise ValueError('Invalid YOLO26 candidate box')
    truth = {s: read_labels(args.dataset / 'labels' / f'{s}.txt')[0] for s in stems}
    scenes = json.loads(args.scenes.read_bytes())['scene_groups']
    if not set(stems) <= scenes.keys():
        raise ValueError('Scene evidence missing H600 IDs')
    novel = set(json.loads(args.scene_lists.read_bytes())['novel'])
    if not novel <= set(stems) or not novel or novel == set(stems):
        raise ValueError('Novel/seen definitions must partition H600')
    cases = e0.fusion_cases(stems, channels, weights, members, candidate)
    scores = {n: e0.metrics(truth, rows) for n, rows in cases.items()}
    if abs(scores['F1']['mAP50-95'] - .498448599) > 1e-7:
        raise ValueError('Frozen F1 score failed reproduction')
    singles = {n: e0.metrics(truth, rows) for n, rows in {'YOLO26': candidate, **{n: members[n] for n in e0.POOL}}.items()}
    grouped = {}
    for s in stems:
        grouped.setdefault(scenes[s], []).append(s)
    per_scene = {}
    for group, ss in sorted(grouped.items()):
        local = {n: e0.metrics({s: truth[s] for s in ss}, {s: rows[s] for s in ss}) for n, rows in cases.items()}
        per_scene[group] = {'images': len(ss), 'gt_counts': {c: sum(b.category == i for s in ss for b in truth[s]) for i, c in enumerate(CLASSES)},
                            'delta_pp': {n: e0.delta(local['F1'], local[n]) for n in e0.VARIANTS},
                            'coverage': {n: e0.complement({s: truth[s] for s in ss}, {s: cases['F1'][s] for s in ss}, {s: cases[n][s] for s in ss}) for n in e0.VARIANTS}}
    complement = e0.candidate_protocol(truth, members, candidate)
    # E0's established schema calls the added candidate RT. Persist its value
    # under the truthful model label and retain the translation as provenance.
    for cutoff in complement['results'].values():
        cutoff['YOLO26'] = cutoff.pop('RT')
    result = {'protocol': 'mmd-r8-yolo26-eval-v1',
              'scope': 'H600 historically selected exploratory holdout; no R1-full',
              'model': 'YOLO26 one2many', 'selection_bias': 'Exploratory historical holdout; candidate selection on this holdout may bias results.',
              'f1_channels': list(channels), 'f1_weights': weights, 'scores': scores, 'single_models': singles,
              'delta_pp': {n: e0.delta(scores['F1'], scores[n]) for n in e0.VARIANTS},
              'per_class_delta_pp': {n: {c: (scores[n]['per_class'][c]['AP50-95'] - scores['F1']['per_class'][c]['AP50-95']) * 100 for c in CLASSES} for n in e0.VARIANTS},
              'per_scene': per_scene, 'complement': complement,
              'e0_candidate_key_mapping': {'RT': 'YOLO26'},
              'post_fusion_coverage': {n: e0.complement(truth, cases['F1'], cases[n]) for n in e0.VARIANTS},
              'top100_retention': {'YOLO26': {'input_boxes': sum(map(len, candidate.values())), 'retained_top100': sum(len(e0.top_predictions(bs)) for bs in candidate.values())}},
              'same_class_scene_comparison': e0.subset_comparison(truth, cases, novel),
              'single_model_same_class_scenes': e0.subset_comparison(truth, {'YOLO26': candidate, **{n: members[n] for n in e0.POOL}}, novel),
              'bootstrap': e0.bootstrap(truth, cases, scenes, args.repeats), 'candidate_provenance': identity,
              'run_inspection': run_identity,
              'evidence_hashes': {str(p): digest(p) for p in (args.scenes, args.scene_lists, args.val_list, CACHE)}}
    # The reused E0 gate expects its internal historical key. Its output names
    # are fusion variants, so feeding this compatibility view cannot relabel
    # the saved candidate or metrics.
    decision_view = dict(result)
    decision_view['complement'] = json.loads(json.dumps(complement))
    for cutoff in decision_view['complement']['results'].values():
        cutoff['RT'] = cutoff.pop('YOLO26')
    result['decision'] = e0.decide(decision_view)
    result['decision']['interpretation'] = result['decision']['interpretation'].replace('RT-L', 'YOLO26s')
    result['decision']['interpretation'] += ' Candidate family/model label is YOLO26; historical selection bias applies.'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(args.output, (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-name', required=True)
    p.add_argument('--weights-sha256', required=True)
    p.add_argument('--candidate-dir', type=Path, required=True)
    p.add_argument('--repo', type=Path, default=Path('.'))
    p.add_argument('--dataset', type=Path, default=Path('datasets/Train2000'))
    p.add_argument('--val-list', type=Path, default=Path('.e02-split/multimodal_val_30.txt'))
    p.add_argument('--scenes', type=Path, default=Path('runs/val/mmd-r4a-scene-reviewed.json'))
    p.add_argument('--scene-lists', type=Path, default=Path('runs/val/mmd-r4-claude-diagnostics/scene_lists.json'))
    p.add_argument('--repeats', type=int, default=200)
    p.add_argument('--output', type=Path, required=True)
    run(p.parse_args())


if __name__ == '__main__':
    main()
