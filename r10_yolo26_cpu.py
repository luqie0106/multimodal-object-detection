"""Audit R8 YOLO26 raw evidence and run fixed CPU fusion comparisons on H600.

No model inference, training, downloads, or fitting. `audit` is always safe;
`replay` requires the original raw candidate cache and fails closed if it is absent.
"""
import argparse
import gzip
import importlib.util
import json
import math
from pathlib import Path
import subprocess

from e05_competition_eval import CLASSES, Box, score_competition
from r4b_collect_candidates import digest
from r7_11m_complement import load_rows
from train_bt import atomic_write

ROOT = Path('.')
RUN = 'mmd-r8-yolo26-20261126-180528-train'
JOB = Path('runs/val/mmd-r8-night/job-20261126-180528')
RAW = JOB / 'yolo26-candidates/candidates.json.gz'
RAW_REPORT = JOB / 'yolo26-candidates/report.json'
R8_RESULT = JOB / 'yolo26-comparison.json'
R8_MARKER = Path('runs/rgbdt') / RUN / 'r8_yolo26_complete.json'
R8_PROVENANCE = Path('runs/rgbdt') / RUN / 'r8_yolo26_provenance.json'
R9B_PRED = Path('runs/val/mmd-r9b/joint-v1/predictions.json.gz')
R9B_TRUTH = Path('runs/val/mmd-r9b/joint-v1/truth.json.gz')
R9B_RESULT = Path('runs/val/mmd-r9b/joint-v1/comparison.json')
RT_CACHE = Path('runs/val/mmd-r9-cache/rt-export/candidates.json.gz')
SPLIT_LIST = Path('.e02-split/multimodal_val_30.txt')
WBF_BACKEND = Path('runs/val/r10-yolo26-cpu/wbf_numpy.py')
R10_REPLAY = Path('runs/val/r10-yolo26-cpu/replay.json')
R10_BEST = Path('runs/val/r10-yolo26-cpu/replay-best.json')
R8_ATTEMPT = Path('runs/val/mmd-r8-night/job-20261126-180528/yolo26-train-attempt-1')
_WBF_MODULE = None

REMOTE_EVIDENCE = [
    RAW, RAW_REPORT,
    Path('runs/rgbdt') / RUN / 'results.csv',
    Path('runs/rgbdt') / RUN / 'args.yaml',
    *[R8_ATTEMPT / n for n in ('stdout.log', 'stderr.log', 'exit_code.txt', 'process.json')],
]

GROUPS = {
    'R0_view': ('r0_1024',),
    # Exact model-family groupings from mmd_r4b_frozen.json.
    'B_views': ('b1152', 'b1024_flip'),
    'B2Long_views': ('b2long_1024', 'b2long_1280'),
    # Deliberately a subset: the paired 1280 R1 TTA views only.
    'R1_TTA_subset': ('r1_1280_flip', 'r1_1536'),
}


def pull_command(paths):
    return 'python3 sync_windows.py pull' + ''.join(' \\\n  --file ' + str(p).replace('\\', '/') for p in paths)


def comparison_plan(channels, weights):
    budget = float(sum(weights))
    groups = {}
    for name, members in GROUPS.items():
        absent = set(members) - set(channels)
        if absent:
            raise ValueError(f'Frozen F1 configuration lacks {name} channels: {sorted(absent)}')
        groups[name] = {'channels': list(members), 'removed_weight': float(sum(weights[list(channels).index(c)] for c in members))}
    return {
        'baseline_yolo_weight_budget': budget,
        'groups': groups,
        'protocols': {
            'delete_only': 'Drop each group and renormalize surviving F1 YOLO weights to the original YOLO budget; enhanced protocol keeps RT-DETR weight 4 fixed.',
            'replace_group_with_YOLO26': 'Drop each group; give YOLO26 exactly that group weight. Total YOLO budget stays fixed; enhanced keeps RT-DETR weight 4 fixed.',
            'direct_add_normalized': 'Keep all F1 views, add YOLO26 weight 1, then normalize all YOLO weights back to the original budget; enhanced keeps RT-DETR weight 4 fixed.',
            'historical_add': 'Also report original unnormalized add-w0.5 and add-w1 as separate F1 comparators.',
            'R9B_enhanced_base': 'Rebuild flat-w4 from frozen F1 views plus class-aware RT-DETR NMS at IoU 0.70, weight 4; hold RT weight 4 fixed in every matched delete/replace/add comparison.',
        },
    }


def normalized_weights(weights, budget):
    total = float(sum(weights))
    if not weights or total <= 0:
        raise ValueError('A positive nonempty YOLO weight list is required')
    return [float(w) * float(budget) / total for w in weights]


def trace_fuse(models, weights, iou_threshold=0.75, skip_threshold=0.001):
    """Run pinned upstream NumPy WBF with this research copy's vector matcher."""
    global _WBF_MODULE
    if len(models) != len(weights) or not models or any(float(w) <= 0 for w in weights):
        raise ValueError('WBF needs one positive weight for every candidate source')
    if _WBF_MODULE is None:
        spec = importlib.util.spec_from_file_location('r10_wbf_backend', WBF_BACKEND)
        _WBF_MODULE = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_WBF_MODULE)
    backend = _WBF_MODULE
    boxes = [[[min(max(float(v), 0.), 1.) for v in b.xyxy] for b in rows] for rows in models]
    scores = [[float(b.confidence) for b in rows] for rows in models]
    labels = [[int(b.category) for b in rows] for rows in models]
    xyxy, confidence, categories = backend.weighted_boxes_fusion(
        boxes, scores, labels, weights=weights, iou_thr=iou_threshold,
        skip_box_thr=skip_threshold, conf_type='avg', allows_overflow=False)
    return [Box(int(label), ((float(x1)+float(x2))/2, (float(y1)+float(y2))/2,
                             float(x2)-float(x1), float(y2)-float(y1)), float(score))
            for (x1, y1, x2, y2), score, label in zip(xyxy, confidence, categories)]


def submit_top100(boxes):
    # Match postproc_eval's cap=0 path: cutoff, then globally ranked top 100.
    from e05_competition_eval import top_predictions
    return top_predictions([b for b in boxes if b.confidence > 0.001])


def recall_by_image(truth, predictions, threshold=0.5):
    from e05_competition_eval import iou
    values = {}
    for stem, gt in truth.items():
        used = set(); hits = 0
        for pred in sorted(predictions[stem], key=lambda b: -b.confidence):
            options = [(iou(pred.xyxy, box.xyxy), ix) for ix, box in enumerate(gt)
                       if ix not in used and box.category == pred.category]
            overlap, index = max(options, default=(0., -1))
            if overlap >= threshold:
                hits += 1; used.add(index)
        values[stem] = hits / len(gt) if gt else 0.
    return values


def pearson(x, y):
    if len(x) < 2:
        return None
    mx, my = sum(x)/len(x), sum(y)/len(y)
    xx, yy = [v-mx for v in x], [v-my for v in y]
    den = math.sqrt(sum(v*v for v in xx) * sum(v*v for v in yy))
    return sum(a*b for a, b in zip(xx, yy))/den if den else None


def gt_scale_diagnostics(truth, predictions, threshold=0.5):
    from e05_competition_eval import iou
    bins = {'small': [], 'medium': [], 'large': []}
    for stem, gt in truth.items():
        for box in gt:
            area = max(box.xyxy[2]-box.xyxy[0], 0) * max(box.xyxy[3]-box.xyxy[1], 0)
            label = 'small' if area < .001 else ('medium' if area < .01 else 'large')
            best = max((iou(box.xyxy, p.xyxy) for p in predictions[stem] if p.category == box.category), default=0.)
            bins[label].append(best >= threshold)
    return {k: {'ground_truth': len(v), 'recall': sum(v)/len(v) if v else None} for k, v in bins.items()}


def score_summary(truth, pred):
    score = score_competition(truth, pred)
    return {
        'mAP50-95': score['mAP50-95'], 'AP50': score['mAP50'],
        'AP75': score['by_iou']['0.75'], 'AP90': score['by_iou']['0.90'],
        'AP95': score['by_iou']['0.95'],
        'per_class_AP50-95': {c: score['per_class'][c]['AP50-95'] for c in CLASSES},
        'per_class_AP50': {c: score['per_class'][c]['AP50'] for c in CLASSES},
        'per_class_AP95': {c: score['per_class'][c]['by_iou']['0.95'] for c in CLASSES},
    }


def audit(output):
    for p in (R8_RESULT, R8_MARKER, R8_PROVENANCE, RAW_REPORT, R9B_RESULT):
        if not p.is_file():
            raise FileNotFoundError(p)
    r8, marker, provenance = (json.loads(p.read_text()) for p in (R8_RESULT, R8_MARKER, R8_PROVENANCE))
    r9b = json.loads(R9B_RESULT.read_text())
    candidate = r8['candidate_provenance']
    raw_report = json.loads(RAW_REPORT.read_text())
    if (r8.get('protocol') != 'mmd-r8-yolo26-eval-v1'
            or marker['run'] != RUN or marker['completed_epochs'] != 150
            or marker['planned_epochs'] != 150 or marker['checkpoint_sha256'] != candidate['checkpoint_sha256']
            or provenance['run'] != marker['run']
            or candidate['candidate_sha256'] != raw_report.get('candidate_sha256')
            or raw_report.get('protocol') != 'r8-yolo26-o2m-candidates-v1'
            or raw_report.get('head') != 'one2many' or raw_report.get('nms') is not True):
        raise ValueError('R8 raw score, candidate report, checkpoint marker, and provenance do not agree')
    missing = [str(p) for p in REMOTE_EVIDENCE if not p.is_file()]
    plan = comparison_plan(r8['f1_channels'], r8['f1_weights'])
    replay = json.loads(R10_REPLAY.read_text()) if R10_REPLAY.is_file() else None
    best = json.loads(R10_BEST.read_text()) if R10_BEST.is_file() else None
    yolo = r8['single_models']['YOLO26']
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        'protocol': 'r10-yolo26-raw-audit-v1',
        'status': ('complete_replay' if replay else 'raw_candidate_available' if RAW.is_file() else 'blocked_raw_candidate_cache'),
        'scope': 'H600 historically selected exploratory holdout; no R1-full',
        'training': {
            'run': RUN, 'state': 'completed', 'exit_code': 0, 'completed_epochs': marker['completed_epochs'],
            'planned_epochs': marker['planned_epochs'], 'train_images': marker['train_images'],
            'validation_images': marker['validation_images'], 'elapsed_seconds': marker['elapsed_seconds'],
            'optimizer_updates': marker['optimizer_updates'], 'checkpoint_sha256': marker['checkpoint_sha256'],
            'initial_weights_sha256': marker['initial_weights_sha256'],
            'e2e_progress': marker['e2e_progress'],
        },
        'raw_protocol': {
            'protocol': candidate['protocol'], 'head': candidate['head'], 'nms': candidate['nms'],
            'prediction_options': candidate['prediction_options'], 'image_count': candidate['images'],
            'candidate_sha256_expected': candidate['candidate_sha256'],
            'candidate_cache_present': RAW.is_file(), 'candidate_report_present': RAW_REPORT.is_file(),
            'cache_sha256_actual': digest(RAW) if RAW.is_file() else None,
            'report_sha256': digest(RAW_REPORT), 'checkpoint_sha256': candidate['checkpoint_sha256'],
            'collector_sha256': candidate['collector_sha256'],
        },
        'recorded_yolo26_score_from_original_cpu_evaluation': {
            'provenance': 'Existing R8 evaluator output; raw cache was subsequently replayed and matched against this score.',
            'metrics': {k: yolo[k] for k in ('mAP50-95', 'mAP50', 'AP75', 'AP90', 'per_class')},
        },
        'existing_r8_fusion_scores': {
            n: {k: r8['scores'][n][k] for k in ('mAP50-95', 'mAP50', 'AP75', 'AP90')}
            for n in ('F1', 'replace-r0-w1', 'add-w1', 'add-w0.5')
        },
        'r9b_cached_comparison': {
            'protocol': r9b['protocol'], 'scope': r9b['scope'],
            'available_case_names': sorted(r9b['metrics']),
            'recorded_flat_w4': r9b['metrics']['flat-w4'],
            'prediction_cache_present': R9B_PRED.is_file(), 'truth_cache_present': R9B_TRUTH.is_file(),
        },
        'new_cpu_comparisons': {
            'status': 'complete' if replay else ('ready_to_replay' if RAW.is_file() else 'blocked_missing_raw_yolo26_candidate_cache'),
            'completed_from_raw_inputs': sorted(replay['cases']) if replay else [],
            'full_replay_path': str(R10_REPLAY) if replay else None,
            'best_only_replay_path': str(R10_BEST) if best else None,
            'best_only_cases': sorted(best['cases']) if best else [],
            'statistics_path': 'runs/val/r10-yolo26-cpu/statistics.json' if Path('runs/val/r10-yolo26-cpu/statistics.json').is_file() else None,
            'not_run': [] if replay else ['F1/YOLO26 raw H600 CPU comparisons'],
            'reason': None if replay else 'Replay has not been run; no scores are inferred from aggregate reports.',
        },
        'matched_comparison_plan': plan,
        'missing_remote_evidence': missing,
        'pull_command': pull_command([p for p in REMOTE_EVIDENCE if not p.is_file()]),
        'evidence_sha256': {str(p): digest(p) for p in (R8_RESULT, R8_MARKER, R8_PROVENANCE, RAW_REPORT, R9B_RESULT)},
        'selection_bias': 'H600 was historically reused for model and fusion choices; this audit does not estimate unbiased generalization.',
    }
    atomic_write(output, (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode())
    output.with_suffix('.pull.zsh').write_text(result['pull_command'] + '\n')
    return result


def load_truth(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        data = json.load(f)
    truth = data['truth'] if 'truth' in data else data
    return {s: [Box(int(r[0]), tuple(map(float, r[1:5])), float(r[5])) for r in rows]
            for s, rows in truth.items()}


def replay(output, *, dataset=Path('.'), val_list=SPLIT_LIST, best_only=False, predictions_path=None):
    if not RAW.is_file():
        raise FileNotFoundError(f'Missing exact raw YOLO26 H600 cache: {RAW}\nRun: {pull_command([RAW, RAW_REPORT])}')
    for p in (RAW_REPORT, R9B_PRED, R9B_TRUTH, R9B_RESULT, val_list, RT_CACHE):
        if not p.is_file():
            raise FileNotFoundError(f'Missing required CPU replay input: {p}')
    report = json.loads(RAW_REPORT.read_text())
    r8 = json.loads(R8_RESULT.read_text())
    expected = r8['candidate_provenance']
    if (report.get('candidate_sha256') != expected['candidate_sha256']
            or digest(RAW) != expected['candidate_sha256']):
        raise ValueError('Raw YOLO26 cache digest differs from registered R8 report')
    stems = expected['image_stems']
    candidate = load_rows(RAW, stems)
    truth = load_truth(R9B_TRUTH)
    if set(truth) != set(stems) or len(stems) != 600:
        raise ValueError('YOLO26 and R9B cached truth IDs do not match the registered 600 image H600 set')
    from r7_11m_complement import f1_holdout
    from r9_heterogeneous import load_rows as load_rt_rows
    from r9_cpu.d2_rt_duplicates_lib import nms as class_aware_nms
    stems2, channels, weights, members = f1_holdout(dataset, val_list)
    if list(stems2) != list(stems):
        raise ValueError('Frozen F1 cache ID/order differs from R8 candidate report')
    with gzip.open(R9B_PRED, 'rt', encoding='utf-8') as f:
        r9b_cases = json.load(f)
    rt_raw = load_rt_rows(RT_CACHE, stems)
    rt = {s: class_aware_nms(rt_raw[s], .70) for s in stems}
    enhanced = {s: [Box(int(r[0]), tuple(map(float, r[1:5])), float(r[5])) for r in r9b_cases['flat-w4'][s]] for s in stems}
    if set(r9b_cases['F1']) != set(stems):
        raise ValueError('Cached R9B case IDs differ from H600')
    plan = comparison_plan(channels, weights)
    budget = plan['baseline_yolo_weight_budget']
    if best_only:
        case_names = ['F1', 'F1-delete-R1_TTA_subset', 'F1-replace-R1_TTA_subset-with-YOLO26']
        active_groups = ('R1_TTA_subset',)
    else:
        case_names = ['F1', 'R9B-enhanced-w4', 'YOLO26', 'F1+YOLO26-historical-w0.5',
                      'F1+YOLO26-historical-w1', 'F1+YOLO26-normalized-w1',
                      'R9B-enhanced-w4+YOLO26-normalized-w1']
        active_groups = tuple(GROUPS)
    for group in active_groups:
        case_names += [f'F1-delete-{group}', f'F1-replace-{group}-with-YOLO26']
        if not best_only:
            case_names += [f'R9B-delete-{group}', f'R9B-replace-{group}-with-YOLO26']
    cases = {name: (candidate if name == 'YOLO26' else {}) for name in case_names}
    slot = channels.index('r0_1024')
    if weights[slot] != 1:
        raise ValueError('Expected frozen R0 F1 member at weight 1 for controlled slot replacement')
    # Prove the research WBF matcher/score implementation reproduces both
    # frozen anchors before exposing any new comparison result.
    replay_f1, replay_enhanced = {}, {}
    for s in stems:
        base = [members[c][s] for c in channels]
        replay_f1[s] = submit_top100(trace_fuse(base, weights, .75))
        replay_enhanced[s] = submit_top100(trace_fuse([*base, rt[s]], [*weights, 4.], .75))
    parity = {
        'f1_mAP50-95': score_summary(truth, replay_f1)['mAP50-95'],
        'f1_expected': .4984485990872848,
        'enhanced_w4_mAP50-95': score_summary(truth, replay_enhanced)['mAP50-95'],
        'enhanced_w4_expected': json.loads(R9B_RESULT.read_text())['metrics']['flat-w4']['mAP50-95'],
        'tolerance': 1e-7,
    }
    parity['passed'] = (abs(parity['f1_mAP50-95'] - parity['f1_expected']) <= parity['tolerance']
                        and abs(parity['enhanced_w4_mAP50-95'] - parity['enhanced_w4_expected']) <= parity['tolerance'])
    if not parity['passed']:
        raise ValueError('Research WBF backend failed frozen F1 or R9B enhanced-w4 parity; no comparisons were emitted: ' + json.dumps(parity))

    # The single-slot replacement is retained as a direct slot control.
    if not best_only:
        cases['F1-replace-r0-slot-with-YOLO26'] = {}
    for s in stems:
        base = [members[c][s] for c in channels]
        rt_rows = rt[s]
        cases['F1'][s] = replay_f1[s]
        if not best_only:
            cases['R9B-enhanced-w4'][s] = replay_enhanced[s]
            replaced = list(base); replaced[slot] = candidate[s]
            cases['F1-replace-r0-slot-with-YOLO26'][s] = submit_top100(trace_fuse(replaced, weights, .75))
            cases['F1+YOLO26-historical-w0.5'][s] = submit_top100(trace_fuse(base + [candidate[s]], list(weights) + [.5], .75))
            cases['F1+YOLO26-historical-w1'][s] = submit_top100(trace_fuse(base + [candidate[s]], list(weights) + [1.], .75))
            cases['F1+YOLO26-normalized-w1'][s] = submit_top100(trace_fuse(base + [candidate[s]], normalized_weights(list(weights) + [1.], budget), .75))
            # Enhanced is rebuilt from member predictions; RT remains at weight 4.
            cases['R9B-enhanced-w4+YOLO26-normalized-w1'][s] = submit_top100(
                trace_fuse([*base, candidate[s], rt_rows], normalized_weights([*weights, 1.], budget) + [4.], .75))
        for group, group_info in plan['groups'].items():
            if group not in active_groups:
                continue
            removed = set(group_info['channels'])
            keep_indices = [i for i, c in enumerate(channels) if c not in removed]
            kept_rows = [base[i] for i in keep_indices]
            kept_weights = [weights[i] for i in keep_indices]
            delete_weights = normalized_weights(kept_weights, budget)
            cases[f'F1-delete-{group}'][s] = submit_top100(trace_fuse(kept_rows, delete_weights, .75))
            cases[f'F1-replace-{group}-with-YOLO26'][s] = submit_top100(
                trace_fuse([*kept_rows, candidate[s]], [*kept_weights, group_info['removed_weight']], .75))
            if not best_only:
                cases[f'R9B-delete-{group}'][s] = submit_top100(trace_fuse([*kept_rows, rt_rows], [*delete_weights, 4.], .75))
                cases[f'R9B-replace-{group}-with-YOLO26'][s] = submit_top100(
                    trace_fuse([*kept_rows, candidate[s], rt_rows],
                               [*kept_weights, group_info['removed_weight'], 4.], .75))
    scores = {n: score_summary(truth, rows) for n, rows in cases.items()}
    recorded_yolo = json.loads(R8_RESULT.read_text())['single_models']['YOLO26']['mAP50-95']
    raw_yolo_score = score_summary(truth, candidate)
    if abs(raw_yolo_score['mAP50-95'] - recorded_yolo) > 1e-7:
        raise ValueError('Raw YOLO26 score failed the original R8 evaluation identity')
    if not best_only:
        recall = {name: recall_by_image(truth, rows) for name, rows in
                  {'F1': cases['F1'], 'R9B-enhanced-w4': cases['R9B-enhanced-w4'], 'YOLO26': candidate}.items()}
        scale = {name: gt_scale_diagnostics(truth, rows) for name, rows in
                 {'F1': cases['F1'], 'R9B-enhanced-w4': cases['R9B-enhanced-w4'], 'YOLO26': candidate}.items()}
        common = sorted(set(recall['F1']) & set(recall['YOLO26']))
    else:
        recall, scale, common = {}, {}, []
    prediction_path = predictions_path or output.with_name('predictions-best.json.gz')
    prediction_wire = {name: {stem: [[b.category, *map(float, b.xywh), float(b.confidence)] for b in rows[stem]]
                               for stem in stems} for name, rows in cases.items()}
    atomic_write(prediction_path, gzip.compress(json.dumps(prediction_wire, separators=(',', ':'), allow_nan=False).encode(), mtime=0))
    result = {
        'protocol': 'r10-yolo26-cpu-fusion-v1', 'status': 'replayed',
        'scope': 'H600 historically selected exploratory holdout; no R1-full',
        'score_protocol': 'competition scorer, 12 classes, IoU thresholds .50:.05:.95, max 100 submitted boxes per image',
        'cases': scores,
        'raw_yolo26_single': raw_yolo_score,
        'baseline_parity': parity,
        'diagnostics': {
            'gt_scale_area_bands': scale,
            'per_image_recall_pearson': {
                'F1_vs_YOLO26': pearson([recall['F1'][s] for s in common], [recall['YOLO26'][s] for s in common]),
                'R9B_enhanced_w4_vs_YOLO26': pearson([recall['R9B-enhanced-w4'][s] for s in common], [recall['YOLO26'][s] for s in common]),
            },
            'recall_match_iou': 0.5,
            'scale_rule': 'normalized GT area: small <0.001, medium 0.001-0.01, large >=0.01; fixed diagnostic bins',
        },
        'delta_pp_vs_F1': {n: (v['mAP50-95'] - scores['F1']['mAP50-95']) * 100 for n, v in scores.items()},
        'fusion_protocol': {'backend': 'pinned upstream WBF with NumPy-only vector matcher; avg confidence, overflow off',
            'upstream_source_commit_blob': 'ZFTurbo/Weighted-Boxes-Fusion/ensemble_boxes/ensemble_boxes_wbf.py@fabf0cff04f97abc72e19be449bdaf0f29024889',
            'backend_sha256': digest(WBF_BACKEND), 'runner_sha256': digest(Path(__file__)), 'parity_tolerance': 1e-7,
            'F1': {'channels': channels, 'weights': weights, 'iou': .75},
            'YOLO26': report['prediction_options'], 'slot_replacement': 'r0_1024 weight-1 replaced by YOLO26 at same weight',
            'R9B_enhanced': 'Rebuilt from raw frozen F1 views plus class-aware RT-DETR NMS.70 at fixed RT weight 4; YOLO26 rows are ordered before RT rows to match their weights.'},
        'raw_candidate_sha256': digest(RAW), 'candidate_report_sha256': digest(RAW_REPORT),
        'saved_prediction_cache': str(prediction_path), 'saved_prediction_cache_sha256': digest(prediction_path),
        'truth_sha256': digest(R9B_TRUTH), 'selection_bias': 'H600 has historical selection and fusion-choice bias.',
    }
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(output, (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode())
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('audit', 'replay'))
    p.add_argument('--output', type=Path, default=Path('runs/val/r10-yolo26-cpu/audit.json'))
    p.add_argument('--dataset', type=Path, default=Path('.'))
    p.add_argument('--val-list', type=Path, default=SPLIT_LIST)
    p.add_argument('--best-only', action='store_true', help='Replay F1, R1 TTA delete-only, and matched YOLO26 replacement only')
    p.add_argument('--predictions-path', type=Path)
    a = p.parse_args()
    if a.mode == 'audit':
        result = audit(a.output)
        print(json.dumps({'status': result['status'], 'report': str(a.output), 'missing': result['missing_remote_evidence']}))
    else:
        result = replay(a.output, dataset=a.dataset, val_list=a.val_list,
                        best_only=a.best_only, predictions_path=a.predictions_path)
        print(json.dumps({'status': result['status'], 'report': str(a.output), 'cases': list(result['cases'])}))


if __name__ == '__main__':
    main()
