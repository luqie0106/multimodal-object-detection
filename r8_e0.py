"""CPU-only E0 v2, reusing the frozen F1 caches, WBF and official scorer."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path, PureWindowsPath
from random import Random
from statistics import mean

import numpy as np
from e05_competition_eval import CLASSES, iou, read_labels, score_competition, top_predictions, valid_box
from postproc_eval import fuse, submit
from r4b_collect_candidates import HOLDOUT_HASH, digest
from r7_11m_complement import f1_holdout, load_rows
from train_bt import atomic_write

VARIANTS = ('replace-r0-w1', 'add-w1', 'add-w0.5')
POOL = ('r0_1024', 'r1_1280', 'b2long_1024')
REFERENCES = ('a1024', 'b1024')  # Never a member of POOL.
NINE = tuple(c for c in CLASSES if c not in ('boat', 'ball', 'tricycle'))


def metrics(truth, rows):
    # Auxiliary soft recall must use the same top100 as the official score,
    # including for raw RT300 / YOLO1000 single-model caches.
    rows = {s: top_predictions(bs) for s, bs in rows.items()}
    result = score_competition(truth, rows)
    result['AP90'] = result['by_iou']['0.90']
    result['macro9'] = mean(result['per_class'][c]['AP50-95'] for c in NINE)
    result['soft_recall'] = mean([max((iou(g.xyxy, b.xyxy) for b in rows[s] if b.category == g.category), default=0.)
                                 for s, gs in truth.items() for g in gs]) if any(truth.values()) else 0.
    return result


def delta(left, right):
    return {k: (right[k] - left[k]) * 100 for k in ('mAP50-95', 'mAP50', 'AP75', 'AP90', 'macro9', 'soft_recall')}


def fusion_cases(stems, channels, weights, members, candidate):
    cases = {name: {} for name in ('F1', *VARIANTS)}
    slot = list(channels).index('r0_1024')
    if weights[slot] != 1:
        raise ValueError('Frozen r0 slot must have weight 1')
    for s in stems:
        base = [members[c][s] for c in channels]
        cases['F1'][s] = submit(fuse(base, .75, weights), 0)
        replaced = list(base)
        replaced[slot] = candidate[s]
        cases[VARIANTS[0]][s] = submit(fuse(replaced, .75, weights), 0)
        for name, w in zip(VARIANTS[1:], (1, .5)):
            cases[name][s] = submit(fuse(base + [candidate[s]], .75, list(weights) + [w]), 0)
    return cases


def hits(gt, rows, threshold, *, unique):
    """Score-order same-class matching; geometry-only coverage is separately labelled."""
    found = set()
    for b in sorted(rows, key=lambda b: -b.confidence):
        options = [(iou(g.xyxy, b.xyxy), j) for j, g in enumerate(gt)
                   if g.category == b.category and (not unique or j not in found)]
        if unique:
            overlap, j = max(options, default=(0., -1))
            if overlap >= threshold:
                found.add(j)
        else:
            found.update(j for overlap, j in options if overlap >= threshold)
    return found


def complement(truth, anchor, candidate):
    output = {}
    for unique in (True, False):
        row = {}
        for threshold in (.5, .75, .9):
            total = missed = new = lost = own = 0
            for s, gt in truth.items():
                a, b = (hits(gt, rows[s], threshold, unique=unique) for rows in (anchor, candidate))
                total += len(gt); missed += len(gt) - len(a)
                new += len(b - a); lost += len(a - b); own += len(b)
            row[f'{threshold:.2f}'] = {'gt_count': total, 'pool_missed': missed, 'new_gt': new,
                                      'lost_gt': lost, 'candidate_hits': own,
                                      'recovery_fraction': new / missed if missed else None,
                                      'new_coverage_fraction': new / total if total else None}
        output['greedy_one_to_one' if unique else 'geometric_gt_coverage'] = row
    return output


def candidate_protocol(truth, members, candidate):
    result = {}
    for cutoff in (.001, .25):
        bounded = {n: {s: top_predictions([b for b in bs if b.confidence >= cutoff]) for s, bs in rows.items()}
                   for n, rows in {**members, 'RT': candidate}.items()}
        anchor = {s: [b for n in POOL for b in bounded[n][s]] for s in truth}
        # Each pool member has its own top100; union is deliberately not recapped.
        result[str(cutoff)] = {n: complement(truth, anchor, bounded[n]) for n in ('RT', *REFERENCES)}
    return {'pool': list(POOL), 'references': list(REFERENCES), 'top_k_per_member': 100,
            'union_top_k': None, 'cutoff_inclusive': True, 'results': result}


def bootstrap(truth, cases, scenes, repeats, seed=8):
    blocks = defaultdict(list)
    for s in truth:
        blocks[scenes[s]].append(s)
    blocks = [blocks[k] for k in sorted(blocks)]
    if len(blocks) < 2 or repeats < 2:
        raise ValueError('At least two scene blocks and bootstrap draws required')
    rng = Random(seed); draws = {n: [] for n in VARIANTS}; absent = Counter()
    for it in range(repeats):
        # Distinct synthetic IDs preserve repeated blocks instead of collapsing duplicates.
        sampled = sorted(s for block in rng.choices(blocks, k=len(blocks)) for s in block)
        gt = {i: truth[s] for i, s in enumerate(sampled)}
        present = {g.category for gs in gt.values() for g in gs}
        absent.update(CLASSES[c] for c in range(12) if c not in present)
        scores = {n: metrics(gt, {i: rows[s] for i, s in enumerate(sampled)}) for n, rows in cases.items()}
        for n in draws:
            draws[n].append(delta(scores['F1'], scores[n]))
        if (it + 1) % 20 == 0:
            print(f'E0 scene bootstrap {it + 1}/{repeats}', flush=True)
    return {'seed': seed, 'repeats': repeats, 'scene_blocks': len(blocks), 'max_block_images': max(map(len, blocks)),
            'absent_class_draws': dict(absent), 'interpretation': 'Conditional scene-sampling uncertainty; not training seed variance; no multiplicity correction.',
            'variants': {n: {k: {'ci95_pp': np.percentile([r[k] for r in values], [2.5, 97.5]).tolist(),
                                 'positive_fraction': sum(bool(r[k] > 0) for r in values) / len(values)} for k in values[0]}
                         for n, values in draws.items()}}


def subset_comparison(truth, cases, novel):
    subsets = {'novel': [s for s in truth if s in novel], 'seen': [s for s in truth if s not in novel]}
    counts = {n: Counter(g.category for s in ss for g in truth[s]) for n, ss in subsets.items()}
    common = [c for c in range(12) if all(counts[n][c] > 0 for n in subsets)]
    out = {'common_classes': [CLASSES[c] for c in common], 'class_rule': 'GT present in BOTH subsets, fixed across variants', 'subsets': {}}
    for n, ss in subsets.items():
        scores = {name: metrics({s: truth[s] for s in ss}, {s: rows[s] for s in ss}) for name, rows in cases.items()}
        out['subsets'][n] = {'images': len(ss), 'gt_counts': {CLASSES[c]: counts[n][c] for c in range(12)},
            'scores': {name: {'official12': score, 'same_class_macro': mean(score['per_class'][CLASSES[c]]['AP50-95'] for c in common) if common else None}
                       for name, score in scores.items()}}
    return out


def validate_rt(cache, report, run, exit_file, stems):
    identity = json.loads(report.read_bytes())
    done = json.loads((run / 'r7_rtdetr_complete.json').read_bytes())
    provenance = json.loads((run / 'r7_rtdetr_provenance.json').read_bytes())
    train = [PureWindowsPath(s).stem.casefold() for s in (run / 'data/train.txt').read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    val = [PureWindowsPath(s).stem.casefold() for s in (run / 'data/val.txt').read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    if (exit_file.read_text(encoding='utf-8-sig').strip() != '0' or len(train) != 1400 or len(set(train)) != 1400
            or len(val) != 600 or set(val) != {s.casefold() for s in stems} or set(train) & set(val)):
        raise ValueError('RT successful training exit and disjoint frozen 1400/600 are required')
    for record in (done, provenance):
        if record['run'] != run.name or record['planned_epochs'] != 100 or record['train_images'] != 1400 or record['validation_images'] != 600:
            raise ValueError('RT training provenance differs')
        if any(record['split_sha256'][n] != digest(run / 'data' / n) for n in ('data.yaml', 'train.txt', 'val.txt')):
            raise ValueError('RT split bytes changed')
    if done['completed_epochs'] != 100 or done['checkpoint_sha256'] != digest(run / 'weights/last.pt'):
        raise ValueError('Require completed epoch100 rolling last.pt')
    if (identity.get('protocol') != 'r7-rtdetr-candidates-v1' or identity.get('scope') != 'holdout'
            or identity.get('preview') is not False or identity.get('images') != 600 or identity.get('image_stems') != list(stems)
            or identity.get('classes') != list(CLASSES) or identity.get('checkpoint_sha256') != done['checkpoint_sha256']
            or identity.get('candidate_sha256') != digest(cache) or identity.get('nms') is not False
            or identity.get('prediction_options') != {'imgsz': 1024, 'conf': .001, 'max_det': 300, 'batch': 1, 'half': False, 'rect': False}):
        raise ValueError('RT candidate scope/checkpoint/options/digest differ')
    fit = provenance['fit']
    if any(fit.get(k) != v for k, v in {'epochs':100, 'imgsz':1024, 'batch':2, 'amp':True, 'val':False, 'save':True, 'patience':0}.items()):
        raise ValueError('RT training recipe differs')
    return {'candidate': identity, 'complete': done, 'training': provenance, 'training_exit_file': str(exit_file),
            'hashes': {str(p): digest(p) for p in (cache, report, exit_file, run / 'r7_rtdetr_complete.json', run / 'r7_rtdetr_provenance.json')}}


def run(args):
    if args.repeats < 200:
        raise ValueError('Formal E0 requires at least 200 paired scene draws')
    if args.output.exists():
        raise FileExistsError(args.output)
    stems, channels, weights, members = f1_holdout(args.dataset, args.val_list)
    # Historical F1 dropped the original b1024 view; recover this pool-external
    # reference from the exact BT cache whose digest f1_holdout just verified.
    from bt1ab_candidate_eval import decode_members, load_cache
    from r3_evaluate import CACHE
    members.update(decode_members(load_cache(CACHE, HOLDOUT_HASH, set(stems)), ('b1024',)))
    identity = validate_rt(args.candidate_cache, args.candidate_report, args.run, args.training_exit, stems)
    candidate = load_rows(args.candidate_cache, stems)
    if any(not valid_box(b) for rows in candidate.values() for b in rows):
        raise ValueError('Invalid RT candidate box')
    truth = {s: read_labels(args.dataset / 'labels' / f'{s}.txt')[0] for s in stems}
    scenes = json.loads(args.scenes.read_bytes())['scene_groups']
    if not set(stems) <= scenes.keys():
        raise ValueError('Scene evidence missing H600 IDs')
    novel = set(json.loads(args.scene_lists.read_bytes())['novel'])
    if not novel <= set(stems) or not novel or novel == set(stems):
        raise ValueError('Novel/seen definitions must partition H600')
    cases = fusion_cases(stems, channels, weights, members, candidate)
    scores = {n: metrics(truth, rows) for n, rows in cases.items()}
    if abs(scores['F1']['mAP50-95'] - .498448599) > 1e-7:
        raise ValueError('Frozen F1 score failed reproduction')
    singles = {n: metrics(truth, rows) for n, rows in {'RT': candidate, **{n: members[n] for n in POOL}}.items()}
    grouped = defaultdict(list)
    for s in stems:
        grouped[scenes[s]].append(s)
    per_scene = {}
    for g, ss in sorted(grouped.items()):
        local = {n: metrics({s: truth[s] for s in ss}, {s: rows[s] for s in ss}) for n, rows in cases.items()}
        per_scene[g] = {'images': len(ss), 'gt_counts': dict(Counter(CLASSES[b.category] for s in ss for b in truth[s])),
                        'delta_pp': {n: delta(local['F1'], local[n]) for n in VARIANTS},
                        'coverage': {n: complement({s: truth[s] for s in ss}, {s: cases['F1'][s] for s in ss}, {s: cases[n][s] for s in ss}) for n in VARIANTS}}
    result = {'protocol': 'mmd-r8-e0-v2', 'scope': 'H600 historically selected exploratory holdout, no R1-full',
              'f1_channels': list(channels), 'f1_weights': weights, 'scores': scores, 'single_models': singles,
              'delta_pp': {n: delta(scores['F1'], scores[n]) for n in VARIANTS},
              'per_class_delta_pp': {n: {c: (scores[n]['per_class'][c]['AP50-95'] - scores['F1']['per_class'][c]['AP50-95']) * 100 for c in CLASSES} for n in VARIANTS},
              'per_scene': per_scene, 'complement': candidate_protocol(truth, members, candidate),
              'post_fusion_coverage': {n: complement(truth, cases['F1'], cases[n]) for n in VARIANTS},
              'top100_retention': {n: {'input_boxes': sum(map(len, rows.values())), 'retained_top100': sum(len(top_predictions(bs)) for bs in rows.values())} for n, rows in {'RT': candidate}.items()},
              'same_class_scene_comparison': subset_comparison(truth, cases, novel),
              'single_model_same_class_scenes': subset_comparison(truth, {'RT': candidate, **{n: members[n] for n in POOL}}, novel),
              'bootstrap': bootstrap(truth, cases, scenes, args.repeats), 'provenance': identity,
              'evidence_hashes': {str(p): digest(p) for p in (args.scenes, args.scene_lists, args.val_list, CACHE, Path('mmd_r4b_frozen.json'))}}
    result['decision'] = decide(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(args.output, (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode())


def decide(result):
    """Resource gates use all three variants; never a verdict on a detector family."""
    comp = result['complement']['results']['0.001']
    recovery = comp['RT']['greedy_one_to_one']['0.75']['recovery_fraction']
    refs = [comp[n]['greedy_one_to_one']['0.75']['recovery_fraction'] for n in REFERENCES]
    excess = recovery is not None and all(v is not None for v in refs) and recovery > max(refs) + .05
    decisions = {}
    for n in VARIANTS:
        d = result['delta_pp'][n]
        ci = result['bootstrap']['variants'][n]['mAP50-95']['ci95_pp']
        novel = result['same_class_scene_comparison']['subsets']['novel']['scores']
        new_scene_positive = (novel[n]['same_class_macro'] is not None and novel[n]['same_class_macro'] > novel['F1']['same_class_macro'])
        auxiliary = d['macro9'] > 0 or d['soft_recall'] > 0
        if d['mAP50-95'] >= .8 and ci[0] > 0 and d['macro9'] > 0 and d['soft_recall'] > 0 and max(d['AP75'], d['AP90']) > 0:
            decisions[n] = 'strong_signal_pending_class_scene_review'
        elif d['mAP50-95'] >= .5 and auxiliary and (excess or new_scene_positive):
            decisions[n] = 'continue_exploration'
        else:
            decisions[n] = 'undetermined'
    all_small = max(result['delta_pp'][n]['mAP50-95'] for n in VARIANTS) <= .1
    within = recovery is not None and all(v is not None for v in refs) and min(refs) <= recovery <= max(refs)
    return {'variants': decisions, 'stop_current_recipe': bool(all_small and within),
            'interpretation': 'Provisional scheduling gates; manually inspect class/scene catastrophes and selection bias. No automatic GPU action or submission; RT-L recipe only, not DETR family.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidate-cache', type=Path, required=True)
    p.add_argument('--candidate-report', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--training-exit', type=Path, required=True)
    p.add_argument('--dataset', type=Path, default=Path('datasets/Train2000'))
    p.add_argument('--val-list', type=Path, default=Path('.e02-split/multimodal_val_30.txt'))
    p.add_argument('--scenes', type=Path, default=Path('runs/val/mmd-r4a-scene-reviewed.json'))
    p.add_argument('--scene-lists', type=Path, default=Path('runs/val/mmd-r4-claude-diagnostics/scene_lists.json'))
    p.add_argument('--repeats', type=int, default=200)
    p.add_argument('--output', type=Path, required=True)
    run(p.parse_args())


if __name__ == '__main__':
    main()
