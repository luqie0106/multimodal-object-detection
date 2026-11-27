"""Describe the three R9-C boundary points without rescoring historical weights."""
import argparse
from collections import Counter
import json
from pathlib import Path

from e05_competition_eval import CLASSES, score_competition, top_predictions
from r4b_evaluate import rank_diagnostics
from r8_e0 import hits
from r9_cpu.d2_rt_duplicates_lib import nms
from r9_validate_cpu import rows_file
from r9c_weight_boundary import WEIGHTS, macro9
import r9_heterogeneous as r9


def analyze(a):
    if a.output.exists():
        raise FileExistsError(a.output)
    data = r9.read(a.source / 'comparison.json')
    if r9.digest(a.source / 'predictions.json.gz') != data['prediction_sha256']:
        raise ValueError('R9-C predictions changed')
    cases = rows_file(a.source / 'predictions.json.gz')
    truth = rows_file(a.source / 'truth.json.gz')['truth']
    dims = r9.read(a.source / 'dimensions.json')
    old = r9.read(Path('runs/val/mmd-r9b/stability-v1.json'))
    folds = old['fold_by_stem']
    names = [f'flat-w{w}' for w in WEIGHTS]
    result = {'protocol': 'r9c-boundary-diagnostics-v1', 'fold_rule': 'Same five scene-balanced folds as R9-B; no parameter fitting',
              'by_name': {}, 'folds': [], 'bootstrap': {'status': 'not_run_no_candidate_passed_fixed_deployment_value_screen',
                  'selected': data['selected_for_bootstrap'], 'policy': data['selection_policy']}}
    for name in names:
        _, _, sizes = rank_diagnostics(truth, cases[name], dims)
        result['by_name'][name] = {'size_diagnostic_AP': sizes,
           'per_class_delta_vs_w4_pp': {c: (data['scores'][name]['per_class'][c]['AP50-95'] - data['scores']['flat-w4']['per_class'][c]['AP50-95']) * 100 for c in CLASSES}}
    for fold in range(5):
        stems = [s for s in truth if folds[s] == fold]
        rows = {'fold': fold, 'images': len(stems), 'metrics': {'flat-w4': old['folds'][fold]['metrics']['flat-w4']}}
        rows['metrics'].update({n: r9.metrics(score_competition({s: truth[s] for s in stems}, {s: cases[n][s] for s in stems})) for n in names})
        result['folds'].append(rows)
    novel = set(r9.read(Path('runs/val/mmd-r4-claude-diagnostics/scene_lists.json'))['novel'])
    common = set.intersection(*[{b.category for s in truth if (s in novel) == flag for b in truth[s]} for flag in (True, False)])
    result['novel_seen'] = {}
    for key, flag in [('novel', True), ('seen', False)]:
        stems = [s for s in truth if (s in novel) == flag]
        scores = {n: score_competition({s: truth[s] for s in stems}, {s: cases[n][s] for s in stems}) for n in names}
        result['novel_seen'][key] = {'images': len(stems), 'common_classes': [CLASSES[c] for c in sorted(common)],
            'metrics': {n: r9.metrics(v) for n, v in scores.items()},
            'common_class_macro': {n: sum(v['per_class'][CLASSES[c]]['AP50-95'] for c in common) / len(common) for n, v in scores.items()}}
    # Source-exclusive GT retention is diagnostic only; never a deployment input.
    rt = r9.load_rows(r9.RT_CACHE, list(truth))
    bounded = {s: top_predictions(nms(rows, .7)) for s, rows in rt.items()}
    retention = {}
    for threshold in (.5, .75, .9, .95):
        counts = Counter()
        for s, gt in truth.items():
            y = hits(gt, cases['F1'][s], threshold, unique=True)
            r = hits(gt, bounded[s], threshold, unique=True)
            exclusive = y - r
            counts['F1_only_vs_RT_top100_gt'] += len(exclusive)
            for n in ['flat-w4', *names]:
                counts[n] += len(exclusive & hits(gt, cases[n][s], threshold, unique=True))
        retention[f'{threshold:.2f}'] = dict(counts)
    result['source_exclusive_retention'] = {'rule': 'Score-order one-to-one GT IDs: F1 final100 hit, RT NMS.7 final100 not hit. Not F1 raw-pool exclusivity or causal model attribution.', 'counts': retention}
    # Preserve missing historical fields as null rather than invent/recompute them.
    prior5 = r9.read(Path('docs/evidence/r9_claude/d5_weight_unique.json'))
    prior8 = r9.read(Path('docs/evidence/r9_claude/d8_weight_folds.json'))
    history = []
    f1 = data['metrics']['F1']
    for w in (.5, 1, 1.5, 2, 3, 4, 6, 8, 11):
        if w in (4, 6, 8, 11):
            m = data['metrics'][f'flat-w{w}']
        elif w == 3:
            m = {'mAP50-95': f1['mAP50-95'] + prior8['3']['full_mAP_pp'] / 100,
                 'AP90': f1['AP90'] + prior8['3']['AP90_pp'] / 100,
                 'AP50': None, 'AP75': None, 'AP95': None}
        else:
            label = f'add-w{w:g}'
            row = prior5[label]
            m = {'mAP50-95': row['mAP50-95'], 'AP50': row['mAP50'], 'AP75': row['AP75'], 'AP90': row['AP90'], 'AP95': None}
            if w == 1:
                m['AP95'] = r9.read(Path('runs/val/mmd-r9b/joint-v1/comparison.json'))['metrics']['flat-w1']['AP95']
        history.append({'weight': w, **m, 'delta_vs_f1_pp': (m['mAP50-95'] - f1['mAP50-95']) * 100,
                        'delta_vs_w4_pp': (m['mAP50-95'] - data['metrics']['flat-w4']['mAP50-95']) * 100,
                        'new_in_r9c': w in WEIGHTS})
    result['sensitivity'] = history
    result['historical_missing_fields'] = 'null means not archived; historical reliable scores not recomputed'
    result['source_prediction_sha256'] = data['prediction_sha256']
    r9.save(a.output, result)
    # Scientific/static plot, local installed Matplotlib only.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for ax, key, label in [(axes[0], 'mAP50-95', 'mAP50-95 (%)'), (axes[1], 'AP90', 'AP90 (%)')]:
        ax.plot([v['weight'] for v in history], [v[key] * 100 for v in history], '-o', color='#2563eb', lw=1.6)
        ax.axvline(4, color='#64748b', ls='--', lw=1, label='Frozen R9-B w=4')
        ax.scatter([v['weight'] for v in history if v['new_in_r9c']], [v[key] * 100 for v in history if v['new_in_r9c']], color='#ea580c', zorder=3, label='New R9-C points')
        ax.set_ylabel(label); ax.grid(alpha=.25)
    axes[0].legend(loc='best', fontsize=8)
    axes[0].set_title('H600 exploratory RT weight boundary; no Test1000 selection')
    axes[1].set_xlabel('RT weight (YOLO weight sum = 11)')
    axes[1].set_xticks([.5, 1, 2, 3, 4, 6, 8, 11])
    fig.tight_layout()
    fig.savefig(a.output.with_suffix('.png'), dpi=180)
    fig.savefig(a.output.with_suffix('.svg'))
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    analyze(p.parse_args())
