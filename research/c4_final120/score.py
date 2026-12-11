"""C4 Final120 unified H600 scoring and fixed P2/P13 replacement on TX CPU."""
import argparse
import concurrent.futures as cf
import multiprocessing as mp
import os
from pathlib import Path, PureWindowsPath
import sys
from time import monotonic

METRICS = ('mAP50-95', 'AP50', 'AP75', 'AP90', 'AP95')
CONTROLS = {'P2': 'V38-dual22-control', 'P13': 'V38-dual44-control'}
SCENE_SEED = 20261207
SCENE_DRAWS = 600


def slim(metrics):
    return {name: metrics[name] for name in METRICS}


def delta(new, old):
    return {name: 100 * (new[name] - old[name]) for name in METRICS}


def read_export(P, E, folder, stems, admission):
    report_path = folder / 'report.json'
    path = folder / 'candidates.json.gz'
    report = P.read(report_path)
    expected_epoch = 101 if admission else 120
    expected_weights = 'Admission101-EMA' if admission else 'Final120-EMA'
    selected = report['image_stems']
    selected_set, h600 = set(selected), set(stems)
    coverage_ok = len(selected) == len(selected_set) and (
        (len(selected) == 24 and selected_set <= h600) if admission else selected_set == h600)
    if (report['split'] != 'H600' or report['preview'] != admission or
            report['checkpoint_epoch'] != expected_epoch or report['images'] != len(selected) or
            report['candidate_contract']['weights'] != expected_weights or
            not coverage_ok):
        raise ValueError('Candidate export does not match the fixed H600 endpoint')
    if P.sha(path) != report['candidate_sha256']:
        raise ValueError('Candidate bytes differ from the export report')
    bank = E.unpack(P.read(path))
    if set(bank) != set(selected):
        raise ValueError('Export candidate coverage differs from its H600 report')
    return bank, {'checkpoint_epoch': expected_epoch, 'checkpoint_sha256': report['checkpoint_sha256'],
                  'candidate_sha256': report['candidate_sha256'], 'report_sha256': P.sha(report_path),
                  'inference_seconds': report['elapsed_seconds'], 'images': len(bank)}


def scene_slices(P, root, stems, scene_map, folds):
    h600_scene = {row['stem']: row['scene'] for fold in folds for row in fold}
    groups = P.read(scene_map)['scene_groups']
    train_list = root / '.e02-split/multimodal_train_70.txt'
    train = {PureWindowsPath(p.strip()).stem for p in train_list.read_text().splitlines() if p.strip()}
    if (len(train) != 1400 or train & set(stems) or set(h600_scene) != set(stems) or
            any(groups.get(s) != h600_scene[s] for s in stems)):
        raise ValueError('Reviewed scene IDs do not match the frozen H600 folds and train split')
    train_scenes = {groups[s] for s in train}
    slices = {'shared': [s for s in stems if h600_scene[s] in train_scenes],
              'unshared': [s for s in stems if h600_scene[s] not in train_scenes]}
    return h600_scene, slices


def score_pairs(E, stems, truth, scene, slices, pairs):
    import numpy as np
    from dfine_bootstrap import Prepared

    scenes = sorted(set(scene.values()))
    scene_id = {value: i for i, value in enumerate(scenes)}
    ids = np.array([scene_id[scene[s]] for s in stems])
    weights = np.random.default_rng(SCENE_SEED).multinomial(
        len(scenes), np.full(len(scenes), 1 / len(scenes)), size=SCENE_DRAWS)[:, ids]
    ones = np.ones(len(stems), dtype=np.int64)
    order = {'AP50': 0, 'AP75': 5, 'AP90': 8, 'AP95': 9}
    result = {}
    for name, (old, new, old_metrics, new_metrics) in pairs.items():
        prepared = [Prepared(bank, truth, stems) for bank in (old, new)]
        for scorer, m in zip(prepared, (old_metrics, new_metrics)):
            expected = np.array([m['by_iou'][f'{.50+.05*i:.2f}'] for i in range(10)])
            if not np.allclose(scorer.evaluate(ones), expected, rtol=0, atol=1e-9):
                raise ValueError(f'{name}: bootstrap AP point differs from unified AP')
        changes = 100 * np.array([prepared[1].evaluate(w) - prepared[0].evaluate(w) for w in weights])
        draws = {'mAP50-95': changes.mean(axis=1),
                 **{k: changes[:, index] for k, index in order.items()}}
        scene_result = {}
        for key, selected in slices.items():
            labels = {s: truth[s] for s in selected}
            m0, m1 = (slim(E.metrics(labels, {s: bank[s] for s in selected})) for bank in (old, new))
            scene_result[key] = {
                'images': len(selected), 'scenes': len({scene[s] for s in selected}),
                'gt': sum(map(len, labels.values())), 'Final100': m0, 'Final120': m1,
                'delta_pp': delta(m1, m0),
            }
        result[name] = {'Final100': slim(old_metrics), 'Final120': slim(new_metrics),
                        'delta_pp': delta(new_metrics, old_metrics), 'scene_slices': scene_result,
                        'paired_scene_ci95_pp': {k: np.percentile(v, [2.5, 97.5]).tolist() for k, v in draws.items()},
                        'positive_draw_fraction': {k: float((v > 0).mean()) for k, v in draws.items()}}
        print('paired', name, result[name]['delta_pp'], flush=True)
    return {'scene_count': len(scenes), 'draws': SCENE_DRAWS, 'seed': SCENE_SEED, 'pairs': result}


def pool_pairs(a, P, E, Ev, stems, truth, spec, final100, final120, folds, archived, old_manifest):
    import joblib
    from research import rpsb_final60_pool as C
    from r9_cpu.d2_rt_duplicates_lib import nms

    summary = P.read(archived / 'summary.json')
    recipe, _ = Ev.frozen_assets(a.root)
    context, method = C.CTX['V38']
    cfg = recipe['contexts'][context]
    records, _ = Ev.source_records(a.root, spec)
    base = [(r['name'], Ev.load_bank(a.root, r, stems), float(r['weight'])) for r in records]
    native = {'C4': final100, **{name: Ev.load_bank(a.root, old_manifest['inputs'][name], stems)
                              for name in ('C3', 'Best', 'Final')}}
    streams = list(base)
    for name, w in cfg['additions'].items():
        cutoff = cfg['c4_nms'] if name == 'C4' else .7
        streams.append((name, {s: nms(native[name][s], cutoff) for s in stems}, float(w)))
    names = [name for name, _, _ in streams]
    if names.count('C4') != 1:
        raise ValueError('Frozen V38 must have exactly one WBF C4 stream')
    c4_slot = names.index('C4')
    c4_weight = streams[c4_slot][2]
    prepared = a.root / 'runs/ops/r45-joint-production-20261207/attempt-02/results/prepared'
    r45 = {name: E.unpack(P.read(prepared / f'{name}-nms70.json.gz'))
           for name in ('R45Final', 'R45Best')}
    C.STATE.clear()
    C.STATE.update(streams=streams, candidates=r45, best_weight=cfg['best_weight'], method=method,
                   heads=[joblib.load(Ev.checked(a.root, r)) for r in spec['heads']],
                   fold={r['stem']: i for i, rows in enumerate(folds) for r in rows},
                   r6=names.index('R6'), r7=names.index('R7'),
                   c4={s: nms(final100[s], .9) for s in stems},
                   best={s: nms(native['Best'][s], .7) for s in stems})
    controls = {}
    for label, control in CONTROLS.items():
        rec = summary[control]
        job = rec['job']
        if (rec['exit_code'] != 0 or job['version'] != 'V38' or job['family'] or job['replace_c3']):
            raise ValueError(f'Unexpected frozen control {label}')
        bank = E.unpack(P.read(archived / control / 'predictions.json.gz'))
        if any(C.predict((s, job))[1] != bank[s] for s in stems[:8]):
            raise ValueError(f'{label} old-bank replay differs from its checked frozen control')
        controls[label] = bank, rec
    # The same new raw bank feeds both existing C4 positions. The original jobs
    # and stream weights remain in place.
    streams[c4_slot] = ('C4', {s: nms(final120[s], cfg['c4_nms']) for s in stems}, c4_weight)
    C.STATE['c4'] = {s: nms(final120[s], .9) for s in stems}
    pairs, details = {}, {}
    with cf.ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context('fork')) as workers:
        for label, (old, rec) in controls.items():
            job = rec['job']
            new = dict(workers.map(C.predict, ((s, job) for s in stems), chunksize=10))
            metrics = E.metrics(truth, new)
            path = a.out / f'{label}-Final120.json.gz'
            E.save_bank(path, new)
            pairs[label] = old, new, rec['metrics'], metrics
            details[label] = {'frozen_job': job, 'C4_WBF_weight': c4_weight,
                              'C4_WBF_nms': cfg['c4_nms'], 'C4_native_nms': .9,
                              'wbf_total_weight': rec['wbf_total_weight'], 'control_replay_images': 8,
                              'control_sha256': rec['prediction_sha256'], 'new_sha256': P.sha(path),
                              'new_predictions': str(path)}
            print('pool', label, delta(metrics, rec['metrics']), flush=True)
    return pairs, details


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--export', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--admission', action='store_true')
    a = p.parse_args()
    a.root, a.export, a.out = a.root.resolve(), a.export.resolve(), a.out.resolve()
    os.chdir(a.root)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[key] = '1'
    sys.path[:0] = [str(a.root), str(a.root / 'runs/ops/spatial-edge-20261207/inputs/source')]
    import r15_score as P
    import r38_r39_evaluate as E
    from research.r45 import evaluate as Ev
    from postproc_eval import submit

    t0 = monotonic()
    spec = P.read(a.root / 'mmd_r38_r39_v16.json')
    stems = [p.stem for p in Ev.validation_images(Ev.checked(a.root, spec['manifest']), a.root)]
    if len(stems) != 600 or len(set(stems)) != 600:
        raise ValueError('Expected the frozen 600 H600 images')
    truth, _ = E.truth_inputs(a.root, spec, stems)
    raw_new, ident = read_export(P, E, a.export, stems, a.admission)
    single_new = {s: submit(raw_new[s], 0) for s in stems if s in raw_new}
    if a.admission:
        m = E.metrics({s: truth[s] for s in single_new}, single_new)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        P.write(a.out, {'exit_code': 0, 'scope': 'H600 admission sample', 'export': ident,
                        'metrics': slim(m), 'seconds': monotonic() - t0})
        return
    a.out.mkdir(parents=True, exist_ok=True)
    archived = a.root / 'runs/ops/rpsb-final60-pool-20261208/attempt-06/results'
    old_manifest = P.read(archived / 'manifest.json')
    old_ref = old_manifest['inputs']['C4']
    raw_old = Ev.load_bank(a.root, old_ref, stems)
    single_old = {s: submit(raw_old[s], 0) for s in stems}
    old_metrics, new_metrics = E.metrics(truth, single_old), E.metrics(truth, single_new)
    print('single', delta(new_metrics, old_metrics), flush=True)
    P.write(a.out / 'single-model.json', {'Final100': slim(old_metrics), 'Final120': slim(new_metrics),
                                        'delta_pp': delta(new_metrics, old_metrics)})
    scene_map = a.root / 'runs/val/mmd-r4a-scene-reviewed.json'
    folds = P.read(Ev.checked(a.root, spec['folds']))['folds']
    scene, slices = scene_slices(P, a.root, stems, scene_map, folds)
    pairs, details = pool_pairs(a, P, E, Ev, stems, truth, spec, raw_old, raw_new, folds, archived, old_manifest)
    pairs = {'single': (single_old, single_new, old_metrics, new_metrics), **pairs}
    comparison = score_pairs(E, stems, truth, scene, slices, pairs)
    P.write(a.out / 'results.json', {'exit_code': 0, 'export': ident,
        'baseline_c4_sha256': old_ref['sha256'], 'scene_map_sha256': P.sha(scene_map),
        'scope': 'H600 image holdout; shared scenes and historical selection; scene intervals descriptive',
        'pool_replacements': details, 'gt': sum(map(len, truth.values())),
        'seconds': monotonic() - t0, **comparison})


if __name__ == '__main__':
    main()