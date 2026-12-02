"""Score one overlapping R34 H600 export in the original Windows fusion environment.

This is an in-training diagnostic: H600 participated in Train2000. It reuses
the frozen V16 slot and already-fitted R31 OOF heads without fitting or
resampling any heads, and makes no independent-generalization claim.

python r34_evaluate.py --candidates PATH --output NEW_DIR
PATH is an R34 export directory or its candidates.json.gz; NEW_DIR must not exist.
"""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import os
from pathlib import Path
import sys
import time


R31 = Path('runs/research/mmd-r31-astra')
X01 = Path('runs/research/mmd-r32-astra/study/x-01')
R28 = Path('runs/ops/r28-jobs/mmd-r28-x-1024-cpu3/managed')
VERSIONS = {'numpy': '1.26.4', 'scikit-learn': '1.7.2', 'joblib': '1.6.0', 'ensemble-boxes': '1.0.11'}

# R34's frozen V16 slot. Keep these equal to r34_x_full.SLOT and the pinned
# R32 recipe; the R34 training identity carries this record into its export.
SLOT = {
    'base': 'V16/cross-x-realcredit',
    'recipe_sha256': '8406bcf24903a06ab8557a1841667c06ab30592bbf03d37e767cd0532f836408',
    'replace_only': 'last XFinal proposal stream (19th)',
    'weight': 4,
    'input': 'R34 final100 ema.module; FP32 RGB1024, native top300, class NMS .70 once',
    'keep': 'first 18 streams in order, WBF .75 avg, R6/R7 witnesses, original RealCredit head/cutoff/cap',
}


def candidate_dir(path):
    if path.is_dir():
        return path
    if path.name == 'candidates.json.gz' and path.is_file():
        return path.parent
    raise ValueError('--candidates must be an export directory or its candidates.json.gz')


def delta(keys, new, old):
    return {key: 100 * (new[key] - old[key]) for key in keys}


def verify_export(M, folder, manifest):
    """Verify R34's overlapping export without applying R15's disjointness gate."""
    import r33_score as S
    P = M.P
    report_path = folder / 'report.json'
    candidate_path = folder / 'candidates.json.gz'
    report = P.read(report_path)
    checkpoint_path = Path(report['checkpoint_path'])
    complete_path = checkpoint_path.parent / 'complete.json'
    complete = P.read(complete_path)
    identity = report['identity']

    if not (report.get('protocol') == 'mmd-r34-candidates-v1'
            and report.get('split') == 'H600'
            and report.get('training_images') == 2000
            and report.get('h600_training_overlap') is True
            and report.get('checkpoint_epoch') == 100
            and identity.get('protocol') == 'mmd-r34-x-full-v1'
            and identity.get('recipe', {}).get('training_images') == 2000
            and identity.get('recipe', {}).get('selection') == 'final100 EMA only'
            and identity.get('recipe', {}).get('slot') == SLOT
            and report.get('slot') == SLOT):
        raise ValueError('Export is not the frozen overlapping R34 H600 Final100 endpoint')
    if (report.get('candidate_family') != 'deim' or report.get('images') != len(manifest)
            or report.get('image_stems') != manifest):
        raise ValueError('R34 export family or image order differs from the pinned H600 manifest')
    if not checkpoint_path.is_file() or checkpoint_path.name != 'final100-ema.pth':
        raise ValueError('R34 checkpoint path is missing or is not the Final100 EMA endpoint')

    checkpoint_sha = P.sha(checkpoint_path)
    candidate_sha = P.sha(candidate_path)
    if (report.get('candidate_sha256') != candidate_sha
            or report.get('checkpoint_sha256') != checkpoint_sha
            or complete.get('ema_sha256') != checkpoint_sha
            or report.get('complete_sha256') != P.sha(complete_path)
            or complete.get('selected') != checkpoint_path.name
            or complete.get('epochs') != 100
            or complete.get('boundaries') != 12500
            or complete.get('slot') != SLOT
            or complete.get('identity') != identity):
        raise ValueError('R34 export, checkpoint, and complete.json identities differ')

    # The checkpoint identity was assembled from this trainer and pinned R32
    # recipe. Detect a changed local trainer/recipe before trusting that record.
    if (identity.get('sources', {}).get('r34_x_full.py') != P.sha('r34_x_full.py')
            or P.sha('r32_cross_recipe.json') != SLOT['recipe_sha256']):
        raise ValueError('R34 trainer source or frozen V16 slot recipe differs')

    bank = P.read_candidate_rows(candidate_path, manifest)
    return report, bank, {
        'report_sha256': P.sha(report_path),
        'candidate_sha256': candidate_sha,
        'checkpoint_sha256': checkpoint_sha,
        'complete_sha256': P.sha(complete_path),
        'identity': identity,
    }


def score(M, folder, out):
    import r33_score as S
    R, P = M.R, M.P
    pins = {}

    def check(path, digest):
        pins[str(path)] = M.require_hash(path, digest)

    for path, expected in S.PINS.items():
        check(path, expected)
    for key, path in [('code', 'r31_astra.py'), ('config', 'r31_astra_config.json'),
                      *((name, R31 / 'evidence' / f'{name}.json') for name in ('split', 'build', 'paired'))]:
        check(path, M.CFG['r31_' + key])
    check(R.INDEX, R.read(R31 / 'evidence/build.json')['index_sha256'])

    _, manifest = P.manifest_context()
    report, bank, endpoint = verify_export(M, folder, manifest)
    d, stems, gt, names, weights, local = M.base()
    if stems != manifest:
        raise ValueError('R14 H600 order differs from the pinned manifest')
    fold_id, _groups = M.folds(d)
    heads = S.load_heads(M, check)
    witnesses, witness_records = M.witness_inputs(stems)
    v16, v16_record = S.load_reference(M, check, 'V16', stems)
    final_x = P.read_candidate_rows(R28 / 'final/candidates.json.gz', stems)

    fused, raw, nms70 = {}, {}, {}
    members = names + ['FullLocal-A', 'R6', 'R7', 'X']
    weights = weights + [.5, .5, 4]
    if len(weights) != len(members) or len(weights) != 19 or sum(weights) != 20.5:
        raise ValueError('Frozen V16 source order or weights differ')
    for i, stem in enumerate(stems):
        if i % 50 == 0:
            M.H.safe_memory()
        cross = M.base_per(d, stem, names, local) + [R.nms(rows[stem], .7) for rows in witnesses]
        x_nms = R.nms(bank[stem], .7)
        # Verify the unchanged first 18 streams, weights, and original OOF head
        # exactly reproduce V16 before accepting the replacement X stream.
        if S.x_slot(M, cross, weights, R.nms(final_x[stem], .7), heads[fold_id[i]]) != v16[stem]:
            raise ValueError('V16 held-out prediction replay differs: ' + stem)
        raw[stem] = M.submit(bank[stem], 0)
        nms70[stem] = M.submit(x_nms, 0)
        fused[stem] = S.x_slot(M, cross, weights, x_nms, heads[fold_id[i]])

    del d['banks'], witnesses, heads, bank, final_x, local
    if 'torch' in sys.modules:
        raise RuntimeError('Fusion diagnostic unexpectedly imported torch')

    results = {}
    for name, rows in [('single_raw', raw), ('single_nms70', nms70), ('R34', fused)]:
        path = out / (name + '.json.gz')
        R.cache(path, rows)
        results[name] = {
            'metrics': P.score_metrics(R, gt, rows),
            'prediction_path': str(path),
            'prediction_sha256': P.sha(path),
            'rows': sum(map(len, rows.values())),
        }
    del raw, nms70

    v16_metrics = v16_record['metrics']
    result = {
        'protocol': 'r34-h600-x-slot-diagnostic-v1',
        'endpoint': endpoint,
        'input': {
            'protocol': report['protocol'],
            'candidate_sha256': report['candidate_sha256'],
            'checkpoint_sha256': report['checkpoint_sha256'],
            'checkpoint_path': report['checkpoint_path'],
            'checkpoint_epoch': report['checkpoint_epoch'],
            'identity_protocol': report['identity']['protocol'],
            'training_images': report['training_images'],
            'h600_training_overlap': True,
        },
        'input_report': str(folder / 'report.json'),
        'input_report_sha256': endpoint['report_sha256'],
        'verified_sha256': pins,
        'r14_assets': d['index']['h600'],
        'witnesses': witness_records,
        'members': members,
        'weights': weights,
        'wbf_iou': .75,
        'x_nms_iou': .70,
        'credit_witnesses': ['R6', 'R7'],
        'pretop': 200,
        'top': 100,
        'cutoff': M.CUTOFF,
        'head_fits': 0,
        'full_head_used': False,
        'v16_exact_row_replay_images': len(stems),
        'results': results,
        'delta_vs_V16_pp': delta(P.KEYS, results['R34']['metrics'], v16_metrics),
        'reference': {
            'name': S.REFERENCES['V16'][0],
            'metrics': v16_metrics,
            'prediction_sha256': v16_record['prediction_sha256'],
        },
        'training_overlap': True,
        'independent_generalization': False,
        'interpretation': 'Training-internal diagnostic only; no retention threshold or inferential claim.',
    }
    return result


def check_inputs(M):
    """Perform CPU-only acceptance of all frozen scoring inputs without scoring AP."""
    import r33_score as S
    R, P = M.R, M.P
    pins = {}

    def check(path, expected):
        pins[str(path)] = M.require_hash(path, expected)

    for path, expected in S.PINS.items():
        check(path, expected)
    for key, path in [('code', 'r31_astra.py'), ('config', 'r31_astra_config.json'),
                      *((name, R31 / 'evidence' / f'{name}.json') for name in ('split', 'build', 'paired'))]:
        check(path, M.CFG['r31_' + key])
    check(R.INDEX, R.read(R31 / 'evidence/build.json')['index_sha256'])
    recipe_sha = P.sha('r32_cross_recipe.json')
    if recipe_sha != SLOT['recipe_sha256']:
        raise ValueError('Frozen V16 recipe SHA differs')

    _, manifest = P.manifest_context()
    d, stems, _gt, _names, _weights, _local = M.base()
    if stems != manifest:
        raise ValueError('R14 H600 order differs from the pinned manifest')
    fold_id, groups = M.folds(d)
    witnesses, witness_records = M.witness_inputs(stems)
    heads = S.load_heads(M, check)
    v16, v16_record = S.load_reference(M, check, 'V16', stems)
    if (len(fold_id) != len(stems) or len(heads) != 5 or len(witnesses) != 2
            or list(v16) != stems or len(set(groups)) != 364):
        raise ValueError('Frozen V16 scoring inputs do not cover consistent H600 stems')
    if 'torch' in sys.modules:
        raise RuntimeError('CPU input check unexpectedly imported torch')
    receipt = {
        'schema': 'r34-evaluation-ready-v1',
        'passed': True,
        'checked_utc': datetime.now(timezone.utc).isoformat(),
        'fusion_versions': VERSIONS,
        'verified_sha256': pins,
        'h600_images': len(stems),
        'h600_scenes': len(set(groups)),
        'oof_folds': len(heads),
        'witnesses': witness_records,
        'v16_reference': {
            'name': S.REFERENCES['V16'][0],
            'prediction_sha256': v16_record['prediction_sha256'],
            'rows': v16_record['rows'],
        },
        'slot': SLOT,
        'slot_recipe_sha256': recipe_sha,
        'training_overlap': True,
        'independent_generalization': False,
        'code_sha256': P.sha(__file__),
    }
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--candidates', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--check', action='store_true', help='validate frozen CPU scoring inputs only')
    args = parser.parse_args()
    if not __debug__ or os.name != 'nt' or Path.cwd().resolve() != Path(__file__).resolve().parent:
        parser.error('run from the Windows repository root, in the original fusion environment without -O')
    for name, expected in VERSIONS.items():
        if version(name) != expected:
            raise RuntimeError(f'Expected {name}=={expected}, found {version(name)}')
    if args.check:
        if args.candidates or args.output:
            parser.error('--check does not accept --candidates or --output')
    elif not args.candidates or not args.output:
        parser.error('--candidates and --output are required unless --check is used')
    folder = candidate_dir(args.candidates) if args.candidates else None
    sys.dont_write_bytecode = True
    import r33_score as S
    import r32_astra as M  # sets CUDA_VISIBLE_DEVICES=-1 and thread caps before numerical imports
    proc = M.psutil.Process()
    proc.nice(M.psutil.BELOW_NORMAL_PRIORITY_CLASS)
    start = time.monotonic()
    with M.threadpool_limits(limits=2):
        if not all(thread['num_threads'] <= 2 for thread in M.threadpool_info()):
            raise RuntimeError('CPU scoring thread limit differs')
        if args.check:
            result = check_inputs(M)
            result.update(versions=VERSIONS, python=sys.version, workers=0, threads=M.threadpool_info())
            ready = Path('runs/ops/r34-x-full/cpu/evaluation-ready.json')
            ready.parent.mkdir(parents=True, exist_ok=True)
            tmp = ready.with_name('evaluation-ready.tmp')
            M.R.save(tmp, result)
            tmp.replace(ready)
            print(ready)
            return
        args.output.mkdir(parents=True, exist_ok=False)
        result = score(M, folder, args.output)
        result.update(exit_code=0, code_sha256=M.P.sha(__file__), seconds=time.monotonic() - start,
                      versions=VERSIONS, python=sys.version, workers=0, threads=M.threadpool_info())
        tmp = args.output / 'report.tmp'
        M.R.save(tmp, result)
        tmp.replace(args.output / 'report.json')
    print(f"R34 - V16: {result['delta_vs_V16_pp']['mAP50-95']:+.6f} pp (training-internal diagnostic)")
    print(args.output / 'report.json')


if __name__ == '__main__':
    main()
