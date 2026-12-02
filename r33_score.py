"""Score one R33 H600 export in the original Windows `fusion` environment, from the repo root.

python r33_score.py --candidates PATH --output DIR
PATH: the r33_deimv2.py collect export (directory or its candidates.json.gz), with
report.json and the completed final EMA checkpoint. DIR must be new. report.json
is written last on success.
"""
import argparse
from collections import defaultdict
import gc
from importlib.metadata import version
import os
from pathlib import Path
import sys
import time


R31 = Path('runs/research/mmd-r31-astra')
X01 = Path('runs/research/mmd-r32-astra/study/x-01')
R28 = Path('runs/ops/r28-jobs/mmd-r28-x-1024-cpu3/managed')
VERSIONS = {'numpy': '1.26.4', 'scikit-learn': '1.7.2', 'joblib': '1.6.0', 'ensemble-boxes': '1.0.11'}
# Hash roots from R32 x-01/execution.json, R31 inputs, and R28's sealed archive.
PINS = {
    'r32_astra.py': '9b961b1baf3587938e347ba207092da2949ba4a7756556a63b37a682c0e17e96',
    'r32_astra_config.json': '60d1440370e1a731026a31f023721d3ecbfdd58f9a24372d0f161d1c8aa134b0',
    'r14_astra_research.py': 'e8656b47051e8d7f7b9d8c4706ec9bb87df9f2b1e5ac1e3b42240cd89c9600f0',
    'r15_score.py': 'c150e6c4d1379583a24d1d31ef35de4029605fa7b60b32c053742d1f332dfc8f',
    'r9_cpu/util.py': '5bfadeed3aa9f94b0005b3cc026cba26840b723330c09bcccc5c044e73a92208',
    R31/'evidence/inputs/R6.json': 'bc935038765e1bfda794dea0213c2f8b09c1dc9c11f78e2a01cdc3348781c9ad',
    R31/'evidence/inputs/R7.json': '92ccf58c0a37f65fbf46ae0a7f0f9a1330f5784e2897287ecbb3927530570a3e',
    R28/'final/candidates.json.gz': '130487c7593187563636cb9f7ebc6505fad82c10c9a620e40c8d42c2631e57b3',
    R28/'final-score-output/scores.json': '9410e8fc8eaabcbe312196281f0167336a831c5eb3178f47cba9886a35925d1a',
    R28/'best-score-output/scores.json': '1cbdd21bdf192fc8375c07ffe33ccbb846fed8db18668185fa2d65971ac91f86',
}
REFERENCES = {  # pinned score receipts in x-01 contain the ORIGINAL prediction hashes
    'V16': ('Refit-Final-transfer', '4ed419af469eb66bd0fc968a96cc9dbfc96b405f520eb47d24d0576e1c0163bf'),
    'Best93': ('Refit-Best-transfer', '45c40349ba70e0765c7613afaaccf4e16f35694bf73e1a89eb0219a7f9668d1f'),
}


def candidate_dir(path):
    if path.is_dir():
        return path
    if path.name == 'candidates.json.gz' and path.is_file():
        return path.parent
    raise ValueError('--candidates must be an export directory or its candidates.json.gz')


def load_heads(M, check):
    models = M.R.read(R31/'evidence/paired.json')['models']
    heads = []
    for j in range(5):
        path = R31/'models'/f'RealCredit-{j}.joblib'
        check(path, models[str(path)])  # pinned paired.json, then verify before unpickling
        model = M.joblib.load(path)
        if type(model) is not M.HistGradientBoostingRegressor or model.n_features_in_ != 32:
            raise ValueError(f'Unexpected OOF head: {path}')
        heads.append(model)
    return heads


def verify_endpoint(P, report):
    """Do not accidentally score a valid R28 Best/Final export as the R33 child."""
    ident = report['identity']
    plan_path = Path('mmd_r33_best93.json')
    plan = P.read(plan_path)
    complete_path = Path(report['checkpoint_path']).parent/'complete.json'
    complete = P.read(complete_path)
    infer = {'precision': 'FP32', 'loader': 'official validation RGB square1024/ImageNet normalize',
             'postprocess': 'official flattened query-class top300; threshold0; clip boxes, no NMS'}
    if not (report['architecture'] == 'DEIMv2-DINOv3-X' and report['inference'] == infer
            and ident['protocol'] == 'mmd-r33-best93-v1' and ident['recipe'] == plan
            and ident['recipe_sha256'] == P.sha(plan_path) and ident['trainer_sha256'] == P.sha('r33_deimv2.py')
            and ident['parent_checkpoint_sha256'] == plan['parent_best_sha256'] ==
                '6f0dbc7d2c6415f7354f20643ad46556a63af6161a812bf6f888667dccdd0555'
            and report['checkpoint_epoch'] == complete['epoch'] == plan['endpoint_epoch'] == 100
            and report['checkpoint_selection_bias'] is True and complete['identity'] == ident
            and complete['checkpoint_sha256'] == report['checkpoint_sha256']):
        raise ValueError('Not the completed fixed R33 Best93-fork endpoint')
    return dict(protocol=ident['protocol'], plan_sha256=ident['recipe_sha256'], trainer_sha256=ident['trainer_sha256'],
                parent_checkpoint_sha256=ident['parent_checkpoint_sha256'], complete_sha256=P.sha(complete_path))


def load_reference(M, check, label, stems):
    name, h = REFERENCES[label]
    score = X01/'evidence/scores'/f'{name}.json'
    check(score, h)
    rec = M.R.read(score)
    path = X01/'predictions'/f'{name}.json.gz'
    assert Path(rec['prediction_path']) == path
    check(path, rec['prediction_sha256'])
    rows = M.R.unpack(M.R.read(path))
    assert list(rows) == stems and sum(map(len, rows.values())) == rec['rows']
    return rows, rec


def x_slot(M, cross, weights, x_nms, head):
    pool = M.pretop(M.fuse([*cross, x_nms], .75, weights))
    if not pool:
        return []
    # Last two CROSS streams are the NMS70 R6 and R7 witnesses, in that order.
    return M.rerank(pool, head.predict(M.features(pool, cross[-2], cross[-1])))


def delta(keys, new, old):
    return {k: 100 * (new[k] - old[k]) for k in keys}


def score(M, folder, out):
    R, P, np = M.R, M.P, M.np
    pins = {}

    def check(path, digest):
        pins[str(path)] = M.require_hash(path, digest)

    for path, h in PINS.items():
        check(path, h)
    for key, path in [('code', 'r31_astra.py'), ('config', 'r31_astra_config.json'),
                      *((k, R31/'evidence'/f'{k}.json') for k in ('split', 'build', 'paired'))]:
        check(path, M.CFG['r31_' + key])
    check(R.INDEX, R.read(R31/'evidence/build.json')['index_sha256'])

    _, manifest = P.manifest_context()
    report, bank, gate = P.validate_candidate_dir(folder, manifest, 'deim')
    if (not gate['fusion_eligible'] or not gate['checkpoint_hash_verified'] or
            report.get('h600_training_overlap') is not False):
        raise ValueError('Need a verified Train1400/H600-disjoint checkpoint and full export')
    endpoint = verify_endpoint(P, report)
    d, stems, gt, names, weights, local = M.base()  # R14 verifies all original banks, truth, dims, scenes
    assert stems == manifest
    fid, groups = M.folds(d)  # verifies each held-out stem AND scene against the pinned R31 split
    heads = load_heads(M, check)
    witnesses, witness_records = M.witness_inputs(stems)
    final_x = P.read_candidate_rows(R28/'final/candidates.json.gz', stems)
    v16, v16_rec = load_reference(M, check, 'V16', stems)
    raw, nms70, fused = {}, {}, {}
    members = names + ['FullLocal-A', 'R6', 'R7', 'X']
    weights = weights + [.5, .5, 4]
    assert len(weights) == len(members) == 19 and sum(weights) == 20.5
    for i, s in enumerate(stems):
        if i % 50 == 0:
            M.H.safe_memory()
        cross = M.base_per(d, s, names, local) + [R.nms(b[s], .7) for b in witnesses]
        head = heads[fid[i]]
        if x_slot(M, cross, weights, R.nms(final_x[s], .7), head) != v16[s]:
            raise ValueError('V16 held-out prediction replay differs: ' + s)
        x = R.nms(bank[s], .7)
        raw[s], nms70[s] = M.submit(bank[s], 0), M.submit(x, 0)  # r28_score single_raw/single_nms70
        fused[s] = x_slot(M, cross, weights, x, head)
    del d['banks'], witnesses, heads, final_x, bank, local
    gc.collect()

    results = {}
    for name, rows in [('single_raw', raw), ('single_nms70', nms70), ('R33', fused)]:
        path = out/(name + '.json.gz')
        R.cache(path, rows)
        results[name] = dict(metrics=P.score_metrics(R, gt, rows), prediction_path=str(path),
                             prediction_sha256=P.sha(path), rows=sum(map(len, rows.values())))
    del raw, nms70
    single = {}
    for tag, label in [('best', 'Best93'), ('final', 'Final100')]:
        source = R28/(tag + '-score-output')/'scores.json'
        orig = R.read(source)
        single[label] = {k: dict(reference={m: orig[k]['metrics'][m] for m in R.KEYS},
                                 delta_pp=delta(R.KEYS, results[k]['metrics'], orig[k]['metrics']))
                         for k in ('single_raw', 'single_nms70')}

    # One precomputed match table per endpoint, same scene draws and identity check as R32.
    blocks = defaultdict(list)
    for i, g in enumerate(groups):
        blocks[g].append(i)
    draws = M.scene_resamples([blocks[g] for g in sorted(blocks)], len(stems), 300)
    samples = [np.ones(len(stems), int), *draws, *((fid == f).astype(int) for f in range(5))]

    def table(rows, metrics):
        rank, counts, _ = M.rank_diagnostics(gt, rows, d['dims'])
        t = M.weighted_metrics(rank, counts, samples)
        if not np.allclose(t[0], [metrics[k] for k in R.KEYS], rtol=0, atol=1e-12):
            raise ValueError('Paired scorer differs from reference metrics')
        return t

    t = table(fused, results['R33']['metrics'])
    comparisons = {}
    for label in REFERENCES:
        rows, rec = (v16, v16_rec) if label == 'V16' else load_reference(M, check, label, stems)
        dt = 100 * (t - table(rows, rec['metrics']))
        comparisons[label] = dict(reference_name=REFERENCES[label][0], reference_metrics=rec['metrics'],
                                  reference_prediction_sha256=rec['prediction_sha256'],
                                  delta_pp=delta(R.KEYS, results['R33']['metrics'], rec['metrics']),
                                  ci95_pp=dict(zip(R.KEYS, np.quantile(dt[1:1+len(draws)], [.025,.975], axis=0).T)),
                                  fold_map_delta_pp=dt[-5:, 0])
    assert 'torch' not in sys.modules
    keys = ('candidate_sha256', 'checkpoint_sha256', 'checkpoint_path', 'checkpoint', 'loaded_ema_sha256',
            'checkpoint_epoch', 'architecture', 'inference', 'training_images', 'checkpoint_selection_bias')
    return dict(protocol='r33-h600-x-slot-oof-v1', endpoint=endpoint, input={k: report[k] for k in keys if k in report},
                input_report=str(folder/'report.json'), input_report_sha256=P.sha(folder/'report.json'), validation=gate,
                verified_sha256=pins, r14_assets=d['index']['h600'], witnesses=witness_records,
                members=members, weights=weights, wbf_iou=.75, x_nms_iou=.70, credit_witnesses=['R6', 'R7'],
                pretop=200, top=100, cutoff=M.CUTOFF, head_fits=0, full_head_used=False,
                fold_images=np.bincount(fid), v16_exact_row_replay_images=len(stems),
                results=results, single_vs_r28=single, fusion_vs_oof=comparisons,
                uncertainty=dict(method='paired percentile scene bootstrap of fixed historical OOF predictions',
                                 scenes=len(blocks), draws=len(draws), seed=20261124,
                                 limitation='Conditional on H600 and frozen heads; Best93 selected using H600.'))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--candidates', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if not __debug__ or os.name != 'nt' or Path.cwd().resolve() != Path(__file__).resolve().parent:
        parser.error('run from the Windows repository root, in the original fusion environment without -O')
    for name, expected in VERSIONS.items():
        if version(name) != expected:
            raise RuntimeError(f'Expected {name}=={expected}, found {version(name)}')
    folder = candidate_dir(args.candidates)
    sys.dont_write_bytecode = True
    import r32_astra as M  # sets CUDA_VISIBLE_DEVICES=-1 and thread caps before numerical imports
    proc = M.psutil.Process()
    proc.nice(M.psutil.BELOW_NORMAL_PRIORITY_CLASS)
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    with M.threadpool_limits(limits=2):
        assert all(t['num_threads'] <= 2 for t in M.threadpool_info())
        result = score(M, folder, args.output)
        result.update(exit_code=0, code_sha256=M.P.sha(__file__), seconds=time.monotonic()-start,
                      versions=VERSIONS, python=sys.version, workers=0, threads=M.threadpool_info())
        tmp = args.output/'report.tmp'
        M.R.save(tmp, result)
        tmp.replace(args.output/'report.json')
    for label, pair in result['fusion_vs_oof'].items():
        print(f"R33 - {label}: {pair['delta_pp']['mAP50-95']:+.6f} pp")
    print(args.output/'report.json')


if __name__ == '__main__':
    main()
