"""Independent, fixed-dose C4 fusion and geometry study using cached H600 only."""
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
if os.name != 'nt':
    raise RuntimeError('Run numerical research on Windows CPU')
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import time
import joblib
import numpy as np
import r15_score as P
import r38_r39_evaluate as E
from e05_competition_eval import CLASSES
from postproc_eval import fuse, submit
from r38_r39_credit import credited
from r9_cpu.d2_rt_duplicates_lib import nms
from r9_cpu.util import iou_matrix
from research.round8.box_api import trace, quality, pretop
from research.round8.box_metrics import localization, _pearson, _summary, RESIDUAL_NAMES
from research.r38_round8.increment import assets, resource
from research.r38_round8.joint import errors, add_errors, empty_errors, transitions
from threadpoolctl import threadpool_limits

PROTOCOL = Path('research/r43/protocol.json')
ENDPOINT = Path('runs/incoming/r43-c4/endpoint')
TS = (.5, .75, .9, .95)


def load(rec, stems):
    raw = P.read(rec['path'])
    for key in rec.get('selector', '').split('.'):
        if key: raw = raw[key]
    bank = E.unpack({s: raw[s] for s in stems})
    if rec.get('nms') is not None:
        bank = {s: nms(rows, rec['nms']) for s, rows in bank.items()}
    return bank


def worker(task):
    with threadpool_limits(limits=1):
        return worker_body(*task)


def worker_body(shard, stems, truth, records, extras, fold_id, protocol, out):
    start = time.monotonic()
    dest = Path(out) / f'shard-{shard}'
    dest.mkdir()
    spec = P.read('mmd_r38_r39_v16.json')
    banks = [load(r, stems) for r in records]
    names = [r['name'] for r in records]
    weights = [r['weight'] for r in records]
    raw = {name: load(rec, stems) for name, rec in extras.items()}
    new = {name: {s: nms(rows, .7) for s, rows in bank.items()} for name, bank in raw.items()}
    heads = [joblib.load(r['path']) for r in spec['heads']]
    refs = {'V16': load(dict(path=protocol['unified_evaluation'] + '/baseline.json.gz'), stems),
            'V16-C4': load(dict(path=protocol['unified_evaluation'] + '/add4.json.gz'), stems)}
    for name in ('CB-V16', 'CB-V20'):
        refs[name] = load(dict(path=protocol['joint']['path'] + '/' + name + '.json.gz'), stems)
    n6, n7 = names.index('R6'), names.index('R7')
    arrays, predictions = defaultdict(list), {name: {} for name in protocol['cases']}
    stats = {name: dict(lineage=Counter(), geometry=defaultdict(list), errors=empty_errors(),
                       baseline_errors=empty_errors(), baseline_replay=0, new_replay=0)
             for name in protocol['cases']}
    with gzip.open(dest / 'clusters.jsonl.gz', 'wt', encoding='utf-8', compresslevel=3) as cf:
        for ii, s in enumerate(stems):
            gt = truth[s]
            per = [b[s] for b in banks]
            gxy = np.array([g.xyxy for g in gt]).reshape(-1, 4)
            gc = np.array([g.category for g in gt])
            for name, case in protocol['cases'].items():
                prior = (['Full'] if case['full'] else []) + list(case['previous_additions'])
                pp = per + [new[p][s] for p in prior]
                ww = weights + ([4] if case['full'] else []) + list(case['previous_additions'].values())
                # Full-population baseline replay guards the contextual stream order.
                baseline = credited(fuse(pp, .75, ww), per[n6], per[n7], heads[fold_id[s]])
                assert baseline == refs[case['base']][s], ('baseline replay', name, s)
                stats[name]['baseline_replay'] += 1
                arrays[name + '__baseline'].extend(quality(gt, baseline).tolist())
                arrays[name + '__input'].extend(quality(gt, sum(pp, [])).tolist())
                add_errors(stats[name]['baseline_errors'], errors(gt, baseline)[0])
                fused, clusters = trace([*pp, new['C4'][s]], [*ww, protocol['new_parent_weight']])
                if ii < 2:
                    assert fused == fuse([*pp, new['C4'][s]], .75, [*ww, protocol['new_parent_weight']])
                final = credited(fused, per[n6], per[n7], heads[fold_id[s]])
                if name in refs:
                    assert final == refs[name][s], ('unified C4 replay', name, s)
                    stats[name]['new_replay'] += 1
                predictions[name][s] = final
                stages = dict(wbf=fused, pre200=pretop(fused), static100=submit(fused, 0), final100=final)
                for stage, rows in stages.items():
                    arrays[name + '__' + stage].extend(quality(gt, rows).tolist())
                add_errors(stats[name]['errors'], errors(gt, final)[0])
                finalkeys = {(r.category, r.xywh) for r in final}
                prekeys = {(r.category, r.xywh) for r in stages['pre200']}
                source_names = names + prior + ['C4']
                for ci, (f, cluster) in enumerate(zip(fused, clusters)):
                    z = np.asarray(cluster)
                    isnew = z[:, 3].astype(int) == len(pp)
                    if not isnew.any(): continue
                    selected = (f.category, f.xywh) in finalkeys
                    lin = stats[name]['lineage']
                    lin['c4_clusters'] += 1
                    lin['c4_only' if isnew.all() else 'mixed'] += 1
                    lin['final_c4_clusters'] += int(selected)
                    if not len(gt): continue
                    m = iou_matrix(z[:, 4:], gxy) * (int(f.category) == gc[None, :])
                    nq = m[isnew].max(0)
                    oq = m[~isnew].max(0) if (~isnew).any() else np.zeros(len(gt))
                    fq = quality(gt, [f])
                    relevant = np.maximum(fq, nq) >= .5
                    if not relevant.any(): continue
                    stats[name]['geometry']['fused_minus_c4'].extend((fq - nq)[relevant].tolist())
                    for t in TS:
                        lin[f'c4_hit_fused_miss_{t}'] += int(((nq >= t) & (fq < t)).sum())
                        lin[f'fused_hit_c4_miss_{t}'] += int(((fq >= t) & (nq < t)).sum())
                        lin[f'final_c4_hit_fused_miss_{t}'] += int(((nq >= t) & (fq < t)).sum()) * int(selected)
                    cf.write(json.dumps(dict(case=name, stem=s, cluster=ci, source_names=source_names,
                        members=z.tolist(), fused=[f.category, *f.xywh, f.confidence],
                        pre200=(f.category, f.xywh) in prekeys, final100=selected,
                        gt_hits=[dict(j=int(j), c4=float(nq[j]), old=float(oq[j]), fused=float(fq[j]))
                                 for j in np.flatnonzero(relevant)]), allow_nan=False) + '\n')
    for name, bank in predictions.items(): E.save_bank(dest / (name + '.json.gz'), bank)
    np.savez_compressed(dest / 'stages.npz', **{k: np.array(v) for k, v in arrays.items()})
    P.write(dest / 'summary.json', dict(stems=stems, cases=stats, seconds=time.monotonic()-start,
                                      resource=resource(), exit_code=0))
    return str(dest)


def score_task(task):
    name, truth, bank = task
    with threadpool_limits(limits=1):
        return name, E.metrics(truth, bank)


def main(out):
    started = time.monotonic()
    protocol = P.read(PROTOCOL)
    out.mkdir(parents=True, exist_ok=False)
    spec = P.read('mmd_r38_r39_v16.json')
    verified = E.check_assets(Path('.'), spec)
    incoming = P.read('runs/incoming/r43-c4/admission.json')
    assert incoming['exit_code'] == 0 and incoming['candidate_sha256'] == protocol['candidate_sha256']
    unified_dir = Path(protocol['unified_evaluation'])
    assert int((unified_dir.parent / 'logs/score.exit_code.txt').read_text()) == 0
    unified = P.read(unified_dir / 'report.json')
    assert unified['input_report']['candidate_sha256'] == protocol['candidate_sha256']
    for name, result in unified['results'].items():
        assert P.sha(unified_dir / (name + '.json.gz')) == result['prediction_sha256']
    prior = {}
    for key in ('increment', 'joint'):
        folder = Path(protocol[key]['path'])
        assert P.sha(folder / 'report.json') == protocol[key]['report_sha256']
        prior[key] = P.read(folder / 'report.json')
        assert prior[key]['exit_code'] == 0
    objects, truth, dims, _, oldpins = assets()
    inc = Path(protocol['increment']['path'])
    arrays_path = inc / 'aligned_gt.npz'
    assert P.sha(arrays_path) == prior['increment']['artifacts']['aligned_gt.npz']['sha256']
    with np.load(arrays_path, allow_pickle=False) as z: q = {k: z[k] for k in z.files}
    report, c4, validation = E.export(ENDPOINT, list(truth))
    assert report['checkpoint_sha256'] == protocol['checkpoint_sha256']
    loc, arr = localization(truth, {'C4': c4}, dims)
    q['q__C4'] = arr['iou']['C4']
    q['residual__C4'] = arr['residual']['C4']
    q['residual_pixels__C4'] = arr['residual_pixels']['C4']
    q['q__C4_nms'] = np.concatenate([quality(truth[s], nms(c4[s], .7)) for s in truth])
    pairs = {}
    for p in ('X', 'Full', 'C3', 'Best', 'Final', 'R7'):
        common = (q['q__C4'] >= .5) & (q['q__' + p] >= .5)
        a, b = q['residual__C4'][common], q['residual__' + p][common]
        norm = np.linalg.norm(a[:, :2], axis=1) * np.linalg.norm(b[:, :2], axis=1)
        good = norm > 0
        pairs[p] = dict(common_gt=int(common.sum()), iou_r=_pearson(q['q__C4'], q['q__'+p]),
            residual_r={name: _pearson(a[:, i], b[:, i]) for i, name in enumerate(RESIDUAL_NAMES[:4])},
            center_cosine=_summary((a[good, :2]*b[good, :2]).sum(1)/norm[good]),
            absolute_residual=dict(C4=np.mean(abs(a), axis=0).tolist(), other=np.mean(abs(b), axis=0).tolist()))
    records = E.baseline_streams(spec)
    desc = P.read('research/round8/box_inputs.json')
    extras = {r['name']: r for r in desc['banks'] if r['name'] in ('Full', 'Best')}
    extras['C3'] = dict(path='runs/ops/r38-c3/endpoint/candidates.json.gz',
                        sha256=P.read('runs/ops/r38-c3/endpoint/report.json')['candidate_sha256'])
    extras['C4'] = dict(path=str(ENDPOINT / 'candidates.json.gz'), sha256=protocol['candidate_sha256'])
    for r in extras.values(): E.checked(Path('.'), r)
    for name in ('CB-V16', 'CB-V20'):
        assert P.sha(Path(protocol['joint']['path']) / (name+'.json.gz')) == prior['joint']['results'][name]['prediction_sha256']
    fid = {r['stem']: i for i, fold in enumerate(P.read(spec['folds']['path'])['folds']) for r in fold}
    stems = list(truth)
    tasks = [(i, list(chunk), {s: truth[s] for s in chunk}, records, extras, fid, protocol, str(out))
             for i, chunk in enumerate(np.array_split(stems, 4))]
    with ProcessPoolExecutor(max_workers=4) as pool: shards = list(pool.map(worker, tasks))
    stage_lists = defaultdict(list)
    allrows = {name: {} for name in protocol['cases']}
    combined = {name: dict(lineage=Counter(), geometry=defaultdict(list), errors=empty_errors(),
                          baseline_errors=empty_errors(), baseline_replay=0, new_replay=0) for name in allrows}
    resources = []
    for dest in map(Path, shards):
        summary = P.read(dest / 'summary.json')
        resources.append(summary['resource'])
        with np.load(dest / 'stages.npz', allow_pickle=False) as z:
            for k in z.files: stage_lists[k].append(z[k])
        for name, stats in summary['cases'].items():
            allrows[name].update(E.unpack(P.read(dest / (name+'.json.gz'))))
            combined[name]['lineage'].update(stats['lineage'])
            for key, vals in stats['geometry'].items(): combined[name]['geometry'][key].extend(vals)
            for key in ('errors', 'baseline_errors'): add_errors(combined[name][key], stats[key])
            for key in ('baseline_replay', 'new_replay'): combined[name][key] += stats[key]
    stages = {k: np.concatenate(v) for k, v in stage_lists.items()}
    scores = {'V16-C4': unified['results']['add4']['metrics']}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for name, score in pool.map(score_task, [(n, truth, r) for n, r in allrows.items() if n not in scores]):
            scores[name] = score
    results = {}
    for name, case in protocol['cases'].items():
        st = {k.split('__', 1)[1]: v for k, v in stages.items() if k.startswith(name+'__')}
        base_score = (unified['results']['baseline']['metrics'] if case['base']=='V16'
                      else prior['joint']['results'][case['base']]['metrics'])
        retain = {}
        for t in TS:
            novel_raw = (st['input'] < t) & (q['q__C4'] >= t)
            novel_nms = (st['input'] < t) & (q['q__C4_nms'] >= t)
            retain[str(t)] = dict(raw_new=int(novel_raw.sum()), nms_new=int(novel_nms.sum()),
                raw_new_stages={k: int((novel_raw & (v >= t)).sum()) for k, v in st.items()},
                nms_new_stages={k: int((novel_nms & (v >= t)).sum()) for k, v in st.items()})
        slices = {}
        for field in ('size', 'scene_slice', 'class', 'fold'):
            if field == 'class': values = [CLASSES[int(r['gt'][0])] for r in objects]
            elif field == 'fold': values = [fid[r['stem']] for r in objects]
            else: values = [r[field] for r in objects]
            slices[field] = {}
            for val in sorted(set(values)):
                mask = np.array([v == val for v in values])
                slices[field][str(val)] = dict(gt=int(mask.sum()),
                    transitions=transitions(st['baseline'][mask], st['final100'][mask]),
                    c4_raw_hits={str(t): int((mask & (q['q__C4'] >= t)).sum()) for t in TS},
                    c4_nms_new={str(t): int((mask & (st['input']<t) & (q['q__C4_nms']>=t)).sum()) for t in TS})
        path = out / (name+'.json.gz')
        E.save_bank(path, allrows[name])
        stats = combined[name]
        results[name] = dict(metrics=scores[name], baseline_metrics=base_score,
            delta_pp={k: 100*(scores[name][k]-base_score[k]) for k in P.KEYS},
            training_overlap=case['full'], novel_coverage=retain,
            final_transitions=transitions(st['baseline'], st['final100']), slices=slices,
            lineage=stats['lineage'], geometry={k: _summary(v) for k, v in stats['geometry'].items()},
            errors=stats['errors'], baseline_errors=stats['baseline_errors'],
            baseline_exact_images=stats['baseline_replay'], unified_exact_images=stats['new_replay'],
            prediction_sha256=P.sha(path), score_reused=(name in ('V16-C4',)))
    np.savez_compressed(out / 'aligned_gt.npz', **q)
    np.savez_compressed(out / 'stages.npz', **stages)
    P.write(out / 'report.json', dict(protocol=protocol, protocol_sha256=P.sha(PROTOCOL),
        input_report_sha256=P.sha(ENDPOINT/'report.json'), candidate_sha256=protocol['candidate_sha256'],
        checkpoint_dependency=False, localization=loc, c4_pairs=pairs, results=results,
        validation=validation, baseline_assets=verified, old_geometry_assets=oldpins,
        resources=resources, seconds=time.monotonic()-started, head_fits=0, new_final_scores=2,
        source_sha256={str(p): P.sha(p) for p in (Path(__file__), PROTOCOL, Path('research/round8/box_api.py'),
                       Path('r38_r39_credit.py'), Path('postproc_eval.py'), Path('e05_competition_eval.py'))},
        artifacts={p.name: dict(sha256=P.sha(p), bytes=p.stat().st_size) for p in out.iterdir() if p.is_file()}, exit_code=0))
    print(out / 'report.json', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True, type=Path)
    args = ap.parse_args()
    with threadpool_limits(limits=1): main(args.output)
