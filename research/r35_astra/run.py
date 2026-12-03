"""Read-only V16 H600 lineage/error census. Windows CPU; no detector imports.

Run from the repository root with the original fusion Python. Only --output
is writable. No prediction edits, fitting, Oracle AP, or parameter search.
"""
import os
import sys
from pathlib import Path

if os.name != 'nt' or not __debug__:
    raise RuntimeError('Windows CPU with assertions required')
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '2'
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gc
import json
import time
import numpy as np
import psutil
from threadpoolctl import threadpool_info, threadpool_limits
import ensemble_boxes.ensemble_boxes_wbf as W
import r32_astra as M
import r33_score as S
from e05_competition_eval import ap101, iou
from r9_cpu.util import arr, iou_matrix

R, P, Box = M.R, M.P, M.Box
TS = (.5, .75, .9, .95)
STAGES = ('input', 'eligible', 'full', 'valid', 'pre200', 'static100', 'final100')
PROC = psutil.Process()


def guard():
    if psutil.virtual_memory().available < 2 * 2**30:
        raise RuntimeError('Yield to R34: available physical memory below 2 GiB')
    if PROC.memory_info().rss > 1800 * 2**20:
        raise RuntimeError('Research RSS exceeds 1800 MiB budget')
    assert 'torch' not in sys.modules


def trace(per, weights):
    """Same prefilter, greedy cluster updates and operation order as frozen WBF.

    Retain actual membership (source ID in column 3), not final-box neighbors.
    Validated against unmodified fuse on every image below.
    """
    weights = np.array(weights)
    filtered = W.prefilter_boxes(
        [[list(np.clip(b.xyxy, 0, 1)) for b in rows] for rows in per],
        [[b.confidence for b in rows] for rows in per],
        [[b.category for b in rows] for rows in per], weights, .001)
    allrows, members = [], []
    for rows in filtered.values():
        clusters, weighted = [], np.empty((0, 8))
        for row in rows:
            ix, _ = W.find_matching_box_fast(weighted, row, .75)
            if ix < 0:
                clusters.append([row.copy()])
                weighted = np.vstack((weighted, row.copy()))
            else:
                clusters[ix].append(row)
                weighted[ix] = W.get_weighted_box(clusters[ix], 'avg')
        for j, cluster in enumerate(clusters):
            weighted[j, 1] = weighted[j, 1] * min(len(weights), len(cluster)) / weights.sum()
        allrows.extend(weighted)
        members.extend(clusters)
    allrows = np.array(allrows)
    if not len(allrows):
        return [], []
    order = allrows[:, 1].argsort()[::-1]
    output = []
    for r in allrows[order]:
        x1, y1, x2, y2 = r[4:]
        output.append(Box(int(r[0]), ((x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1), min(float(r[1]), 1.)))
    return output, [members[j] for j in order]


def matrix(rows, gt):
    pc, px, _ = arr(rows)
    cc, gx, _ = arr(gt)
    mm = iou_matrix(px, gx)
    same = pc[:, None] == cc[None, :]
    return mm, mm * same, mm * ~same


def maxima(m):
    return m.max(0) if len(m) else np.zeros(m.shape[1])


def greedy(m, threshold):
    """Image-local score order suffices for the official one-to-one matches."""
    used = np.zeros(m.shape[1], bool)
    assignment = np.full(len(m), -1, int)
    for i in range(len(m)):
        eligible = np.where(used, -1, m[i])
        if len(eligible) and eligible.max() >= threshold:
            j = int(eligible.argmax())
            assignment[i] = j
            used[j] = True
    return assignment


def contracts():
    # One candidate covering two objects must not be counted twice as a TP.
    assert list(greedy(np.array([[.8, .7], [.9, .1]]), .5)) == [0, -1]
    assert list(greedy(np.array([[.8, .7], [.9, .6]]), .5)) == [0, 1]
    # Matching resets per threshold, so a localization error cannot consume GT.
    assert list(greedy(np.array([[.6], [.95]]), .9)) == [-1, 0]


def summarize(objects, stages, source_names, family_names, detections, lineage):
    result = {'gt': len(objects), 'thresholds': TS, 'stage_rows': stages,
              'stage_coverage': {}, 'transitions': {}, 'partition': {},
              'slices': {}, 'source_coverage': {}, 'families': {},
              'detection_errors': {}, 'cluster_lineage': dict(lineage)}
    q = {k: np.array([o['q'][k] for o in objects]) for k in STAGES}
    wrong = {k: np.array([o['wrong'][k] for o in objects]) for k in STAGES}
    def counts(mask):
        return {k: [int(sum((q[k] >= t) & mask)) for t in TS] for k in STAGES}
    allmask = np.ones(len(objects), bool)
    result['stage_coverage'] = counts(allmask)
    for a, b in zip(('input', 'eligible', 'full', 'valid', 'pre200'), ('eligible', 'full', 'valid', 'pre200', 'final100')):
        result['transitions'][a+'->'+b] = {
            str(t): {'lost': int(sum((q[a]>=t)&(q[b]<t))),
                     'gained': int(sum((q[a]<t)&(q[b]>=t)))} for t in TS}
    for t in TS:
        labels = []
        for o in objects:
            if o['q']['final100'] >= t: label = 'final_geometric_hit'
            elif o['q']['pre200'] >= t: label = 'final_selection_loss'
            elif o['q']['valid'] >= t: label = 'pre200_cap_loss'
            elif o['q']['full'] >= t: label = 'cutoff_or_validity_loss'
            elif o['q']['eligible'] >= t: label = 'fusion_geometry_loss'
            elif o['q']['input'] >= t: label = 'WBF_prefilter_loss'
            elif o['wrong']['input'] >= t: label = 'input_wrong_class_only'
            elif o['q']['input'] >= .1 or o['wrong']['input'] >= .1: label = 'input_localization_shortfall'
            else: label = 'input_no_overlap_ge10'
            labels.append(label)
        result['partition'][str(t)] = dict(Counter(labels))
        for o, label in zip(objects, labels):
            o.setdefault('partition', {})[str(t)] = label
    for field in ('class', 'size', 'scene_slice', 'resolution', 'input_short_side'):
        result['slices'][field] = {}
        for value in sorted({o[field] for o in objects}):
            mask = np.array([o[field] == value for o in objects])
            result['slices'][field][str(value)] = {
                'gt': int(sum(mask)), 'coverage': counts(mask),
                'final_wrong_only': [int(sum(mask&(q['final100']<t)&(wrong['final100']>=t))) for t in TS],
                'partition': {str(t): dict(Counter(o['partition'][str(t)] for o in objects if o[field]==value)) for t in TS}}
    for name in source_names:
        v = np.array([o['sources'][name] for o in objects])
        rest = np.array([max(x for n,x in o['sources'].items() if n!=name) for o in objects])
        result['source_coverage'][name] = {'hit': [int(sum(v>=t)) for t in TS],
            'unique': [int(sum((v>=t)&(rest<t))) for t in TS]}
    for t in TS:
        hit = np.array([[o['families'][n]>=t for n in family_names] for o in objects])
        result['families'][str(t)] = {'names': family_names,
            'hit_counts': hit.sum(0), 'hit_family_count': dict(Counter(map(int, hit.sum(1)))),
            'pair_shared_miss': (~hit).astype(int).T @ (~hit).astype(int),
            'pair_miss_jaccard': [[float(sum(~hit[:,i]&~hit[:,j])/max(1,sum(~hit[:,i]|~hit[:,j])))
                                   for j in range(len(family_names))] for i in range(len(family_names))]}
    # Counts by rank band avoid letting 50k+ low-score tails dominate the story.
    # Before-last-TP is a ranking diagnostic, not a TIDE isolated delta-AP.
    for t in TS:
        records = detections[str(t)]
        groups = {'top10': [r for r in records if r['rank']<10],
                  'top20': [r for r in records if r['rank']<20], 'all100': records}
        relevant = []
        class_ap = {}
        for c in range(12):
            rows = sorted((r for r in records if r['class']==c), key=lambda r:-r['score'])
            positions = [i for i,r in enumerate(rows) if r['error']=='TP']
            if positions: relevant += rows[:positions[-1]+1]
            n = sum(o['class']==M.CLASSES[c] for o in objects)
            class_ap[M.CLASSES[c]] = ap101([r['error']=='TP' for r in rows], n)
        groups['before_last_TP_per_class'] = relevant
        result['detection_errors'][str(t)] = {
            'counts': {k: dict(Counter(r['error'] for r in rows)) for k,rows in groups.items()},
            'per_class_AP_reconstructed': class_ap,
            'confusion_top20': dict(Counter(M.CLASSES[r['class']]+'->'+r['gt_class']
                for r in groups['top20'] if r['error']=='classification'))}
    scenes = defaultdict(lambda: Counter())
    for o in objects:
        scenes[o['scene']]['gt'] += 1
        for t in TS:
            if o['q']['input']<t: scenes[o['scene']]['input_miss_'+str(t)] += 1
            if o['q']['final100']<t: scenes[o['scene']]['final_miss_'+str(t)] += 1
    result['hard_scenes'] = [dict(scene=k, **v) for k,v in sorted(scenes.items(), key=lambda kv:-kv[1]['final_miss_0.75'])[:20]]
    result['examples'] = {}
    for label in sorted(set(o['partition']['0.75'] for o in objects)):
        result['examples'][label] = [{k:o[k] for k in ('stem','j','class','scene','size','q','wrong')}
                                     for o in objects if o['partition']['0.75']==label][:8]
    return result


def run(out):
    started = time.monotonic()
    contracts()
    pins = {}
    def check(path, expected):
        pins[str(path)] = M.require_hash(path, expected)
    for path, expected in S.PINS.items():
        check(path, expected)
    for k, p in [('code','r31_astra.py'), ('config','r31_astra_config.json'),
                  *((n, S.R31/'evidence'/f'{n}.json') for n in ('split','build','paired'))]:
        check(p, M.CFG['r31_'+k])
    check('r32_cross_recipe.json', '8406bcf24903a06ab8557a1841667c06ab30592bbf03d37e767cd0532f836408')
    guard()
    d, ss, gt, names, weights, local = M.base()
    fid, scenes = M.folds(d)
    heads = S.load_heads(M, check)
    raw, witness_records = M.witness_inputs(ss)
    x = P.read_candidate_rows(S.R28/'final/candidates.json.gz', ss)
    saved, receipt = S.load_reference(M, check, 'V16', ss)
    names = names + ['FullLocal-A','R6','R7','XFinal']
    weights += [.5,.5,4]
    assert len(names)==19 and sum(weights)==20.5
    family_names = ['YOLO_RGBDT','YOLO_RGB','RT_RGB','DEIM_RGB','RF_RGB','W_RGB','R6_RGBIR','R7_RGBIR','X_RGB']
    family_ids = [[i for i,n in enumerate(names[:12]) if n.startswith('a')],
                  [i for i,n in enumerate(names[:12]) if not n.startswith('a')],
                  [12],[13],[14],[15],[16],[17],[18]]
    novel = set(R.read(d['index']['h600']['scene_slices']['path'])['novel'])
    objects, detections = [], {str(t): [] for t in TS}
    stage_rows, lineage, raw_extra = Counter(), Counter(), Counter()
    for ii,s in enumerate(ss):
        guard()
        per = M.base_per(d,s,names[:15],local)+[R.nms(b[s],.7) for b in raw]+[R.nms(x[s],.7)]
        full, clusters = trace(per, weights)
        assert full == M.fuse(per,.75,weights), ('full trace parity',s)
        pre = M.pretop(full)
        final = M.rerank(pre,heads[fid[ii]].predict(M.features(pre,per[-3],per[-2])))
        assert final == saved[s], ('OOF final parity',s)
        eligible=[]
        for cluster in clusters:
            for r in cluster:
                x1,y1,x2,y2=r[4:]
                eligible.append(Box(int(r[0]),((x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1),float(r[1]/weights[int(r[3])])))
        stages = {'input': sum(per,[]), 'eligible':eligible, 'full':full,
                  'valid': sorted([b for b in full if b.confidence>M.CUTOFF and M.valid_box(b)],key=lambda b:-b.confidence),
                  'pre200':pre, 'static100':M.submit(full,0), 'final100':final}
        mats = {k:matrix(v,gt[s]) for k,v in stages.items()}
        q = {k:maxima(v[1]) for k,v in mats.items()}
        wrong = {k:maxima(v[2]) for k,v in mats.items()}
        sources = [maxima(matrix(v,gt[s])[1]) for v in per]
        families = [np.max([sources[j] for j in ids],axis=0) for ids in family_ids]
        for k,v in stages.items(): stage_rows[k] += len(v)
        for tag, rb, post in zip(('R6','R7','XFinal'),[raw[0][s],raw[1][s],x[s]],per[-3:]):
            a=maxima(matrix(rb,gt[s])[1]); b=maxima(matrix(post,gt[s])[1])
            raw_extra[tag+'_raw_rows'] += len(rb)
            raw_extra[tag+'_nms_rows'] += len(post)
            for t in TS: raw_extra[tag+'_NMS_lost_'+str(t)] += int(sum((a>=t)&(b<t)))
        # Trace member opportunity and target collisions in actual clusters.
        full_ids={b:j for j,b in enumerate(full)}
        pre_ids={full_ids[b] for b in pre}
        # Use coordinate+class lookup for score-changing RealCredit rows.
        final_keys={(v.category,v.xywh) for v in final}
        final_ids={j for j,b in enumerate(full) if (b.category,b.xywh) in final_keys}
        raw_gt = arr(gt[s])[1]
        cc = np.array([b.category for b in gt[s]])
        for j,(f,member) in enumerate(zip(full,clusters)):
            z=np.asarray(member)
            mm=iou_matrix(z[:,4:],raw_gt)*(int(f.category)==cc[None,:])
            mq=maxima(mm)
            fq=mats['full'][1][j]
            for t in TS:
                losses=(mq>=t)&(fq<t)
                gains=(mq<t)&(fq>=t)
                lineage['member_hit_fused_miss_pairs_'+str(t)] += int(sum(losses))
                lineage['fused_hit_member_miss_pairs_'+str(t)] += int(sum(gains))
                if j in final_ids:
                    lineage['final_member_hit_fused_miss_pairs_'+str(t)] += int(sum(losses))
            eligible=mm>=.5
            nearest=mm.argmax(1) if len(gt[s]) else np.zeros(len(z),int)
            claimed={int(k) for k,v in zip(nearest,eligible.any(1)) if v}
            if len(claimed)>1:
                lineage['clusters_with_multiple_member_nearest_GT50'] += 1
                if j in pre_ids: lineage['pre200_multiple_member_nearest_GT50'] += 1
            lineage['clusters'] += 1
        w,h=d['dims'][s]
        for j,b in enumerate(gt[s]):
            area=b.xywh[2]*w*b.xywh[3]*h
            short=1024*min(b.xywh[2],b.xywh[3])
            objects.append(dict(stem=s,j=j,**{'class':M.CLASSES[b.category]},scene=str(scenes[ii]),
                size='small<32^2' if area<32**2 else ('medium<96^2' if area<96**2 else 'large'),
                input_short_side='<8' if short<8 else ('8-16' if short<16 else ('16-32' if short<32 else '>=32')),
                scene_slice='novel' if s in novel else 'shared', resolution=f'{w}x{h}',
                q={k:float(v[j]) for k,v in q.items()},wrong={k:float(v[j]) for k,v in wrong.items()},
                sources={n:float(v[j]) for n,v in zip(names,sources)},
                families={n:float(v[j]) for n,v in zip(family_names,families)}))
        # Scalar scorer IoU gives exact official tie/threshold behavior.
        mm=np.array([[iou(b.xyxy,g.xyxy) for g in gt[s]] for b in final]).reshape(len(final),len(gt[s]))
        pc=np.array([b.category for b in final]); same=mm*(pc[:,None]==cc[None,:]); other=mm*(pc[:,None]!=cc[None,:])
        for t in TS:
            assignment=greedy(same,t)
            for j,b in enumerate(final):
                sq=float(same[j].max()) if len(cc) else 0.; oq=float(other[j].max()) if len(cc) else 0.
                if assignment[j]>=0: error='TP'
                elif sq>=t: error='duplicate'
                elif oq>=t: error='classification'
                elif sq>=.1: error='localization'
                elif oq>=.1: error='class_and_localization'
                else: error='background'
                g=int(other[j].argmax()) if len(cc) else -1
                detections[str(t)].append(dict(stem=s,rank=j,**{'class':b.category},score=b.confidence,
                    error=error,gt_class=M.CLASSES[cc[g]] if g>=0 else None))
        if (ii+1)%100==0: print(f'{ii+1}/600 exact replay and census',flush=True)
    del d['banks'],local,raw,x,heads
    gc.collect()
    summary=summarize(objects,dict(stage_rows),names,family_names,detections,lineage)
    for t in TS:
        pc=summary['detection_errors'][str(t)]['per_class_AP_reconstructed']
        for c in M.CLASSES:
            assert abs(pc[c]-receipt['metrics']['per_class'][c]['by_iou'][f'{t:.2f}'])<1e-12
    summary['new_source_nms']=dict(raw_extra)
    summary['reference_metrics']=receipt['metrics']
    summary['definitions']={
        'coverage':'per-GT maximum same-class IoU, reuse allowed; NOT recall or AP',
        'partition':'backward hierarchical final-miss attribution; exclusive descriptive categories, not isolated causal AP',
        'error_priority':'TP, duplicate, high-IoU wrong class, same-class localization (>=.1), joint class/localization (>=.1), background',
        'cluster_pairs':'actual (cluster,GT) pairs, may repeat GT; not unique rescued targets',
        'input':'exact 19 post-NMS streams, W already full+four-window merged, no top100 per parent',
        'raw_limit':'R6/R7/X pre-NMS separately counted; no claim to observe pre-NMS YOLO/all detector queries',
        'size':'original pixel area; input_short_side uses square1024 geometric proxy, not all stream transforms'}
    out.mkdir(parents=True,exist_ok=False)
    R.save(out/'summary.json',summary)
    # Large derived per-object/per-detection records remain in ignored runs.
    import gzip
    for name,value in [('objects',objects),('detections',detections)]:
        (out/(name+'.json.gz')).write_bytes(gzip.compress(json.dumps(value).encode(),mtime=0))
    R.save(out/'execution.json',dict(exit_code=0,started_utc=START,seconds=time.monotonic()-started,
        platform=sys.platform,python=sys.version,priority=str(PROC.nice()),
        peak_working_set=PROC.memory_info().peak_wset,threads=threadpool_info(),workers=0,
        cuda_visible=os.environ['CUDA_VISIBLE_DEVICES'],torch_imported='torch' in sys.modules,
        full_replay_images=600,OOF_replay_images=600,AP_parity_classes_thresholds=48,
        head_fits=0,source_sha256=P.sha(__file__),verified_sha256=pins,
        parent_assets=d['sources'],h600=d['index']['h600'],witnesses=witness_records,
        source_names=names,weights=weights,reference_prediction_sha256=receipt['prediction_sha256'],
        output_hashes={p.name:P.sha(p) for p in out.iterdir() if p.is_file()}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    PROC.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    START=datetime.now(timezone.utc).isoformat()
    with threadpool_limits(limits=2):
        assert all(x['num_threads']<=2 for x in threadpool_info())
        run(args.output)
