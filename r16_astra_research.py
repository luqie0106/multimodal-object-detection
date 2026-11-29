"""R16 Astra: independent source-constrained association, CPU-only H600 study.

ALFA-inspired complete linkage is reimplemented from the paper's equations.
No ALFA repository code, model weights, or external training data are used.
"""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
if os.name == 'nt':
    import ctypes
    from ctypes import wintypes
    ctypes.windll.kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    assert ctypes.windll.kernel32.SetPriorityClass(wintypes.HANDLE(-1), 0x4000)

import argparse
from collections import defaultdict
import gc
import importlib.metadata
import pickle
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path.cwd()))
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from scipy.optimize import linear_sum_assignment
import r14_astra_research as old
import r15_score as protocol
from r15_astra_research import process_resources
from e05_competition_eval import Box, CLASSES, valid_box
from postproc_eval import fuse, submit
from r9_cpu.util import arr, iou_matrix, same_class_iou
from bt1ab_candidate_eval import maximum_matched_count

OUT = Path('runs/val/mmd-r16-astra')
CONFIG = Path('mmd_r16_astra_frozen.json')
KEYS = list(protocol.KEYS)
TS = [.5, .75, .9, .95]


def save(name, obj):
    old.save(OUT / name, obj)


def record(name, d, predictions, config):
    path = OUT / 'predictions' / (name + '.json.gz')
    assert not path.exists(), 'Preserve completed experiment: ' + name
    score = protocol.score_metrics(old, d['truth'], predictions)
    old.cache(path, predictions)
    entry = {'id': name, 'config': config, 'metrics': score,
             'delta_v09_pp': {k: 100*(score[k]-protocol.V09_METRICS[k]) for k in KEYS},
             'prediction_path': str(path), 'prediction_sha256': old.sha(path), 'exit_code': 0}
    save('scores/'+name+'.json', entry)
    ledger = old.read(OUT/'ledger.json') if (OUT/'ledger.json').exists() else {}
    assert name not in ledger
    ledger[name] = entry
    save('ledger.json', ledger)
    print(name, entry['delta_v09_pp'], flush=True)
    return score


def load_predictions(name):
    return old.unpack(old.read(OUT/'predictions'/f'{name}.json.gz'))


def build_cache(d):
    """One shared JSON at a time; raw float64 arrays, no full-data Box bank."""
    assets = [a for a in d['index']['train1400_assets'] if a['id'].startswith('F1/')
              or a['id'] in ['RT1400-1024', 'DEIM-Native-Final', 'RF-native-Final']]
    # Explicit canonical order, irrespective of order of RF in the public index.
    assets = [a for a in assets if a['id'].startswith('F1/')] + [
        next(a for a in assets if a['id'] == n)
        for n in ['RT1400-1024', 'DEIM-Native-Final', 'RF-native-Final']]
    weights = [a['f1_weight']*3.5/11 if a['id'].startswith('F1/') else w
               for a,w in zip(assets, [0]*12+[2,2,4])]
    grouped = defaultdict(list)
    for j,a in enumerate(assets):
        assert a['training_images'] == 1400 and not a['h600_training_overlap']
        grouped[a['candidate']['path']].append((j,a))
    pieces = {s: [] for s in d['stems']}
    for path, aa in grouped.items():
        old.verify(aa[0][1]['candidate'])
        raw = old.read(path)
        for j,a in aa:
            bank = raw
            for k in (a.get('json_selector') or '').split('.'):
                if k:
                    bank = bank[k]
            assert set(bank) == set(d['stems'])
            for s in d['stems']:
                r = np.asarray(bank[s], dtype=np.float64).reshape(-1,6)
                pieces[s].append((j, np.column_stack((r, np.full(len(r),j)))))
        del raw,bank
        gc.collect()
    arrays = {s: np.concatenate([a for _,a in sorted(pieces[s])]) for s in d['stems']}
    np.savez(OUT/'cache/raw.npz', **arrays)
    save('cache/sources.json', {'assets': assets, 'weights': weights,
                              'columns': ['class','cx','cy','w','h','confidence','source'],
                              'rows': sum(len(a) for a in arrays.values())})
    return arrays, weights


def per_source(raw, pre_nms):
    streams = []
    for j in range(15):
        rows = [Box(int(r[0]),tuple(r[1:5]),float(r[5])) for r in raw[raw[:,6] == j]]
        streams.append(old.nms(rows,.7) if pre_nms and j >= 12 else rows)
    return streams


def baseline():
    d = old.load(members=False)
    assert not (OUT/'cache/raw.npz').exists()
    (OUT/'cache').mkdir(parents=True,exist_ok=True)
    raw,weights = build_cache(d)
    result = {s: submit(fuse(per_source(raw[s],True),.75,weights),0) for s in d['stems']}
    expected,reference = protocol.frozen_reference(d['stems'])
    sc = record('V09',d,result,protocol.V09_CONFIG)
    protocol.check_reproduction(result,expected,sc)
    save('reproduction.json', {'passed': True, 'box_parity': True, 'reference': reference,
         'metrics': sc, 'versions': {p: importlib.metadata.version(p)
         for p in ['numpy','scipy','ensemble-boxes']}})


def prepared(raw, weights, pre_nms):
    """Match historical clipping/filter contract, retaining source and raw IDs."""
    # NMS on original xywh geometry, as in frozen production, before clipping.
    kept = []
    for j in range(15):
        ids = np.flatnonzero(raw[:,6] == j)
        if pre_nms and j >= 12:
            for c in sorted(set(raw[ids,0].astype(int))):
                ci = ids[raw[ids,0] == c]
                ci = ci[np.argsort(-raw[ci,5],kind='stable')]
                xx = raw[ci,1:5].copy()
                xx[:,:2] -= xx[:,2:]/2
                xx[:,2:] += xx[:,:2]
                ov = iou_matrix(xx,xx)
                alive = np.ones(len(ci),bool)
                for k in range(len(ci)):
                    if alive[k]:
                        kept.append(ci[k])
                        alive[k+1:] &= ov[k,k+1:] <= .7
        else:
            kept.extend(ids)
    ids = np.asarray(kept,int)
    a = raw[ids]
    xy = a[:,1:5].copy()
    xy[:,:2] -= xy[:,2:]/2
    xy[:,2:] += xy[:,:2]
    xy = np.clip(xy,0,1)
    valid = (a[:,5] >= .001) & ((xy[:,2:]-xy[:,:2]).min(1)>0)
    # class, score*weight, weight, source, xyxy, raw ID
    w = np.asarray(weights)[a[:,6].astype(int)]
    return np.column_stack((a[:,0],a[:,5]*w,w,a[:,6],xy,ids))[valid]


def complete_clusters(a, threshold):
    if len(a) <= 1:
        return [np.arange(len(a))] if len(a) else []
    dist = 1-iou_matrix(a[:,4:8],a[:,4:8])
    dist[a[:,3,None] == a[None,:,3]] = 1
    np.fill_diagonal(dist,0)
    tree = linkage(squareform(dist,checks=False),method='complete')
    labels = fcluster(tree,t=1-threshold,criterion='distance')
    groups = [np.flatnonzero(labels == k) for k in np.unique(labels)]
    assert all(len(set(a[g,3])) == len(g) for g in groups)
    return groups


def hungarian_clusters(a, threshold, weights):
    """Global assignment for each source, with unmatched dummies; no WBF seed."""
    groups = []
    for source in sorted(range(15),key=lambda j:(-weights[j],j)):
        ids = np.flatnonzero(a[:,3] == source)
        if not len(ids):
            continue
        if not groups:
            groups = [[int(i)] for i in ids]
            continue
        means = np.asarray([np.average(a[g,4:8],axis=0,weights=a[g,1]) for g in groups])
        ov = iou_matrix(a[ids,4:8],means)
        costs = np.zeros((len(ids),len(groups)+len(ids)))
        costs[:,:len(groups)] = np.where(ov >= threshold,ov,-1)
        rr,cc = linear_sum_assignment(costs,maximize=True)
        used = set()
        for r,c in zip(rr,cc):
            if c < len(groups) and costs[r,c] > 0:
                groups[c].append(int(ids[r]))
                used.add(int(ids[r]))
        groups.extend([[int(i)] for i in ids if int(i) not in used])
    return [np.asarray(g,int) for g in groups]


def make_box(c, xy, score):
    x1,y1,x2,y2 = xy
    return Box(int(c),(float((x1+x2)/2),float((y1+y2)/2),float(x2-x1),float(y2-y1)),float(min(score,1)))


def associated(a, weights, cfg):
    rows, provenance = [], []
    for c in sorted(set(a[:,0].astype(int))):
        sub = a[a[:,0] == c]
        groups = (complete_clusters(sub,cfg['threshold']) if cfg['association'] == 'complete'
                  else hungarian_clusters(sub,cfg['threshold'],weights))
        for g in groups:
            r = sub[g]
            assert len(set(r[:,3])) == len(g)
            b = make_box(c,np.average(r[:,4:8],axis=0,weights=r[:,1]),r[:,1].sum()/sum(weights))
            rows.append(b)
            provenance.append(r[:,8].astype(int).tolist())
    indices = sorted(range(len(rows)),key=lambda i:-rows[i].confidence)
    return [rows[i] for i in indices], [provenance[i] for i in indices]


def coverage(gt, rows):
    m = same_class_iou(gt,rows)
    return [maximum_matched_count([list(np.flatnonzero(v >= t)) for v in m.T]) for t in TS]


def experiment():
    cfg = old.read(CONFIG)
    save('frozen_config.json',cfg)
    d = old.load(members=False)
    sources = old.read(OUT/'cache/sources.json')
    weights = sources['weights']
    cache = np.load(OUT/'cache/raw.npz')
    predictions = {n: {} for n in cfg['cases']}
    diagnostic = {n: {'pre_post_nms_matches': np.zeros(4,int), 'post_nms_pre_submit_matches': np.zeros(4,int),
                     'final_matches': np.zeros(4,int),'pre_post_rows': 0,'post_rows': 0,'final_rows': 0}
                  for n in cfg['cases']}
    trace = {n: {} for n in cfg['cases'] if n != 'CL75_no_post'}
    for ii,s in enumerate(d['stems']):
        a = {flag: prepared(cache[s],weights,flag) for flag in [True,False]}
        computed = {}
        for name,case in cfg['cases'].items():
            key = (case['association'],case['threshold'],case['pre_nms'])
            if key not in computed:
                computed[key] = associated(a[case['pre_nms']],weights,case)
            rows,provenance = computed[key]
            post = old.nms(rows,case['post_nms']) if case['post_nms'] is not None else rows
            final = submit(post,0)
            predictions[name][s] = final
            diag = diagnostic[name]
            diag['pre_post_nms_matches'] += coverage(d['truth'][s],rows)
            diag['post_nms_pre_submit_matches'] += coverage(d['truth'][s],post)
            diag['final_matches'] += coverage(d['truth'][s],final)
            diag['pre_post_rows'] += len(rows)
            diag['post_rows'] += len(post)
            diag['final_rows'] += len(final)
            if name in trace:
                # Top200 before suppression, plus every submitted row for replay.
                selected = set(final)
                trace[name][s] = [(b,ids) for k,(b,ids) in enumerate(zip(rows,provenance))
                                 if k<200 or b in selected]
        if ii%100 == 0:
            print('architecture images',ii,flush=True)
    for name in cfg['cases']:
        record(name,d,predictions[name],cfg['cases'][name])
    save('architecture_diagnostics.json',{'thresholds': TS,'cases': diagnostic,
         'note': 'Cross-stage counts differ: not a causal attribution to coordinate averaging.'})
    with (OUT/'cache/association_trace.pkl').open('wb') as f:
        pickle.dump(trace,f,protocol=4)


def verify():
    from threadpoolctl import threadpool_info
    ledger = old.read(OUT/'ledger.json')
    d = old.load(members=False)
    checks = {}
    for name,entry in ledger.items():
        assert old.sha(entry['prediction_path']) == entry['prediction_sha256']
        bank = load_predictions(name)
        assert set(bank) == set(d['stems'])
        assert all(len(rows)<=100 and rows==submit(rows,0) for rows in bank.values())
        assert all(valid_box(b) for rows in bank.values() for b in rows)
        checks[name] = {'sha_verified': True,'images': len(bank),'rows': sum(map(len,bank.values()))}
    save('verification.json',{'checks': checks,'threadpools': threadpool_info(),
                             'config_sha256': old.sha(CONFIG)})


def statistics():
    from r4b_evaluate import rank_diagnostics, scene_resamples
    from r9_validate_cpu import weighted_metrics
    from random import Random
    d = old.load(members=False)
    ledger = old.read(OUT/'ledger.json')
    # The two primary architectures receive statistics even if negative;
    # any positive ablation is also included, with selection bias disclosed.
    mandatory = ['V09','CL75','CL50','CL75_no_post','HUNG50']
    names = mandatory + [n for n,e in ledger.items()
        if n not in mandatory and e['delta_v09_pp']['mAP50-95']>0]
    scene = old.read(d['index']['h600']['scene_groups']['path'])['scene_groups']
    blocks = defaultdict(list)
    for i,s in enumerate(d['stems']):
        blocks[scene[s]].append(i)
    order = sorted(blocks)
    samples = scene_resamples([blocks[g] for g in order],600,300)
    identity = np.ones(600,int)
    largest = sorted(order,key=lambda g:-len(blocks[g]))[:8]
    omissions = []
    for g in largest:
        w = identity.copy()
        w[blocks[g]] = 0
        omissions.append(w)
    fold_order = order.copy()
    Random(1501).shuffle(fold_order)
    fold_order.sort(key=lambda g:-len(blocks[g]))
    fold_ids = [[] for _ in range(5)]
    for g in fold_order:
        fold_ids[min(range(5),key=lambda j:len(fold_ids[j]))].extend(blocks[g])
    novel = set(old.read(d['index']['h600']['scene_slices']['path'])['novel'])
    slices = {'novel':[s for s in d['stems'] if s in novel],
              'shared':[s for s in d['stems'] if s not in novel]}
    slices.update({f'fold{f}':[d['stems'][i] for i in ids] for f,ids in enumerate(fold_ids)})
    tables,summary = {},{}
    for n in names:
        bank = load_predictions(n)
        rank,counts,sizes = rank_diagnostics(d['truth'],bank,d['dims'])
        table = weighted_metrics(rank,counts,[identity,*samples,*omissions])
        assert max(abs(table[0,i]-ledger[n]['metrics'][k]) for i,k in enumerate(KEYS))<1e-12
        tables[n] = table
        summary[n] = {'size_diagnostic':sizes,'slices':{}}
        for label,ss in slices.items():
            summary[n]['slices'][label] = protocol.score_metrics(old,
                {s:d['truth'][s] for s in ss},{s:bank[s] for s in ss})
    pairs = {}
    for n in names[1:]:
        delta = 100*(tables[n]-tables['V09'])
        pairs[n] = {'point_delta_pp':dict(zip(KEYS,delta[0])),
            'bootstrap':{k:{'ci95_pp':np.quantile(delta[1:301,i],[.025,.975]),
                'positive_fraction':float((delta[1:301,i]>0).mean())} for i,k in enumerate(KEYS)},
            'largest_scene_omissions':{g:dict(zip(KEYS,delta[301+j])) for j,g in enumerate(largest)}}
    save('statistics.json',{'scene_groups':len(blocks),'repeats':300,'seed':20261124,
        'summaries':summary,'pairs':pairs,'fold_by_stem':{d['stems'][i]:f for f,ids in enumerate(fold_ids) for i in ids},
        'bootstrap_absent_class_draws':{c:sum(int((counts@w)[i]==0) for w in samples) for i,c in enumerate(CLASSES)},
        'limits':'Fixed-architecture scene slices, not learned OOF. Historical H600 selection remains. Positive ablations selected for statistical follow-up, not corrected for multiplicity.'})


def diagnose():
    """Same output-budget geometry and association checks, never deployment features."""
    d = old.load(members=False)
    weights = old.read(OUT/'cache/sources.json')['weights']
    cache = np.load(OUT/'cache/raw.npz')
    with (OUT/'cache/association_trace.pkl').open('rb') as f:
        traces = pickle.load(f)
    result = {}
    scenes = old.read(d['index']['h600']['scene_groups']['path'])['scene_groups']
    base = load_predictions('V09')
    # Reuse the completed R15 tracer artifact; no rerun of its failed methods.
    r15trace = Path('runs/val/mmd-r15-sonnet/v09_clusters_top300.pkl')
    with r15trace.open('rb') as f:
        previous = pickle.load(f)
    baseline_census = defaultdict(int)
    baseline_counts = {k:np.zeros(4,int) for k in ['V09','same_count_max_score_member','same_count_GT_oracle_member']}
    wbf_post = {}
    for s in d['stems']:
        p = previous[s]
        reconstructed = [make_box(c,x,q) for c,x,q in zip(p['label'],p['box'],p['conf'])]
        assert submit(reconstructed,0) == base[s]
        wbf_post[s] = submit(old.nms(reconstructed,.7),0)
        # This bounded saved pool is sufficient only if final top100 is filled.
        assert len(wbf_post[s]) == 100
        submitted = set(base[s])
        high,oracle = [],[]
        identity_counts = defaultdict(int)
        for b,members in zip(reconstructed,p['members']):
            if b not in submitted:
                continue
            m = same_class_iou(d['truth'][s],[make_box(r[0],r[4:8],b.confidence) for r in members])
            member_boxes = [make_box(r[0],r[4:8],b.confidence) for r in members]
            high.append(member_boxes[int(members[:,1].argmax())])
            oracle.append(member_boxes[int(m.max(1).argmax())])
            anchor_iou = same_class_iou(d['truth'][s],[b])[0]
            if anchor_iou.max()>=.5:
                identity_counts[int(anchor_iou.argmax())] += 1
            labels = {int(row.argmax()) for row in m if row.max()>=.5}
            baseline_census['submitted_clusters'] += 1
            baseline_census['multi_member_clusters'] += int(len(members)>1)
            baseline_census['members'] += len(members)
            baseline_census['repeated_source_clusters'] += int(len(set(members[:,3]))<len(members))
            baseline_census['mixed_nearest_GT_clusters_at50'] += int(len(labels)>1)
            baseline_census['GT_associated_clusters_at50'] += int(bool(labels))
        baseline_census['duplicate_nearest_GT_outputs_at50'] += sum(max(0,v-1) for v in identity_counts.values())
        for key,rows in [('V09',base[s]),('same_count_max_score_member',high),('same_count_GT_oracle_member',oracle)]:
            baseline_counts[key] += coverage(d['truth'][s],rows)
    for name in ['CL75','CL75_raw','HUNG50','HUNG50_raw']:
        final = load_predictions(name)
        counts = {k:np.zeros(4,int) for k in ['V09','architecture','same_count_max_score_member','same_count_GT_oracle_member']}
        census = defaultdict(int)
        changes = []
        for s in d['stems']:
            lookup = {b:ids for b,ids in traces[name][s]}
            all_a = prepared(cache[s],weights,False)
            by_id = {int(r[8]):r for r in all_a}
            high,oracle = [],[]
            gt = d['truth'][s]
            identity_counts = defaultdict(int)
            for b in final[s]:
                members = np.asarray([by_id[i] for i in lookup[b]])
                members_boxes = [make_box(r[0],r[4:8],b.confidence) for r in members]
                best_conf = int(members[:,1].argmax())
                high.append(members_boxes[best_conf])
                m = same_class_iou(gt,members_boxes)
                qualities = m.max(1) if len(gt) else np.zeros(len(members))
                oracle.append(members_boxes[int(qualities.argmax())])
                census['submitted_clusters'] += 1
                census['multi_member_clusters'] += int(len(members)>1)
                census['members'] += len(members)
                census['repeated_source_clusters'] += int(len(set(members[:,3]))<len(members))
                labels = {int(row.argmax()) for row in m if row.max()>=.5}
                census['mixed_nearest_GT_clusters_at50'] += int(len(labels)>1)
                census['GT_associated_clusters_at50'] += int(bool(labels))
                anchor_iou = same_class_iou(gt,[b])[0]
                if anchor_iou.max()>=.5:
                    identity_counts[int(anchor_iou.argmax())] += 1
            census['duplicate_nearest_GT_outputs_at50'] += sum(max(0,v-1) for v in identity_counts.values())
            for key,rows in [('V09',base[s]),('architecture',final[s]),
                             ('same_count_max_score_member',high),('same_count_GT_oracle_member',oracle)]:
                counts[key] += coverage(gt,rows)
            v = np.asarray(coverage(gt,final[s]))-coverage(gt,base[s])
            changes.append({'stem':s,'scene':scenes[s],'delta_matches':v})
        result[name] = {'same_budget_counts':counts,'census':dict(census),
            'largest_strict_losses':sorted(changes,key=lambda x:int(x['delta_matches'][2]))[:20],
            'largest_strict_gains':sorted(changes,key=lambda x:-int(x['delta_matches'][2]))[:20]}
    save('mechanism_diagnostics.json',{'thresholds':TS,'cases':result,'V09_census':dict(baseline_census),
        'V09_same_budget_counts':baseline_counts,
        'R15_trace':{'path':str(r15trace),'sha256':old.sha(r15trace),'V09_exact_parity':True},
        'limits':'Same 100-box budget and same architecture classes/scores for member counterfactuals. GT oracle selects max local same-class IoU, not AP optimum or a formal upper bound. Mixed-nearest-GT count is a proxy, not verified identity error.'})
    record('V09_post_nms70',d,wbf_post,{'mechanism_control':'WBF unchanged, final class NMS .70',
        'candidate_pool':'existing R15 top300 clusters; all images fill final top100',
        'purpose':'attribute any association gains separately from extra final deduplication; no threshold search'})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('phase',choices=['baseline','experiment','diagnose','statistics','verify'])
    args = ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    from threadpoolctl import threadpool_info
    pools = threadpool_info()
    assert all(p['num_threads']==1 for p in pools), pools
    priority = None
    if os.name == 'nt':
        ctypes.windll.kernel32.GetPriorityClass.argtypes = [wintypes.HANDLE]
        priority = ctypes.windll.kernel32.GetPriorityClass(wintypes.HANDLE(-1))
        assert priority == 0x4000
    save('runtime/'+args.phase+'.json',{'threadpools':pools,'priority_class':priority,
        'source_sha256':old.sha(__file__),'config_sha256':old.sha(CONFIG),
        'fitting':False,'cuda_visible_devices':os.environ['CUDA_VISIBLE_DEVICES']})
    t,cpu = time.monotonic(),time.process_time()
    globals()[args.phase]()
    save('resources/'+args.phase+'.json',{'wall_seconds': time.monotonic()-t,
         'cpu_seconds': time.process_time()-cpu,'pid': os.getpid(),'numerical_threads': 1,
         'CUDA_VISIBLE_DEVICES': os.environ['CUDA_VISIBLE_DEVICES'],'exit_code': 0,**process_resources()})


if __name__ == '__main__':
    main()
