"""Conditional C3 evidence, reusing sealed clusters; Windows CPU only.

No predictor fitting, fusion, AP scoring, GT-based candidate selection, or Test I/O.
GT is used only to evaluate already specified observable conditions.
"""
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
if os.name != 'nt':
    raise RuntimeError('Numerical execution is Windows CPU only')
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import time
import numpy as np
import psutil
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import r15_score as P
import r38_r39_evaluate as E
from e05_competition_eval import Box
from r9_cpu.d2_rt_duplicates_lib import nms
from r9_cpu.util import iou_matrix, same_class_iou, novel_set
from research.r38_round8.increment import assets, resource, STUDY, R38

PROTOCOL = Path('research/r42/protocol.json')
TS = (.5, .75, .9, .95)
TEN = np.arange(50, 100, 5) / 100


def load(rec, stems):
    raw = P.read(rec['path'])
    for key in rec.get('selector', '').split('.'):
        if key:
            raw = raw[key]
    rows = E.unpack({s: raw[s] for s in stems})
    if rec.get('nms') is not None:
        rows = {s: nms(r, rec['nms']) for s, r in rows.items()}
    return rows


def max_same(rows, other):
    return same_class_iou(other, rows).max(1) if other else np.zeros(len(rows))


def support(rows, families):
    return np.column_stack([max_same(rows, [r for r in f if r.confidence >= .05]) for f in families])


def box(raw):
    return Box(int(raw[0]), tuple(raw[1:5]), float(raw[5]))


def member_box(row):
    x1, y1, x2, y2 = row[4:]
    return Box(int(row[0]), ((x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1), float(row[1]/row[2]))


def worker(task):
    shard, stems, truth, dims, meta, out, protocol = task
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    with threadpool_limits(limits=1):
        start = time.monotonic()
        records = E.baseline_streams(P.read('mmd_r38_r39_v16.json'))
        banks = [load(r, stems) for r in records]
        assert [r['name'] for r in records][-4:] == ['FullLocal-A', 'R6', 'R7', 'XFinal']
        desc = P.read('research/round8/box_inputs.json')
        extra = {r['name']: load({**r, 'nms': .7}, stems) for r in desc['banks'] if r['name'] in ('Best', 'Full')}
        c3 = load({'path': str(R38/'endpoint/candidates.json.gz'), 'nms': .7}, stems)
        baseline = {b: load({'path': str(STUDY/f'best-{b}-add4.json.gz')}, stems) for b in ('V16', 'V20')}
        joint = Path(protocol['joint']['path'])
        clusters = defaultdict(list)
        with gzip.open(joint/f'shard-{shard}/clusters.jsonl.gz', 'rt', encoding='utf-8') as f:
            for line in f:
                r = json.loads(line)
                if r['case'] in protocol['cases'] and 'C3' in r['new_families']:
                    clusters[r['stem']].append(r)
        candidate_rows, cluster_rows = [], []
        for s in stems:
            gt = truth[s]
            per = [b[s] for b in banks]
            families = [sum(per[:12], []), per[12], per[13], per[14], per[15], per[16]+per[17]+extra['Best'][s]]
            rows = [r for r in c3[s] if r.confidence > .001]
            cs = support(rows, families)
            xq = max_same(rows, per[18])
            fullq = max_same(rows, extra['Full'][s])
            g = same_class_iou(gt, rows)
            q = g.max(1) if len(gt) else np.zeros(len(rows))
            gm = iou_matrix(np.array([r.xyxy for r in rows]).reshape(-1, 4), np.array([r.xyxy for r in gt]).reshape(-1, 4))
            other = gm * (np.array([r.category for r in rows])[:, None] != np.array([r.category for r in gt])[None, :])
            wrongq = other.max(1) if len(gt) else np.zeros(len(rows))
            baseq = {b: max_same(rows, baseline[b][s]) for b in baseline}
            w, h = dims[s]
            for i, r in enumerate(rows):
                candidate_rows.append(dict(stem=s, **meta[s], row=i, category=r.category, score=r.confidence,
                    area=r.xywh[2]*w*r.xywh[3]*h, x_agree=float(xq[i]), full_agree=float(fullq[i]),
                    support=int((cs[i]>=.75).sum()), support_mean=float(cs[i].mean()), q=float(q[i]), wrongq=float(wrongq[i]),
                    gt=int(g[i].argmax()) if len(gt) and q[i]>.0 else -1,
                    base_agree_V16=float(baseq['V16'][i]), base_agree_V20=float(baseq['V20'][i])))
            # Saved cluster population is GT-relevant by the earlier storage contract.
            # It is not used to estimate unconditional candidate precision/FP rates.
            cr = clusters[s]
            chosen, fused = [], []
            for r in cr:
                z = np.asarray(r['members'])
                ii = np.flatnonzero(z[:, 3] == r['source_names'].index('C3'))
                k = ii[np.argmax(z[ii, 1]/z[ii, 2])]
                chosen.append(member_box(z[k])); fused.append(box(r['fused']))
            if not cr:
                continue
            sc, sf = support(chosen, families), support(fused, families)
            fqmat, cqmat = same_class_iou(gt, fused), same_class_iou(gt, chosen)
            for i, r in enumerate(cr):
                z = np.asarray(r['members']); names = r['source_names']
                f, c = fused[i], chosen[i]
                target = int(fqmat[i].argmax())
                fq, cq = float(fqmat[i, target]), float(cqmat[i, target])
                for hit in r['gt_hits']:
                    assert abs(fqmat[i,hit['j']]-hit['fused'])<1e-12, ('cached geometry parity',s,r['cluster'])
                src = z[:, 3].astype(int)
                mass = z[:, 1].sum()
                family_ids = [names.index(p) for p in ('XFinal', 'Full', 'C3') if p in names]
                rr = dict(case=r['case'], stem=s, **meta[s], cluster=r['cluster'], category=c.category,
                    score=c.confidence, fused_score=f.confidence, area=c.xywh[2]*w*c.xywh[3]*h,
                    x_agree=float(max_same([c], per[18])[0]), support=int((sc[i]>=.75).sum()),
                    support_margin=float(sc[i].mean()-sf[i].mean()), q=cq, fused_q=fq, gt=target,
                    final=r['final100'], pre200=r['pre200'], members=len(z),
                    x_family_mass=float(z[np.isin(src,family_ids),1].sum()/mass),
                    c3_mass=float(z[src==names.index('C3'),1].sum()/mass),
                    same_family_sources=sum(int(k in src) for k in family_ids),
                    multi_gt=int((fqmat[i]>=.5).sum())>1)
                for p in ('XFinal', 'Full'):
                    ix = np.flatnonzero(src==names.index(p)) if p in names else []
                    if len(ix):
                        k = ix[np.argmax(z[ix,1]/z[ix,2])]
                        rr[p+'_q'] = float(same_class_iou(gt,[member_box(z[k])])[0,target])
                cluster_rows.append(rr)
        dest = Path(out)/f'shard-{shard}'
        dest.mkdir()
        for name, rows in [('candidates',candidate_rows),('clusters',cluster_rows)]:
            with gzip.open(dest/(name+'.jsonl.gz'), 'wt', encoding='utf-8', compresslevel=3) as f:
                for r in rows:
                    f.write(json.dumps(r,allow_nan=False)+'\n')
        P.write(dest/'receipt.json',dict(stems=stems,candidates=len(candidate_rows),clusters=len(cluster_rows),
            seconds=time.monotonic()-start,resource=resource(),exit_code=0))
        return str(dest)


def changes(a, b):
    return {str(t): dict(gained=int(((a<t)&(b>=t)).sum()), lost=int(((a>=t)&(b<t)).sum())) for t in TS}


def geometry(rows):
    rows = [r for r in rows if r['fused_q']>=.5]
    if not rows:
        return dict(n=0)
    a, b = np.array([r['fused_q'] for r in rows]), np.array([r['q'] for r in rows])
    delta = b-a
    utility = ((b[:,None]>=TEN).mean(1)-(a[:,None]>=TEN).mean(1))
    return dict(n=len(rows), scenes=len({r['scene'] for r in rows}), images=len({r['stem'] for r in rows}),
        mean_delta_iou=float(delta.mean()), mean_delta_ten_threshold_utility=float(utility.mean()),
        better_001=int((delta>.01).sum()), worse_001=int((delta<-.01).sum()),
        threshold_changes=changes(a,b),
        original_ge90=int((a>=.9).sum()), original_ge90_damaged=int(((a>=.9)&(b<a-.01)).sum()))


def coord_summary(rows):
    return dict(all=geometry(rows), folds={str(i):geometry([r for r in rows if r['fold']==i]) for i in range(5)},
        slices={k:geometry([r for r in rows if r['scene_slice']==k]) for k in ('novel','shared')})


def candidate_summary(rows, base):
    if not rows:
        return dict(n=0)
    q=np.array([r['q'] for r in rows]); other=np.array([r['wrongq'] for r in rows])
    return dict(n=len(rows), scenes=len({r['scene'] for r in rows}), images=len({r['stem'] for r in rows}),
        coverage_rows={str(t):int((q>=t).sum()) for t in TS},
        distinct_gt={str(t):len({(r['stem'],r['gt']) for r in rows if r['q']>=t}) for t in TS},
        classification_ge50=int(((q<.5)&(other>=.5)).sum()), low_same_and_other=int(((q<.1)&(other<.1)).sum()),
        existing_final_agreement_ge50=sum(r['base_agree_'+base]>=.5 for r in rows))


def partitions(rows, coordinate=False):
    groups = {'all': rows}
    for field,edges in [('score',[.001,.05,.3,1.000001]),('area',[0,1024,9216,1e20]),('x_agree',[0,.5,.75,.9,1.000001])]:
        for lo,hi in zip(edges,edges[1:]):
            groups[f'{field}_{lo}_{hi}']=[r for r in rows if lo<=r[field]<hi]
    for lo,hi in [(0,1),(1,2),(2,7)]:
        groups[f'support_{lo}_{hi}']=[r for r in rows if lo<=r['support']<hi]
    if coordinate:
        for name,fn in [('prefer_C3',lambda v:v>=.05),('neutral',lambda v:-.05<v<.05),('prefer_fused',lambda v:v<=-.05)]:
            groups[name]=[r for r in rows if fn(r['support_margin'])]
        groups['coordinate_condition']=[r for r in rows if r['score']>=.3 and r['support']>=2 and r['support_margin']>=.05]
    return groups


def main(out):
    start=time.monotonic()
    protocol=P.read(PROTOCOL)
    out.mkdir(parents=True,exist_ok=False)
    joint=Path(protocol['joint']['path']); inc=Path(protocol['increment']['path'])
    assert P.sha(joint/'report.json')==protocol['joint']['report_sha256']
    assert P.sha(inc/'report.json')==protocol['increment']['report_sha256']
    jr, ir=P.read(joint/'report.json'), P.read(inc/'report.json')
    for folder,report,names in [(joint,jr,['stages.npz',*(f'shard-{i}/clusters.jsonl.gz' for i in range(4)),*(f'shard-{i}/summary.json' for i in range(4))]),(inc,ir,['aligned_gt.npz'])]:
        artifact_index={k.replace('\\','/'):v for k,v in report['artifacts'].items()}
        for name in names:
            assert P.sha(folder/name)==artifact_index[name]['sha256'],name
    objects,truth,dims,old,pins=assets()
    spec=P.read('mmd_r38_r39_v16.json')
    checked=E.check_assets(Path('.'),spec)
    desc=P.read('research/round8/box_inputs.json')
    for r in desc['banks']:
        if r['name'] in ('Best','Full'):
            E.checked(Path('.'),r)
    adm=P.read(inc/'admission.json')
    assert P.sha(R38/'endpoint/candidates.json.gz')==adm['export']['candidate_sha256']
    study=P.read(STUDY/'report.json')
    for b in ('V16','V20'):
        name=f'best-{b}-add4'
        assert P.sha(STUDY/(name+'.json.gz'))==study['results'][name]['prediction_sha256']
    folds=P.read(spec['folds']['path'])['folds']
    meta={r['stem']:dict(fold=i,scene=r['scene']) for i,f in enumerate(folds) for r in f}
    for r in objects:
        meta[r['stem']]['scene_slice']=r['scene_slice']
    # Empty-GT images retain fold/scene metadata and remain in unconditional audit.
    novel_images=novel_set()
    for s in meta:
        meta[s].setdefault('scene_slice','novel' if s in novel_images else 'shared')
    assert set(meta)==set(truth)
    tasks=[]
    for i in range(4):
        stems=P.read(joint/f'shard-{i}/summary.json')['stems']
        tasks.append((i,stems,{s:truth[s] for s in stems},dims,meta,str(out),protocol))
    with ProcessPoolExecutor(max_workers=4) as pool:
        shards=list(pool.map(worker,tasks))
    allrows={name:[] for name in ('candidates','clusters')}
    resources=[]
    for folder in map(Path,shards):
        resources.append(P.read(folder/'receipt.json'))
        for name in allrows:
            with gzip.open(folder/(name+'.jsonl.gz'),'rt',encoding='utf-8') as f:
                allrows[name].extend(json.loads(line) for line in f)
    with np.load(inc/'aligned_gt.npz',allow_pickle=False) as z:q={k:z[k] for k in z.files}
    with np.load(joint/'stages.npz',allow_pickle=False) as z:st={k:z[k] for k in z.files}
    results={}
    for case,rec in protocol['cases'].items():
        base=rec['baseline']
        cr=[r for r in allrows['clusters'] if r['case']==case]
        actual=st[case+'__final100']; before=old['stage__Best-'+base+'__final100']
        pool=np.maximum(q['q__'+base+'_input'],q['q__Best_nms'])
        novelty={}
        for t in TS:
            novel=(pool<t)&(q['q__C3_nms']>=t)
            raw=(pool<t)&(q['q__C3']>=t)
            novelty[str(t)]=dict(raw_new=int(raw.sum()),nms_new=int(novel.sum()),
                stages={stage:int((novel&(st[case+'__'+stage]>=t)).sum()) for stage in ('wbf','valid','pre200','static100','final100')},
                ids=[dict(stem=r['stem'],j=r['j'],size=r['size'],scene_slice=r['scene_slice'],retained=bool(actual[i]>=t)) for i,r in enumerate(objects) if novel[i]])
        groups=partitions(cr,coordinate=True)
        cand=allrows['candidates']
        supplement=[r for r in cand if r['score']>=.3 and r['support']>=2 and r['base_agree_'+base]<.5]
        pair={}
        for source in ('C3','XFinal','Full'):
            rr=[r for r in cr if r['fused_q']>=.5 and (source=='C3' or source+'_q' in r)]
            a=np.array([r['q'] if source=='C3' else r[source+'_q'] for r in rr]); b=np.array([r['fused_q'] for r in rr])
            pair[source]=dict(n=len(rr),fused_minus_member_mean=float((b-a).mean()) if len(rr) else None,changes=changes(a,b))
        auc={}
        rr=[r for r in cr if r['fused_q']>=.5 and abs(r['q']-r['fused_q'])>.01]
        y=np.array([r['q']>r['fused_q'] for r in rr])
        for field in ('score','support','support_margin','x_agree','area'):
            auc[field]=float(roc_auc_score(y,[r[field] for r in rr])) if len(set(y))==2 else None
        matched=[r for r in cr if r['fused_q']>=.5]
        results[case]=dict(interpretation=rec['interpretation'],c3_novelty=novelty,
            final_changes_vs_no_C3=changes(before,actual),
            coordinate_groups={k:coord_summary(v) for k,v in groups.items()},
            source_geometry=pair,relative_advantage_auc_gt_evaluation_only=auc,
            cluster_population=dict(saved_c3_relevant=len(cr),matched_fused=len(matched),final=sum(r['final'] for r in cr),
                mean_c3_mass=float(np.mean([r['c3_mass'] for r in matched])),
                mean_x_family_mass=float(np.mean([r['x_family_mass'] for r in matched])),
                multiple_x_family_sources=sum(r['same_family_sources']>=2 for r in matched)),
            supplement_condition=candidate_summary(supplement,base),
            supplement_by_slice={k:candidate_summary([r for r in supplement if r['scene_slice']==k],base) for k in ('shared','novel')},
            candidate_groups={k:candidate_summary(v,base) for k,v in partitions(cand).items()},
            reused_map=jr['results'][case]['metrics']['mAP50-95'],
            reused_no_c3_map=study['results'][f'best-{base}-add4']['metrics']['mAP50-95'])
    P.write(out/'report.json',dict(protocol=protocol,protocol_sha256=P.sha(PROTOCOL),results=results,
        input_verification=checked,old_assets=pins,worker_receipts=resources,resource=resource(),
        seconds=time.monotonic()-start,exit_code=0,
        limits=['Saved cluster rows were selected by prior GT relevance; conditional geometry is not unconditional precision.',
                'One row per real cluster, C3 member selected by native confidence only; target bound to fused best same-class GT.',
                'Different clusters may share a GT; all row counts differ from independent recall/TP/AP.',
                'Observational stratification/AUC does not prove causal usefulness or independent generalization.',
                'Full excluded from witness signal but remains in the V26 proxy; its H600 overlap is not removed.'],
        fresh_fusions=0,fresh_scores=0,head_fits=0,detector_forwards=0,test1000_reads=0,
        source_sha256={str(p):P.sha(p) for p in [Path(__file__),PROTOCOL,Path('research/r42/launch.ps1'),Path('research/round8/box_api.py'),Path('r38_r39_credit.py')]},
        artifacts={str(p.relative_to(out)):dict(bytes=p.stat().st_size,sha256=P.sha(p)) for p in out.rglob('*') if p.is_file()}))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    with threadpool_limits(limits=1):
        main(a.output)
