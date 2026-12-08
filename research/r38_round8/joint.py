"""Bounded, predeclared joint fusion; reuse sealed scores and geometry arrays."""
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
if os.name != 'nt':
    raise RuntimeError('Windows CPU only')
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
from e05_competition_eval import CLASSES, valid_box
from postproc_eval import CUTOFF, fuse, submit
from r38_r39_credit import credited
from r38_round8_fusion import predict as production_predict
from r9_cpu.d2_rt_duplicates_lib import nms
from r9_cpu.util import iou_matrix
from research.round8.box_api import trace, quality, pretop, greedy
from research.round8.box_metrics import _summary
from research.r38_round8.increment import OLD, STUDY, R38, TS, assets, resource
from threadpoolctl import threadpool_limits

PROTOCOL = Path('research/r38_round8/protocol.json')


def errors(gt, rows):
    gxy = np.array([r.xyxy for r in gt]).reshape(-1, 4)
    rxy = np.array([r.xyxy for r in rows]).reshape(-1, 4)
    mat = iou_matrix(rxy, gxy)
    cats = np.array([r.category for r in rows])[:, None] == np.array([r.category for r in gt])[None, :]
    same, other = mat*cats, mat*~cats
    sq = same.max(1) if len(gt) else np.zeros(len(rows))
    oq = other.max(1) if len(gt) else np.zeros(len(rows))
    counts, tags = {}, {}
    for t in TS:
        assignment = greedy(same, t)
        tags[str(t)] = [('TP' if assignment[i]>=0 else 'duplicate' if sq[i]>=t else 'classification' if oq[i]>=t else 'localization' if sq[i]>=.1 else 'class_and_localization' if oq[i]>=.1 else 'background') for i in range(len(rows))]
        counts[str(t)] = {band:dict(Counter(tags[str(t)][:cap])) for band,cap in (('top10',10),('top20',20),('all100',100))}
    return counts, tags, sq, oq


def add_errors(total, current):
    for t, bands in current.items():
        for band, counts in bands.items():
            total[t][band].update(counts)


def empty_errors():
    return {str(t):{b:Counter() for b in ('top10','top20','all100')} for t in TS}


def worker(task):
    shard, stems, truth, cases, out, fold_id = task
    with threadpool_limits(limits=2):
        return worker_body(shard, stems, truth, cases, Path(out), fold_id)


def worker_body(shard, stems, truth, cases, out, fold_id):
    start = time.monotonic()
    dest = out / f'shard-{shard}'
    dest.mkdir()
    spec = P.read('mmd_r38_r39_v16.json')
    records = E.baseline_streams(spec)
    names = [r['name'] for r in records]
    weights = [r['weight'] for r in records]
    # Validate hashes once in the parent; workers read only their image subset.
    def load(rec):
        raw = P.read(rec['path'])
        for key in rec.get('selector', '').split('.'):
            if key: raw = raw[key]
        bank = E.unpack({s:raw[s] for s in stems})
        if rec.get('nms') is not None:
            bank = {s:nms(rows, rec['nms']) for s,rows in bank.items()}
        return bank
    base = [load(r) for r in records]
    desc = P.read('research/round8/box_inputs.json')
    raw_extra = {r['name']:load(r) for r in desc['banks'] if r['name'] in ('Best','Final','Full')}
    raw_extra['C3'] = load(dict(path=str(R38/'endpoint/candidates.json.gz')))
    extra = {name:{s:nms(rows,.7) for s,rows in bank.items()} for name,bank in raw_extra.items()}
    heads = [joblib.load(r['path']) for r in spec['heads']]
    cached = {}
    for name, case in cases.items():
        if case.get('cached'):
            cached[name] = load(case['cached'])
    ref20 = load(dict(path=str(STUDY/'V20.json.gz')))
    n6, n7 = names.index('R6'), names.index('R7')
    summary = {name:dict(lineage=Counter(), geometry=defaultdict(list), errors=empty_errors(),
        static_errors=empty_errors(), rows=Counter(), confidence=defaultdict(list), replay=0) for name in cases}
    baseline_errors = empty_errors()
    predictions = {name:{} for name in cases}
    arrays = {name:defaultdict(list) for name in cases}
    with gzip.open(dest/'clusters.jsonl.gz','wt',encoding='utf-8',compresslevel=3) as cf, gzip.open(dest/'detections.jsonl.gz','wt',encoding='utf-8',compresslevel=3) as df:
        for ii,s in enumerate(stems):
            gt = truth[s]
            gxy = np.array([r.xyxy for r in gt]).reshape(-1,4)
            gcats = np.array([r.category for r in gt])
            add_errors(baseline_errors, errors(gt,ref20[s])[0])
            per = [b[s] for b in base]
            for name, case in cases.items():
                b = case['base']
                additions = case['additions']
                pp = per + ([extra['Full'][s]] if b=='V20' else []) + [extra[p][s] for p in additions]
                ww = weights + ([4] if b=='V20' else []) + list(additions.values())
                source_names = names + (['Full'] if b=='V20' else []) + list(additions)
                first_new = len(pp)-len(additions)
                fused, clusters = trace(pp,ww)
                if ii<2: assert fused == fuse(pp,.75,ww), ('trace parity', name, s)
                final = credited(fused,per[n6],per[n7],heads[fold_id[s]])
                if b=='V20' and ii<2:
                    assert final == production_predict([*per,extra['Full'][s]],[*weights,4],
                        {p:raw_extra[p][s] for p in additions},additions,per[n6],per[n7],heads[fold_id[s]])
                if name in cached:
                    assert final == cached[name][s], ('saved C3 final parity',s)
                    summary[name]['replay'] += 1
                predictions[name][s] = final
                valid = sorted((r for r in fused if valid_box(r) and r.confidence>CUTOFF),key=lambda r:-r.confidence)
                pre, static = pretop(fused), submit(fused,0)
                st = dict(wbf=fused,valid=valid,pre200=pre,static100=static,final100=final)
                for stage,rows in st.items():
                    arrays[name][stage].extend(quality(gt,rows).tolist())
                    summary[name]['rows'][stage] += len(rows)
                eligible = np.zeros(len(gt))
                finalkeys = {(r.category,r.xywh) for r in final}
                prekeys = {(r.category,r.xywh) for r in pre}
                for ci,(f,cl) in enumerate(zip(fused,clusters)):
                    z = np.asarray(cl)
                    m = iou_matrix(z[:,4:],gxy)*(int(f.category)==gcats[None,:])
                    mq = m.max(0)
                    eligible = np.maximum(eligible,mq)
                    isnew = z[:,3].astype(int)>=first_new
                    if not isnew.any():continue
                    fq = quality(gt,[f])
                    nq = m[isnew].max(0)
                    oq = m[~isnew].max(0) if (~isnew).any() else np.zeros(len(gt))
                    saved = (f.category,f.xywh) in finalkeys
                    pr = (f.category,f.xywh) in prekeys
                    lin = summary[name]['lineage']
                    lin['new_clusters'] += 1
                    lin['new_only' if isnew.all() else 'mixed_old_new'] += 1
                    lin['final_new_clusters'] += int(saved)
                    families = sorted({source_names[int(k)] for k in z[isnew,3]})
                    lin['joint_new_cluster' if len(families)>1 else 'single_new_cluster'] += 1
                    if len(families)>1: lin['final_joint_new_cluster'] += int(saved)
                    for t in TS:
                        loss = (mq>=t)&(fq<t)
                        gain = (mq<t)&(fq>=t)
                        lin[f'member_hit_fused_miss_{t}'] += int(loss.sum())
                        lin[f'fused_hit_member_miss_{t}'] += int(gain.sum())
                        lin[f'final_member_hit_fused_miss_{t}'] += int(loss.sum())*int(saved)
                        if len(families)>1:
                            lin[f'joint_new_hit_fused_miss_{t}'] += int(((nq>=t)&(fq<t)).sum())
                    relevant = mq>=.5
                    if relevant.any():
                        for key,val in (('fused_minus_best',fq-mq),('fused_minus_new',fq-nq),('fused_minus_old',fq-oq)):
                            summary[name]['geometry'][key].extend(val[relevant].tolist())
                        cf.write(json.dumps(dict(case=name,stem=s,cluster=ci,source_names=source_names,members=z.tolist(),
                            fused=[f.category,*f.xywh,f.confidence],pre200=pr,final100=saved,new_families=families,
                            gt_hits=[dict(j=int(j),best=float(mq[j]),new=float(nq[j]),old=float(oq[j]),fused=float(fq[j])) for j in np.flatnonzero(relevant)]),allow_nan=False)+'\n')
                arrays[name]['eligible'].extend(eligible.tolist())
                ec,tags,sq,oq = errors(gt,final)
                add_errors(summary[name]['errors'],ec)
                add_errors(summary[name]['static_errors'],errors(gt,static)[0])
                for rank,r in enumerate(final):
                    if rank<20:
                        summary[name]['confidence']['top20_score'].append(r.confidence)
                        summary[name]['confidence']['top20_'+CLASSES[r.category]].append(r.confidence)
                    df.write(json.dumps(dict(case=name,stem=s,rank=rank,box=[r.category,*r.xywh,r.confidence],same_iou=float(sq[rank]),other_iou=float(oq[rank]),errors={t:v[rank] for t,v in tags.items()}))+'\n')
    for name,bank in predictions.items():E.save_bank(dest/(name+'.json.gz'),bank)
    packed = {name+'__'+stage:np.array(vals) for name,d in arrays.items() for stage,vals in d.items()}
    np.savez_compressed(dest/'stages.npz',**packed)
    P.write(dest/'summary.json',dict(cases=summary,baseline_V20_errors=baseline_errors,stems=stems,
        resource=resource(),seconds=time.monotonic()-start,exit_code=0))
    return str(dest)


def score_task(task):
    name,truth,rows = task
    with threadpool_limits(limits=2):return name,E.metrics(truth,rows)


def transitions(a,b):
    return {str(t):dict(gained=int(((a<t)&(b>=t)).sum()),lost=int(((a>=t)&(b<t)).sum())) for t in TS}


def main(out):
    start=time.monotonic()
    protocol=P.read(PROTOCOL)
    out.mkdir(parents=True,exist_ok=False)
    increment=Path(protocol['increment']['path'])
    assert P.sha(increment/'report.json')==protocol['increment']['report_sha256']
    objects,truth,dims,old,pins=assets()
    with np.load(increment/'aligned_gt.npz',allow_pickle=False) as z:q={k:z[k] for k in z.files}
    spec=P.read('mmd_r38_r39_v16.json')
    verified=E.check_assets(Path('.'),spec)
    for name,digest in protocol['source_sha256'].items():
        assert P.sha(name)==digest, ('Source changed after protocol freeze',name)
    study=P.read(STUDY/'report.json')
    assert study['exit_code']==0
    assert P.sha(STUDY/'V20.json.gz')==study['results']['V20']['prediction_sha256']
    desc=P.read('research/round8/box_inputs.json')
    for rec in desc['banks']:
        if rec['name'] in ('Best','Final','Full'): E.checked(Path('.'),rec)
    adm=P.read(increment/'admission.json')
    assert P.sha(R38/'endpoint/candidates.json.gz')==adm['export']['candidate_sha256']
    assert int((R38/'attempts'/adm['run']['pipeline']['attempt']/'exit_code.txt').read_text())==0
    cases=protocol['cases']
    for c in cases.values():
        if c.get('cached'):E.checked(Path('.'),c['cached'])
    folds=P.read(spec['folds']['path'])['folds']
    fid={r['stem']:i for i,f in enumerate(folds) for r in f}
    stems=list(truth)
    tasks=[]
    for i,chunk in enumerate(np.array_split(stems,4)):
        ss=list(chunk);tasks.append((i,ss,{s:truth[s] for s in ss},cases,str(out),fid))
    with ProcessPoolExecutor(max_workers=4) as pool:shards=list(pool.map(worker,tasks))
    allrows={name:{} for name in cases}
    combined={name:dict(lineage=Counter(),geometry=defaultdict(list),errors=empty_errors(),static_errors=empty_errors(),rows=Counter(),confidence=defaultdict(list),replay=0) for name in cases}
    stage_lists=defaultdict(list);baseline_errors=empty_errors();resources=[]
    for folder in map(Path,shards):
        report=P.read(folder/'summary.json');resources.append(report['resource'])
        add_errors(baseline_errors,report['baseline_V20_errors'])
        with np.load(folder/'stages.npz',allow_pickle=False) as z:
            for k in z.files:stage_lists[k].append(z[k])
        for name,stats in report['cases'].items():
            allrows[name].update(E.unpack(P.read(folder/(name+'.json.gz'))))
            total=combined[name]
            for key in ('lineage','rows'):total[key].update(stats[key])
            for key in ('geometry','confidence'):
                for k,v in stats[key].items():total[key][k].extend(v)
            for key in ('errors','static_errors'):add_errors(total[key],stats[key])
            total['replay']+=stats['replay']
    stages={k:np.concatenate(v) for k,v in stage_lists.items()}
    np.savez_compressed(out/'stages.npz',**stages)
    metrics={}
    for name,c in cases.items():
        if c.get('cached'):
            source=c['cached_score']
            metrics[name]=P.read(E.checked(Path('.'),source))['results'][source['key']]['metrics']
    with ProcessPoolExecutor(max_workers=4) as pool:
        for name,score in pool.map(score_task,[(n,truth,r) for n,r in allrows.items() if n not in metrics]):metrics[name]=score
    results={}
    olderrors=P.read('runs/research/mmd-r35-astra/census-01/evidence/summary.json')['detection_errors']
    for name,case in cases.items():
        base=case['base'];ps=list(case['additions'])
        rawq=np.maximum.reduce([q['q__'+p] for p in ps]);nq=np.maximum.reduce([q['q__'+p+'_nms'] for p in ps])
        st={key.split('__',1)[1]:val for key,val in stages.items() if key.startswith(name+'__')}
        st['input']=np.maximum(q['q__'+base+'_input'],nq)
        retain={};partition={}
        for t in TS:
            new=(q['q__'+base+'_input']<t)&(rawq>=t)
            retain[str(t)]={k:int((new&(v>=t)).sum()) for k,v in dict(raw=rawq,nms=nq,**st).items()}
            remaining=new.copy();counts={}
            for label,mask in [('final_covered',st['final100']>=t),('ranking_loss',st['pre200']>=t),('pre200_loss',st['valid']>=t),('cutoff_loss',st['wbf']>=t),('WBF_geometry_loss',st['eligible']>=t),('prefilter_loss',nq>=t)]:
                counts[label]=int((remaining&mask).sum());remaining&=~mask
            counts['NMS_loss']=int(remaining.sum());partition[str(t)]=counts
        summary=combined[name]
        for key in ('geometry','confidence'):summary[key]={k:_summary(v) for k,v in summary[key].items()}
        delta_errors={}
        for t in TS:
            before=olderrors[str(t)]['counts']['top20'] if base=='V16' else baseline_errors[str(t)]['top20']
            after=summary['errors'][str(t)]['top20']
            delta_errors[str(t)]={k:after.get(k,0)-before.get(k,0) for k in set(before)|set(after)}
        path=out/(name+'.json.gz');E.save_bank(path,allrows[name])
        slices={}
        for field in ('size','scene_slice'):
            slices[field]={}
            for val in sorted({r[field] for r in objects}):
                mask=np.array([r[field]==val for r in objects])
                slices[field][val]=dict(gt=int(mask.sum()),final_changes=transitions(q['q__'+base+'_final'][mask],st['final100'][mask]))
        results[name]=dict(recipe=case,metrics=metrics[name],prediction_sha256=P.sha(path),
            stage_coverage={k:{str(t):int((v>=t).sum()) for t in TS} for k,v in st.items()},
            unique_retention=retain,final_miss_partition=partition,final_changes=transitions(q['q__'+base+'_final'],st['final100']),
            realcredit_vs_static_changes=transitions(st['static100'],st['final100']),top20_error_delta=delta_errors,
            slices=slices,**summary)
    P.write(out/'report.json',dict(protocol=protocol,protocol_sha256=P.sha(PROTOCOL),results=results,
        baseline_V20_errors=baseline_errors,worker_resources=resources,resource=resource(),process_workers=4,
        seconds=time.monotonic()-start,exit_code=0,verified=verified,
        source_sha256={str(p):P.sha(p) for p in [Path(__file__),Path('r38_round8_fusion.py'),Path('research/round8/box_api.py'),Path('r38_r39_credit.py'),Path('postproc_eval.py'),Path('e05_competition_eval.py')]},
        baseline_fusions=0,baseline_scores=0,head_fits=0,
        artifacts={str(p.relative_to(out)):dict(sha256=P.sha(p),bytes=p.stat().st_size) for p in out.rglob('*') if p.is_file()}))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    with threadpool_limits(limits=2):main(a.output)
