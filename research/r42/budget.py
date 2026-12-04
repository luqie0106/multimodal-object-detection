"""Finite user-authorized family-budget study, reusing original geometry APIs."""
import os
import sys
from pathlib import Path

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
if os.name!='nt':
    raise RuntimeError('Windows CPU only')
os.environ['CUDA_VISIBLE_DEVICES']='-1'

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import time
import joblib
import numpy as np
import psutil
from threadpoolctl import threadpool_limits
import r15_score as P
import r38_r39_evaluate as E
from postproc_eval import fuse, submit
from r38_r39_credit import credited, features
from r9_cpu.util import same_class_iou
from research.round8.box_api import trace, quality, pretop
from research.round8.box_metrics import _summary
from research.r38_round8.increment import assets, resource, R38, STUDY
from research.r42.audit import load, member_box, changes, TS

PROTOCOL=Path('research/r42/budget_protocol.json')
JOINT=Path('runs/research/mmd-r38-round8/joint-01/evidence')
INC=Path('runs/research/mmd-r38-round8/increment-01/evidence')


def signature(cluster,names):
    # Same candidate coordinates/confidence/source identify membership despite
    # changing weights. Rounding only native score cancels multiply/divide noise.
    return tuple(sorted((names[int(r[3])],int(r[0]),round(float(r[1]/r[2]),14),*r[4:]) for r in cluster))


def counters():
    return dict(rows=Counter(),association=Counter(),source=defaultdict(Counter),
        coordinate_l1=[],score_delta=[],feature_abs_sum=np.zeros(32),feature_rows=0,
        source_delta=defaultdict(list),replay=0,trace_parity=0)


def image_state(per,weights,names,r6,r7,head,gt,check):
    fused,clusters=trace(per,weights)
    if check:
        assert fused==fuse(per,.75,weights),'trace parity'
    pre=pretop(fused)
    ft=features(pre,r6,r7)
    final=credited(fused,r6,r7,head)
    static=submit(fused,0)
    sigs=[signature(c,names) for c in clusters]
    assert len(set(sigs))==len(sigs),'Ambiguous membership signature'
    by_box={(b.category,b.xywh):i for i,b in enumerate(fused)}
    pf={sigs[by_box[(b.category,b.xywh)]]:ft[j] for j,b in enumerate(pre)}
    selected={sigs[by_box[(b.category,b.xywh)]] for b in final}
    # Same-class IoU rows by GT, across all fused clusters once per image.
    fq=same_class_iou(gt,fused)
    return dict(fused=fused,clusters=clusters,sigs=sigs,lookup={s:i for i,s in enumerate(sigs)},
        pre_features=pf,selected=selected,final=final,fq=fq,
        stages={k:quality(gt,rows) for k,rows in [('wbf',fused),('pre200',pre),('static100',static),('final100',final)]})


def worker(task):
    shard,stems,truth,fid,out,protocol=task
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    with threadpool_limits(limits=1):
        start=time.monotonic(); dest=Path(out)/f'shard-{shard}';dest.mkdir()
        spec=P.read('mmd_r38_r39_v16.json');records=E.baseline_streams(spec)
        names=[r['name'] for r in records]; weights=[r['weight'] for r in records]
        assert names[-1]=='XFinal' and weights[-1]==4
        base=[load(r,stems) for r in records]
        desc=P.read('research/round8/box_inputs.json')
        extra={r['name']:load({**r,'nms':.7},stems) for r in desc['banks'] if r['name'] in ('Best','Full')}
        extra['C3']=load(dict(path=str(R38/'endpoint/candidates.json.gz'),nms=.7),stems)
        heads=[joblib.load(r['path']) for r in spec['heads']]
        cached={}
        for ctx,b in [('withFull','V20'),('withoutFull','V16')]:
            cached[ctx+'__current']=load(dict(path=str(JOINT/f'CB-{b}.json.gz')),stems)
            cached[ctx+'__noC3']=load(dict(path=str(STUDY/f'best-{b}-add4.json.gz')),stems)
        cases=[ctx+'__'+case for ctx in protocol['contexts'] for case in protocol['cases']]
        summaries={k:counters() for k in cases};pred={k:{} for k in cases};arrays=defaultdict(list)
        with gzip.open(dest/'family_clusters.jsonl.gz','wt',encoding='utf-8',compresslevel=3) as cf:
            for image_index,s in enumerate(stems):
                gt=truth[s];per=[b[s] for b in base]
                for ctx in protocol['contexts']:
                    ref=None
                    for case,recipe in protocol['cases'].items():
                        key=ctx+'__'+case; stats=summaries[key]
                        pp=list(per);ww=list(weights);nn=list(names)
                        ww[-1]=recipe['XFinal']
                        if ctx=='withFull':
                            pp.append(extra['Full'][s]);ww.append(recipe['Full']);nn.append('Full')
                        if recipe['C3']:
                            pp.append(extra['C3'][s]);ww.append(recipe['C3']);nn.append('C3')
                        pp.append(extra['Best'][s]);ww.append(4);nn.append('Best')
                        state=image_state(pp,ww,nn,per[16],per[17],heads[fid[s]],gt,image_index<2)
                        stats['trace_parity']+=int(image_index<2)
                        if key in cached:
                            assert state['final']==cached[key][s],('sealed prediction replay',key,s)
                            stats['replay']+=1
                        pred[key][s]=state['final']
                        for stage,q in state['stages'].items():
                            arrays[key+'__'+stage].extend(q.tolist())
                        stats['rows'].update(wbf=len(state['fused']),pre200=len(state['pre_features']),final100=len(state['final']))
                        if ref is None:
                            ref=state
                        common=set(ref['lookup'])&set(state['lookup'])
                        assoc=stats['association']
                        assoc.update(current_clusters=len(ref['lookup']),case_clusters=len(state['lookup']),
                            identical_membership=len(common),current_selected=len(ref['selected']),
                            selected_identical_membership=len(ref['selected']&state['selected']),
                            current_selected_cluster_survives=len(ref['selected']&set(state['lookup'])))
                        for sig in common:
                            a=ref['fused'][ref['lookup'][sig]];b=state['fused'][state['lookup'][sig]]
                            assoc['common_coordinate_changed']+=int(a.xywh!=b.xywh)
                            if sig in ref['selected']:
                                stats['coordinate_l1'].append(float(np.abs(np.array(a.xyxy)-b.xyxy).mean()))
                                stats['score_delta'].append(b.confidence-a.confidence)
                        common_pre=set(ref['pre_features'])&set(state['pre_features'])
                        for sig in common_pre:
                            a,b=ref['pre_features'][sig],state['pre_features'][sig]
                            stats['feature_abs_sum']+=np.abs(b-a)
                            stats['feature_rows']+=1
                            assoc['same_membership_pre200_feature_changed']+=int(not np.array_equal(a,b))
                        if not len(gt):
                            continue
                        for ci,(f,cl) in enumerate(zip(state['fused'],state['clusters'])):
                            z=np.asarray(cl);source=z[:,3].astype(int)
                            ids=[nn.index(p) for p in ('XFinal','Full','C3') if p in nn]
                            if not np.isin(source,ids).any():
                                continue
                            members=[member_box(r) for r in z]
                            mq=same_class_iou(gt,members)
                            # Binding uses fused best GT. Relevance accepts member
                            # hits too, avoiding fused>=.5 truncation of damage.
                            j=int(state['fq'][ci].argmax());fq=float(state['fq'][ci,j])
                            relevant=max(float(mq[:,j].max()),fq)>=.5
                            if not relevant:
                                continue
                            entry=dict(case=key,stem=s,cluster=ci,gt=j,fused_iou=fq,
                                final=state['sigs'][ci] in state['selected'],member_sources=nn,
                                members=z.tolist(),fused=[f.category,*f.xywh,f.confidence],sources={})
                            for p in ('XFinal','Full','C3'):
                                if p not in nn:
                                    continue
                                ii=np.flatnonzero(source==nn.index(p))
                                if not len(ii):
                                    continue
                                ix=ii[np.argmax(z[ii,1]/z[ii,2])];pq=float(mq[ix,j])
                                entry['sources'][p]=pq
                                st=stats['source'][p];st['n']+=1
                                stats['source_delta'][p].append(fq-pq)
                                st['fused_better_001']+=int(fq>pq+.01);st['fused_worse_001']+=int(fq<pq-.01)
                                for t in TS:
                                    st[f'gain_{t}']+=int(pq<t<=fq);st[f'loss_{t}']+=int(fq<t<=pq)
                            cf.write(json.dumps(entry,allow_nan=False)+'\n')
                        print(f'{key} {s}',flush=True)
        for key,bank in pred.items():E.save_bank(dest/(key+'.json.gz'),bank)
        np.savez_compressed(dest/'stages.npz',**{k:np.array(v) for k,v in arrays.items()})
        for st in summaries.values():st['feature_abs_sum']=st['feature_abs_sum'].tolist()
        P.write(dest/'summary.json',dict(cases=summaries,stems=stems,seconds=time.monotonic()-start,resource=resource(),exit_code=0))
        return str(dest)


def score(task):
    key,truth,bank=task
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    with threadpool_limits(limits=1):return key,E.metrics(truth,bank)


def main(out):
    start=time.monotonic();protocol=P.read(PROTOCOL);out.mkdir(parents=True,exist_ok=False)
    oldprotocol=P.read('research/r42/protocol.json')
    assert P.sha(JOINT/'report.json')==oldprotocol['joint']['report_sha256']
    assert P.sha(INC/'report.json')==oldprotocol['increment']['report_sha256']
    objects,truth,dims,old,pins=assets()
    spec=P.read('mmd_r38_r39_v16.json');verified=E.check_assets(Path('.'),spec)
    for rec in P.read('research/round8/box_inputs.json')['banks']:
        if rec['name'] in ('Best','Full'):E.checked(Path('.'),rec)
    adm=P.read(INC/'admission.json');assert P.sha(R38/'endpoint/candidates.json.gz')==adm['export']['candidate_sha256']
    joint=P.read(JOINT/'report.json');study=P.read(STUDY/'report.json');increment=P.read(INC/'report.json')
    assert P.sha(INC/'aligned_gt.npz')==increment['artifacts']['aligned_gt.npz']['sha256']
    for b in ('V16','V20'):
        assert P.sha(JOINT/f'CB-{b}.json.gz')==joint['results'][f'CB-{b}']['prediction_sha256']
        assert P.sha(STUDY/f'best-{b}-add4.json.gz')==study['results'][f'best-{b}-add4']['prediction_sha256']
    with np.load(INC/'aligned_gt.npz',allow_pickle=False) as z:q={k:z[k] for k in z.files}
    folds=P.read(spec['folds']['path'])['folds'];fid={r['stem']:i for i,f in enumerate(folds) for r in f}
    tasks=[]
    for i,chunk in enumerate(np.array_split(list(truth),4)):
        stems=list(chunk);tasks.append((i,stems,{s:truth[s] for s in stems},fid,str(out),protocol))
    with ProcessPoolExecutor(max_workers=4) as pool:shards=list(pool.map(worker,tasks))
    keys=[ctx+'__'+case for ctx in protocol['contexts'] for case in protocol['cases']]
    combined={k:counters() for k in keys};banks={k:{} for k in keys};stage_lists=defaultdict(list);resources=[]
    for folder in map(Path,shards):
        r=P.read(folder/'summary.json');resources.append(r['resource'])
        for key,st in r['cases'].items():
            d=combined[key]
            for k in ('rows','association'):d[k].update(st[k])
            for p,v in st['source'].items():d['source'][p].update(v)
            for p,v in st['source_delta'].items():d['source_delta'][p].extend(v)
            for k in ('coordinate_l1','score_delta'):d[k].extend(st[k])
            d['feature_abs_sum']+=st['feature_abs_sum']
            for k in ('feature_rows','replay','trace_parity'):d[k]+=st[k]
            banks[key].update(E.unpack(P.read(folder/(key+'.json.gz'))))
        with np.load(folder/'stages.npz',allow_pickle=False) as z:
            for k in z.files:stage_lists[k].append(z[k])
    stages={k:np.concatenate(v) for k,v in stage_lists.items()};np.savez_compressed(out/'stages.npz',**stages)
    metrics={}
    for ctx,b in [('withFull','V20'),('withoutFull','V16')]:
        metrics[ctx+'__current']=joint['results'][f'CB-{b}']['metrics']
        metrics[ctx+'__noC3']=study['results'][f'best-{b}-add4']['metrics']
    with ProcessPoolExecutor(max_workers=4) as pool:
        metrics.update(pool.map(score,[(k,truth,banks[k]) for k in keys if k not in metrics]))
    results={}
    for key in keys:
        ctx,case=key.split('__');base='V20' if ctx=='withFull' else 'V16'
        final=stages[key+'__final100'];current=stages[ctx+'__current__final100'];no=stages[ctx+'__noC3__final100']
        st=combined[key]
        st['feature_mean_absolute_delta']=(st.pop('feature_abs_sum')/max(1,st['feature_rows'])).tolist()
        for k in ('coordinate_l1','score_delta'):st[k]=_summary(st[k])
        st['source_delta']={p:_summary(v) for p,v in st['source_delta'].items()}
        unique={}
        pool=np.maximum(q['q__'+base+'_input'],q['q__Best_nms'])
        for t in TS:
            mask=(pool<t)&(q['q__C3_nms']>=t)
            unique[str(t)]=dict(nms_new=int(mask.sum()),**{s:int((mask&(stages[key+'__'+s]>=t)).sum()) for s in ('wbf','pre200','static100','final100')})
        slices={}
        for field in ('size','scene_slice'):
            slices[field]={}
            for val in sorted({r[field] for r in objects}):
                mask=np.array([r[field]==val for r in objects])
                slices[field][val]=dict(gt=int(mask.sum()),vs_current=changes(current[mask],final[mask]),vs_noC3=changes(no[mask],final[mask]))
        path=out/(key+'.json.gz');E.save_bank(path,banks[key])
        results[key]=dict(recipe=protocol['cases'][case],Full_present=ctx=='withFull',metrics=metrics[key],
            prediction_sha256=P.sha(path),new_C3_retention=unique,vs_current=changes(current,final),vs_noC3=changes(no,final),
            stage_coverage={s:{str(t):int((stages[key+'__'+s]>=t).sum()) for t in TS} for s in ('wbf','pre200','static100','final100')},
            realcredit_vs_static=changes(stages[key+'__static100'],final),slices=slices,**st)
    contrasts={}
    for ctx in protocol['contexts']:
        contrasts[ctx]={}
        for pair,why in protocol['contrasts'].items():
            after,before=pair.split('-');ak=ctx+'__'+after;bk=ctx+'__'+before
            contrasts[ctx][pair]=dict(mechanism=why,coverage=changes(stages[bk+'__final100'],stages[ak+'__final100']),
                metric_delta_pp={m:100*(metrics[ak][m]-metrics[bk][m]) for m in ('mAP50-95','AP75','AP90','AP95')})
    P.write(out/'report.json',dict(protocol=protocol,protocol_sha256=P.sha(PROTOCOL),results=results,contrasts=contrasts,
        verified=verified,seconds=time.monotonic()-start,resource=resource(),workers=resources,exit_code=0,
        fresh_scores=8,reused_scores=4,detector_forward=0,head_fits=0,test1000_reads=0,
        source_sha256={p:P.sha(p) for p in ('research/r42/budget.py','research/r42/budget_protocol.json','research/r42/audit.py','research/round8/box_api.py','r38_r39_credit.py','postproc_eval.py','e05_competition_eval.py','research/r42/launch_fixed.ps1')},
        artifacts={str(p.relative_to(out)):dict(bytes=p.stat().st_size,sha256=P.sha(p)) for p in out.rglob('*') if p.is_file()}))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    with threadpool_limits(limits=1):main(a.output)
