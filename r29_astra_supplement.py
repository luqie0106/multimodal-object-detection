"""Two user-authorized CPU replacement controls and bounded descriptive mechanism audit."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[k]='2'
import collections
import json
from pathlib import Path
import time
import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from e05_competition_eval import Box, score_competition
from r24_data import read,save,sha,unpack,write_predictions
from r29_astra_core import nms,best_quality
from r9_cpu.util import iou_matrix
from postproc_eval import submit,fuse,CUTOFF
from r23_claude_oracle import fuse_track,emit
from r4b_evaluate import rank_diagnostics,scene_resamples
from r9_validate_cpu import weighted_metrics
import r14_astra_research as R

CFG=read('r29_astra_supplement.json'); ORIGINAL=read('r29_astra_protocol.json')
OUT=Path(CFG['output']); SRC=Path(CFG['input']); KEYS=R.KEYS; TS=np.array([.5,.75,.9,.95])
START=time.monotonic()


def check_time():
    if time.monotonic()-START>CFG['cpu_seconds_limit']: raise TimeoutError('R29 supplementary CPU budget exhausted')


def jsave(path,obj):
    save(path,json.loads(json.dumps(obj,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item())))


def metrics(gt,pred):
    s=score_competition(gt,pred)
    return dict(s,AP50=s['mAP50'],AP90=s['by_iou']['0.90'],AP95=s['by_iou']['0.95'])


def qstat(v):
    return dict(n=len(v),p10_p50_p90=np.quantile(v,[.1,.5,.9]).tolist(),mean=float(np.mean(v))) if len(v) else dict(n=0)


def mkey(b,weight):
    return (b.category,b.confidence*weight,*np.clip(b.xyxy,0,1))


def trace_diag(per,weights,local_slot,local_keys,gt,pred_expected=None):
    t=fuse_track(per,.75,weights,.001); rows=emit(t['xyxy'],t['score'],t['label']); final=submit(rows,0)
    if pred_expected is not None: assert final==pred_expected
    # Trace must match the production WBF, not a new fusion policy.
    actual=fuse(per,.75,weights)
    assert rows==actual
    keep={id(b) for b in final}; above=[b for b in rows if b.confidence>CUTOFF]
    qfull,_=best_quality(rows,gt); qabove,_=best_quality(above,gt); qtop,_=best_quality(final,gt)
    counts=collections.Counter(); geometry=[]
    for i,(b,members) in enumerate(zip(rows,t['members'])):
        slots=members[:,3].astype(int); lm=[]
        for j,m in enumerate(members):
            if int(m[3])==local_slot and (int(m[0]),float(m[1]),*m[4:8]) in local_keys: lm.append(j)
        if not lm: continue
        counts['clusters_with_local']+=1
        retained=id(b) in keep
        counts['top100_clusters_with_local']+=int(retained)
        # Add has original W at preceding slot; Replace has only one W slot.
        if local_slot==len(per)-1 and len(per)==17:
            both=(slots==local_slot-1).any()
            counts['clusters_with_both_full_and_local']+=int(both)
            counts['top100_clusters_with_both']+=int(both and retained)
        counts['clusters_multiple_local_rows']+=int(len(lm)>1)
        counts['top100_multiple_local_rows']+=int(len(lm)>1 and retained)
        g=[v for v in gt if v.category==b.category]
        if not g: continue
        mat=iou_matrix(members[lm,4:8],np.asarray([v.xyxy for v in g]))
        for j,mi in enumerate(lm):
            gi=int(mat[j].argmax()); q=float(mat[j,gi])
            if q<.5: continue
            target=np.asarray(g[gi].xyxy)
            qc=float(iou_matrix(np.asarray([b.xyxy]),target[None,:])[0,0])
            geometry.append([q,qc,retained,b.confidence,len(members)])
    return final,dict(counts=counts,geometry=geometry,qfull=qfull,qabove=qabove,qtop=qtop)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    assert not (OUT/'results.json').exists(), 'Completed review is immutable'
    jsave(OUT/'frozen.json',dict(config=CFG,sha256=sha('r29_astra_supplement.json'),original_sha256=sha('r29_astra_protocol.json'),
        source={p:sha(p) for p in ['r29_astra_supplement.py','r29_astra_core.py','r23_claude_oracle.py','postproc_eval.py','r4b_evaluate.py','r9_validate_cpu.py']}))
    d=R.load(); stems=d['stems']; gt=d['truth']; dims=d['dims']
    parent_path=Path(read('mmd_r20_v10.json')['reference_report']).parent/'candidates.json.gz'
    assert sha(parent_path)==read('mmd_r20_v10.json')['deimv2']['candidate_sha256']
    parent=unpack(read(parent_path)); d['banks']['W']=parent
    plan=read(SRC/'plan.json'); index=read(SRC/'inference/index.json'); old=read(SRC/'evaluation.json')
    assert sha(SRC/'plan.json')==index['plan_sha256'] and index['config_sha256']==sha('r29_astra_protocol.json')
    base=unpack(read(SRC/'predictions/V10.json.gz')); assert sha(SRC/'predictions/V10.json.gz')==ORIGINAL['reference_sha256']
    names,weights=R.components(d,dict(Y=3.5,R=2,D=2,F=4)); names+=['W']; weights+=[4]
    assert len(names)==16 and sum(weights)==15.5 and names[-1]=='W'
    preds={k:unpack(read(SRC/'predictions'/f'{k}.json.gz')) for k in old['results']}
    preds.update({k:{} for k in CFG['cases']})
    objects=read(SRC/'objects.json.gz'); object_by=collections.defaultdict(list)
    for r in objects: object_by[r['stem']].append(r)
    stats={n:dict(q=[],union=[],base=[],band=[],rows=0) for n in ['Full-pre','Local-A-pre','Local-B-pre','FullLocal-A-pre','FullLocal-B-pre',*preds]}
    confidence={n:[] for n in ['Full','Local-A','Local-B']}
    trace={n:dict(counts=collections.Counter(),geometry=[],qfull=[],qabove=[],qtop=[],band=[]) for n in ['Add-A','Add-B','Replace-A','Replace-B']}
    competition={n:collections.Counter() for n in ['Add-A','Add-B','Replace-A','Replace-B']}
    suppressed={m:dict(counts=collections.Counter(),pairs=[]) for m in ['A','B']}
    cached={n:{} for n in ['Local-A','Local-B','FullLocal-A','FullLocal-B']}
    for ii,s in enumerate(stems):
        check_time(); p=SRC/'inference'/f'{s}.json.gz'; assert sha(p)==index['shards'][s]; rec=read(p)
        per=[R.nms(d['banks'][n][s],.7) if n in ('F','W') else d['banks'][n][s] for n in names]
        bands=[r['band'] for r in object_by[s]]; u=[r['q_union'] for r in object_by[s]]; qb=[r['q_base'] for r in object_by[s]]
        banks={'Full-pre':nms(parent[s],.7)}
        for mode in ('A','B'):
            ids=range(4) if mode=='A' else plan[s]['selected']
            loc=nms(sum((unpack({'s':rec['views'][str(i)]['accepted']})['s'] for i in ids),[]),.7)
            enhanced=nms(parent[s]+loc,.7)  # full pre-top100 candidate set, unchanged threshold
            assert submit(enhanced,0)==preds[f'FullLocal-{mode}'][s],s
            banks[f'Local-{mode}-pre']=loc; banks[f'FullLocal-{mode}-pre']=enhanced
            cached[f'Local-{mode}'][s]=loc; cached[f'FullLocal-{mode}'][s]=enhanced
            loc_ids={id(b) for b in loc}; enhanced_local=[b for b in enhanced if id(b) in loc_ids]
            suppressed[mode]['counts'].update(dict(local_before=len(loc),local_retained_in_enhanced=len(enhanced_local),
                full_retained_in_enhanced=len(enhanced)-len(enhanced_local),enhanced_pre_top100=len(enhanced)))
            # Matched .70-overlap pairs describe confidence competition; no remapping/fitting.
            for c in range(12):
                ls=[b for b in loc if b.category==c]; fs=[b for b in per[-1] if b.category==c]
                if not ls or not fs: continue
                mat=iou_matrix(np.array([b.xyxy for b in ls]),np.array([b.xyxy for b in fs]))
                for j,l in enumerate(ls):
                    k=int(mat[j].argmax())
                    if mat[j,k]>.7:
                        f=fs[k]; ql,_=best_quality(gt[s],[l]); qf,_=best_quality(gt[s],[f])
                        suppressed[mode]['pairs'].append([l.confidence,f.confidence,ql[0],qf[0],id(l) in {id(b) for b in enhanced}])
            for kind,pp,ww,slot,keys,expected in [
                ('Add',per+[loc],weights+[2],16,{mkey(b,2) for b in loc},preds[f'V10Local-{mode}'][s]),
                ('Replace',per[:-1]+[enhanced],weights,15,{mkey(b,4) for b in enhanced_local},None)]:
                name=f'{kind}-{mode}'; final,td=trace_diag(pp,ww,slot,keys,gt[s],expected)
                if kind=='Replace': preds[name][s]=final
                target=trace[name]; target['counts'].update(td['counts']); target['geometry']+=td['geometry']; target['band']+=bands
                for k in ('qfull','qabove','qtop'): target[k]+=td[k].tolist()
                # Exact-coordinate output identity tracks top100 turnover; not a causal assignment.
                oldids={(b.category,*b.xyxy) for b in base[s]}; newids={(b.category,*b.xyxy) for b in final}
                competition[name].update(dict(coordinate_id_removed=len(oldids-newids),coordinate_id_added=len(newids-oldids)))
        for n,b in banks.items():
            q,_=best_quality(b,gt[s]); st=stats[n]; st['q']+=q.tolist(); st['union']+=u; st['base']+=qb; st['band']+=bands; st['rows']+=len(b)
        for n in preds:
            b=preds[n][s]; q,_=best_quality(b,gt[s]); st=stats[n]; st['q']+=q.tolist(); st['union']+=u; st['base']+=qb; st['band']+=bands; st['rows']+=len(b)
        for n,key in [('Full','Full-pre'),('Local-A','Local-A-pre'),('Local-B','Local-B-pre')]:
            b=banks[key]; q,_=best_quality(gt[s],b)
            confidence[n]+=[[r.confidence,float(v)] for r,v in zip(b,q)]
        if (ii+1)%100==0: print('Mechanism audit',ii+1,flush=True)
    coverage={}
    for name,bank in cached.items(): write_predictions(OUT/'pretop'/f'{name}.json.gz',bank)
    for n,st in stats.items():
        q=np.array(st['q']); u=np.array(st['union']); b=np.array(st['base']); bands=np.array(st['band'])
        coverage[n]=dict(rows=st['rows'],covered=(q[:,None]>=TS).sum(0),
            new_vs_union=((q[:,None]>=TS)&(u[:,None]<TS)).sum(0),new_vs_v10=((q[:,None]>=TS)&(b[:,None]<TS)).sum(0),
            lost_vs_v10=((q[:,None]<TS)&(b[:,None]>=TS)).sum(0),
            by_size=[(q[bands==i,None]>=TS).sum(0) for i in range(3)])
    csummary={}
    for n,rows in confidence.items():
        a=np.asarray(rows); bins=[]
        for lo,hi in [(0,.01),(.01,.05),(.05,.2),(.2,.5),(.5,1.000001)]:
            v=a[(a[:,0]>=lo)&(a[:,0]<hi)]
            bins.append(dict(score_range=[lo,min(hi,1)],n=len(v),mean_score=float(v[:,0].mean()) if len(v) else None,
                fraction_max_iou50=float((v[:,1]>=.5).mean()) if len(v) else None,
                fraction_max_iou90=float((v[:,1]>=.9).mean()) if len(v) else None))
        csummary[n]=dict(scores=qstat(a[:,0]),bins=bins)
    mechanism={}
    for n,t in trace.items():
        a=np.array(t['geometry']).reshape(-1,5); full=np.array(t['qfull']); above=np.array(t['qabove']); top=np.array(t['qtop'])
        mechanism[n]=dict(counts=t['counts'],local_member_geometry=dict(matched50_occurrences=len(a),mean_delta=float((a[:,1]-a[:,0]).mean()),
            improved=int((a[:,1]>a[:,0]+1e-6).sum()),harmed=int((a[:,1]<a[:,0]-1e-6).sum()),
            local_at90=int((a[:,0]>=.9).sum()),local90_fused_below90=int(((a[:,0]>=.9)&(a[:,1]<.9)).sum()),
            local90_fused_below90_in_top100=int(((a[:,0]>=.9)&(a[:,1]<.9)&(a[:,2]>0)).sum())),
            fused_all_coverage=(full[:,None]>=TS).sum(0),above_cutoff_coverage=(above[:,None]>=TS).sum(0),top100_coverage=(top[:,None]>=TS).sum(0),
            lost_at_cutoff=((full[:,None]>=TS)&(above[:,None]<TS)).sum(0),lost_at_top100=((above[:,None]>=TS)&(top[:,None]<TS)).sum(0),
            output_turnover=competition[n])
    for mode,v in suppressed.items():
        a=np.array(v['pairs']); v['pairs']=dict(n=len(a),score_delta=qstat(a[:,0]-a[:,1]),
            local_higher_score=int((a[:,0]>a[:,1]).sum()),local_higher_score_lower_iou=int(((a[:,0]>a[:,1])&(a[:,2]<a[:,3]-1e-6)).sum()),
            local_higher_score_higher_iou=int(((a[:,0]>a[:,1])&(a[:,2]>a[:,3]+1e-6)).sum()))
    # Exactly two new scores; old fixed rows are read and verified, not a new grid.
    groups=read(d['index']['h600']['scene_groups']['path'])['scene_groups']; blocks=collections.defaultdict(list)
    for i,s in enumerate(stems): blocks[groups[s]].append(i)
    draws=[np.ones(600,int),*scene_resamples([blocks[g] for g in sorted(blocks)],600,300)]
    for _,te in GroupKFold(5).split(stems,groups=[groups[s] for s in stems]):
        w=np.zeros(600,int); w[te]=1; draws.append(w)
    tables={}; scores={}; sizes={}
    for n in ['V10','V10Local-A','V10Local-B','Replace-A','Replace-B']:
        check_time(); pred={s:preds[n][s] for s in stems}
        score=metrics(gt,pred) if n.startswith('Replace') else read(SRC/'scores'/f'{n}.json')['metrics']
        rank,count,size=rank_diagnostics(gt,pred,dims); table=weighted_metrics(rank,count,draws)
        assert max(abs(table[0,j]-score[k]) for j,k in enumerate(KEYS))<1e-12
        scores[n]=score; tables[n]=table; sizes[n]=size
        if n.startswith('Replace'):
            write_predictions(OUT/'predictions'/f'{n}.json.gz',pred); jsave(OUT/'scores'/f'{n}.json',dict(metrics=score,area_restricted=size))
    pairs={}; gates={}
    for mode in ('A','B'):
        name='Replace-'+mode
        for ref in ['V10','V10Local-'+mode]:
            delta=100*(tables[name]-tables[ref]); pairs[name+' minus '+ref]=dict(point_pp=delta[0],ci95_pp=np.quantile(delta[1:301],[.025,.975],axis=0).T,scene_fold_pp=delta[301:,0])
        pair=pairs[name+' minus V10']; th=ORIGINAL['admission']; class_delta={c:100*(v['AP50-95']-scores['V10']['per_class'][c]['AP50-95']) for c,v in scores[name]['per_class'].items()}
        novel=int(coverage['Local-'+mode+'-pre']['new_vs_union'][1])
        sm=int(sum(v[1] for v in coverage[name]['by_size'][:2])-sum(v[1] for v in coverage['V10']['by_size'][:2]))
        checks=dict(map_gain=pair['point_pp'][0]>=th['map_delta_pp'],ci_positive=pair['ci95_pp'][0,0]>0,
            new_visual_candidates=novel>=th['new_raw_union_gt_at_75'],sm_coverage=sm>=th['small_medium_coverage75_net'],
            classes=sum(v>0 for v in class_delta.values())>=th['positive_classes'],folds=sum(pair['scene_fold_pp']>0)>=th['positive_scene_folds'],
            high_iou=not(any(pair['ci95_pp'][j,1]<0 for j in (3,4)) or all(pair['point_pp'][j]<0 for j in (3,4))))
        gates[mode]=dict(checks={k:bool(v) for k,v in checks.items()},research_admission=bool(all(checks.values())),
            class_delta_pp=class_delta,small_medium_coverage75_net=sm,unchanged_local_novelty75=novel,production_authorized=False)
    jsave(OUT/'results.json',dict(keys=KEYS,scores={n:{k:v[k] for k in KEYS} for n,v in scores.items()},pairs=pairs,gates=gates,
        area_restricted=sizes,coverage=coverage,confidence=csummary,mechanism=mechanism,nms_competition=suppressed,
        seconds=time.monotonic()-START,cpu_only=True,original_evaluation_sha256=sha(SRC/'evaluation.json'),
        limitations='Post-result authorized two-case mechanism review; historical H600 selection persists. Descriptive max-IoU and cluster-local geometry are not calibrated confidence or causal AP decomposition. No new detector outputs.'))
    print('Two-case supplementary review completed',time.monotonic()-START,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=2): main()
