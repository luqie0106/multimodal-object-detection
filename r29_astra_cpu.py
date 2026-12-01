"""Bounded H600 CPU diagnostics, preflight, and post-GPU evaluation for R29."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '2'
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
from e05_competition_eval import read_labels, score_competition
from r24_data import read, save, sha, unpack, packed, write_predictions, image_path
from r29_astra_core import windows, select_views, accepted, best_quality, nms, box, restore, rejection

CFG = read('r29_astra_protocol.json')
OUT = Path(CFG['output'])
KEYS = ['mAP50-95','AP50','AP75','AP90','AP95']


def jsave(path, obj):
    save(path, json.loads(json.dumps(obj, default=lambda v: v.tolist() if isinstance(v,np.ndarray) else v.item())))


def metrics(gt, pred):
    s = score_competition(gt,pred)
    return dict(s, AP50=s['mAP50'], AP90=s['by_iou']['0.90'], AP95=s['by_iou']['0.95'])


def public():
    p = Path(CFG['public_data'])
    man = read(p/'manifest.json')
    stems = man['holdout']
    assert len(stems)==600 and len(set(stems))==600
    assert sha(p/'baseline.json.gz')==CFG['reference_sha256']
    base,gt = unpack(read(p/'baseline.json.gz')),unpack(read(p/'truth.json.gz'))
    assert set(base)==set(gt)==set(stems) and sum(map(len,gt.values()))==4028
    return man,base,gt


def parent():
    recipe = read(CFG['recipe'])
    p = Path(recipe['reference_report']).parent/'candidates.json.gz'
    assert sha(p)==recipe['deimv2']['candidate_sha256']
    return unpack(read(p)),p


def raw_banks():
    """All existing H600 raw banks declared by R14 + completed R15/R22 banks.

    Do not NMS: strict novelty means no existing same-class box met the IoU threshold.
    One file at a time; no Oracle coordinate/score replacement.
    """
    index=read('docs/MMD_R14_assets.json'); seen=set()
    for asset in index['train1400_assets'] + index['other_existing_candidates']:
        rec=asset.get('candidate')
        if not rec: continue
        if not Path(rec['path']).is_file():
            yield asset['id'],None,dict(path=rec['path'],unavailable=True)
            continue
        selector=asset.get('json_selector')
        key=(rec['path'],selector)
        if key in seen: continue
        seen.add(key)
        assert sha(rec['path'])==rec['sha256']
        raw=read(rec['path'])
        for part in (selector or '').split('.'):
            if part: raw=raw[part]
        yield asset['id'],unpack(raw),dict(path=rec['path'],sha256=rec['sha256'],selector=selector)
    paths = list(Path('runs/val/mmd-r15-jobs/job-20261129-003315').glob('*/best/candidates.json.gz'))
    paths += list(Path('runs/val/mmd-r15-jobs/job-20261129-003315').glob('*/final/candidates.json.gz'))
    paths += [Path('runs/ops/r22-hires-probe')/n/'export/candidates.json.gz' for n in ('best1280','final1280')]
    for p in sorted(set(paths)):
        if p.is_file():
            yield str(p.parent),unpack(read(p)),dict(path=str(p),sha256=sha(p))


def quant(v):
    return dict(zip(['p10','p50','p90'],np.quantile(v,[.1,.5,.9]).tolist())) if len(v) else None


def prepare():
    t=time.monotonic(); man,base,gt=public(); par,parpath=parent()
    assert not (OUT/'diagnostics.json').exists(), 'Completed preparation is immutable'
    stems=man['holdout']; plan={}; objects=[]; mods=Counter(); image_hashes={}
    for s in stems:
        p=image_path(CFG['data_root'],s)
        labels,_=read_labels(Path(CFG['data_root'])/'labels'/f'{s}.txt')
        assert labels==gt[s], s
        image_hashes[s]=sha(p)
        with Image.open(p) as im:
            im=im.convert('RGB'); assert list(im.size)==man['dims'][s]
            selection=select_views(im,par[s],CFG)
            plan[s]=dict(size=list(im.size),path=str(p),sha256=image_hashes[s],windows=windows(im.size,CFG),**selection)
        for mod in ('infrared','depth'):
            mp=Path(CFG['data_root'])/mod/(s+p.suffix)
            if not mp.exists():
                found=[Path(CFG['data_root'])/mod/(s+ext) for ext in ('.png','.jpg','.jpeg')]
                mp=next((v for v in found if v.exists()),mp)
            if mp.exists():
                with Image.open(mp) as mi: mods[f'{mod}:{mi.size}:{mi.mode}']+=1
            else: mods[f'{mod}:missing']+=1
        qb,near=best_quality(base[s],gt[s]); qp,_=best_quality(par[s],gt[s])
        w,h=man['dims'][s]
        for j,b in enumerate(gt[s]):
            xy=np.asarray(b.xyxy)*[w,h,w,h]; wh=xy[2:]-xy[:2]; eff=wh*CFG['input_size']/np.array([w,h])
            region_ok=[]
            for win in plan[s]['windows']:
                region_ok.append(accepted(xy-np.array(win)[[0,1,0,1]],win,[w,h],CFG))
            err=(np.asarray(near[j].xyxy)-b.xyxy)*[w,h,w,h] if near[j] and qb[j]>=.5 else None
            objects.append(dict(stem=s,j=j,category=b.category,band=int(np.sqrt(wh.prod())>=32)+int(np.sqrt(wh.prod())>=96),
                wh=wh.tolist(),effective_wh=eff.tolist(),effective_letterbox_wh=(wh*1024/max(w,h)).tolist(),
                q_base=qb[j],q_parent=qp[j],q_union=0.,edge_error=err.tolist() if err is not None else None,
                crop_A=any(region_ok),crop_B=any(region_ok[k] for k in selection['selected']),
                crop_candidate_only=any(region_ok[k] for k in selection['candidate_only'])))
    # Region plan is saved before loading raw-union diagnostics; planner never accepts GT.
    save(OUT/'plan.json',plan)
    grouped=defaultdict(list)
    for row in objects: grouped[row['stem']].append(row)
    sources=[]
    for name,bank,src in raw_banks():
        if bank is None:
            sources.append(dict(id=name,**src)); continue
        assert set(bank)==set(stems),name
        for s in stems:
            q,_=best_quality(bank[s],gt[s])
            for row,v in zip(grouped[s],q): row['q_union']=max(row['q_union'],float(v))
        sources.append(dict(id=name,**src,rows=sum(map(len,bank.values()))))
    # Always include the frozen primary, even if an archive has a nonstandard final folder name.
    for row in objects: row['q_union']=max(row['q_union'],row['q_parent'])
    bands={}
    for band,name in enumerate(('small','medium','large')):
        rr=[r for r in objects if r['band']==band]
        q=np.array([r['q_base'] for r in rr]); u=np.array([r['q_union'] for r in rr])
        err=np.array([r['edge_error'] for r in rr if r['edge_error'] is not None]).reshape(-1,4)
        bands[name]=dict(n=len(rr),native_width=quant([r['wh'][0] for r in rr]),native_height=quant([r['wh'][1] for r in rr]),
            effective_width=quant([r['effective_wh'][0] for r in rr]),effective_height=quant([r['effective_wh'][1] for r in rr]),
            effective_min_below16=sum(min(r['effective_wh'])<16 for r in rr),
            base_covered_at_50_75_90_95=[int((q>=v).sum()) for v in (.5,.75,.9,.95)],
            union_covered_at_50_75_90_95=[int((u>=v).sum()) for v in (.5,.75,.9,.95)],
            abs_edge_error_px=quant(abs(err).ravel()),signed_edge_error_mean_px=err.mean(0).tolist() if len(err) else None,
            region_eligible={k:sum(r[k] for r in rr) for k in ('crop_A','crop_B','crop_candidate_only')},
            union_missed50=dict(n=int((u<.5).sum()),**{k:sum(r[k] and r['q_union']<.5 for r in rr) for k in ('crop_A','crop_B','crop_candidate_only')}))
    sc=metrics(gt,base); assert abs(sc['mAP50-95']-CFG['reference_map'])<1e-12
    save(OUT/'baseline_score.json',sc)
    jsave(OUT/'objects.json.gz',objects)
    jsave(OUT/'diagnostics.json',dict(images=600,gt=4028,scenes=len({man['scenes'][s] for s in stems}),
        dimensions=dict(Counter('x'.join(map(str,man['dims'][s])) for s in stems)),modalities=dict(mods),bands=bands,
        sources=sources,raw_union_scope='R14 train1400 assets (including alternate RF) plus completed R15 best/final and R22 1280; manifest lists exact scope, not hypothetical all checkpoints',
        plan_sha256=sha(OUT/'plan.json'),config_sha256=sha('r29_astra_protocol.json'),seconds=time.monotonic()-t,
        baseline_sha256=CFG['reference_sha256'],parent_sha256=sha(parpath),cpu_only=True))
    print('H600 CPU preparation complete',flush=True)


def evaluate():
    from postproc_eval import fuse, submit
    from r4b_evaluate import rank_diagnostics,scene_resamples
    from r9_validate_cpu import weighted_metrics
    import r14_astra_research as R
    from sklearn.model_selection import GroupKFold
    assert not (OUT/'evaluation.json').exists(), 'Completed fixed matrix is immutable'
    man,base,gt=public(); par,_=parent(); plan=read(OUT/'plan.json'); stems=man['holdout']
    diag=read(OUT/'diagnostics.json'); assert diag['config_sha256']==sha('r29_astra_protocol.json')
    assert diag['plan_sha256']==sha(OUT/'plan.json')
    infer=read(OUT/'inference/index.json'); assert infer['images']==600 and infer['config_sha256']==sha('r29_astra_protocol.json')
    local={k:{} for k in ('A','B')}; raw={k:{} for k in ('A','B')}; edge_counts=Counter(); edge_quality=Counter()
    for s in stems:
        p=OUT/'inference'/f'{s}.json.gz'; assert sha(p)==infer['shards'][s]
        data=read(p)
        for k,ids in [('A',range(4)),('B',plan[s]['selected'])]:
            raw[k][s]=sum((unpack({'s':data['views'][str(i)]['accepted']})['s'] for i in ids),[])
            local[k][s]=nms(raw[k][s],CFG['nms_iou'])
        for view,v in data['views'].items():
            edge_counts.update(v['counts']); win=plan[s]['windows'][int(view)]; w,h=win[2]-win[0],win[3]-win[1]
            for row in v['raw']:
                cat,*values=row; xy,score=values[:4],values[4]
                if score<CFG['candidate_floor']: continue
                clipped=np.clip(xy,0,[w,h,w,h]); reason=rejection(clipped,win,plan[s]['size'],CFG)
                if reason!='artificial_edge': continue
                b=box(cat,restore(clipped,win,plan[s]['size']),score)
                if b is None: continue
                q,_=best_quality(gt[s],[b]); edge_quality['edge_rows']+=1
                edge_quality['edge_max_iou50']+=int(q[0]>=.5); edge_quality['edge_max_iou75']+=int(q[0]>=.75)
    d=R.load(); d['banks']['W']=par
    names,weights=R.components(d,dict(Y=3.5,R=2,D=2,F=4)); names+=['W']; weights+=[4]
    cases={'V10':base,'Full':{s:submit(nms(par[s],.7),0) for s in stems}}
    for mode in ('A','B'):
        cases[f'Local-{mode}']={s:submit(local[mode][s],0) for s in stems}
        cases[f'FullLocal-{mode}']={s:submit(nms(par[s]+local[mode][s],.7),0) for s in stems}
        joined={}
        for s in stems:
            per=[R.nms(d['banks'][n][s],.7) if n in ('F','W') else d['banks'][n][s] for n in names]
            identity=submit(fuse(per,.75,weights),0)
            assert identity==base[s],s
            joined[s]=submit(fuse(per+[local[mode][s]],.75,weights+[CFG['local_weight']]),0)
        cases[f'V10Local-{mode}']=joined
    blocks=defaultdict(list)
    # rank_diagnostics uses prediction insertion order; enforce one common order.
    ordered=stems
    cases={name:{s:pred[s] for s in ordered} for name,pred in cases.items()}
    for i,s in enumerate(ordered): blocks[man['scenes'][s]].append(i)
    draws=[np.ones(600,int),*scene_resamples([blocks[g] for g in sorted(blocks)],600,CFG['bootstrap'])]
    for _,te in GroupKFold(5).split(ordered,groups=[man['scenes'][s] for s in ordered]):
        w=np.zeros(600,int); w[te]=1; draws.append(w)
    tables={}; result={}; object_rows=read(OUT/'objects.json.gz'); bystem=defaultdict(list)
    for r in object_rows: bystem[r['stem']].append(r)
    for name,pred in cases.items():
        sc=metrics(gt,pred); rank,count,size=rank_diagnostics(gt,pred,man['dims']); table=weighted_metrics(rank,count,draws)
        assert max(abs(table[0,j]-sc[k]) for j,k in enumerate(KEYS))<1e-12,name
        tables[name]=table; write_predictions(OUT/'predictions'/f'{name}.json.gz',pred)
        jsave(OUT/'scores'/f'{name}.json',dict(metrics=sc,area_restricted=size))
        cover=np.zeros((3,4),int)
        for s in stems:
            q,_=best_quality(pred[s],gt[s])
            for r,v in zip(bystem[s],q): cover[r['band']]+=np.array([v>=t for t in (.5,.75,.9,.95)],int)
        result[name]=dict(metrics={k:sc[k] for k in KEYS},coverage_by_size=cover,rows=sum(map(len,pred.values())))
    novelty={}
    for mode in ('A','B'):
        counts=Counter(); bysize=np.zeros((3,4),int)
        for s in stems:
            q,_=best_quality(local[mode][s],gt[s]); final,_=best_quality(cases[f'V10Local-{mode}'][s],gt[s])
            for r,v,f in zip(bystem[s],q,final):
                for t in (.5,.75,.9,.95):
                    counts[f'new_vs_raw_union_{t}']+=int(v>=t and r['q_union']<t)
                    counts[f'new_vs_v10_{t}']+=int(v>=t and r['q_base']<t)
                    counts[f'new_union_survived_fusion_{t}']+=int(v>=t and r['q_union']<t and f>=t)
                bysize[r['band']]+=np.array([v>=t and r['q_union']<t for t in (.5,.75,.9,.95)],int)
        # At .5, surplus GT-associated detections are duplicate opportunities, not false-positive AP labels.
        duplicate={}
        for stage,bank in [('pre_nms',raw[mode]),('post_nms',local[mode])]:
            associated=unique=background=0
            for s in stems:
                q,_=best_quality(gt[s],bank[s]); qg,_=best_quality(bank[s],gt[s])
                associated+=int((q>=.5).sum()); unique+=int((qg>=.5).sum()); background+=int((q<.5).sum())
            duplicate[stage]=dict(associated_detections=associated,covered_gt=unique,surplus=max(0,associated-unique),background_or_low_iou=background)
        novelty[mode]=dict(counts=counts,by_size=bysize,duplicates=duplicate)
    pairs={}
    for a,b in [('FullLocal-A','Full'),('FullLocal-B','Full'),('V10Local-A','V10'),('V10Local-B','V10'),('V10Local-B','V10Local-A')]:
        delta=100*(tables[a]-tables[b]); pairs[a+' minus '+b]=dict(point_pp=delta[0],ci95_pp=np.quantile(delta[1:301],[.025,.975],axis=0).T,scene_fold_pp=delta[301:,0])
    gates={}
    for mode in ('A','B'):
        name=f'V10Local-{mode}'; pair=pairs[name+' minus V10']; th=CFG['admission']
        class_gain={c:100*(read(OUT/'scores'/f'{name}.json')['metrics']['per_class'][c]['AP50-95']-
            read(OUT/'scores/V10.json')['metrics']['per_class'][c]['AP50-95']) for c in sc['per_class']}
        checks=dict(map_gain=pair['point_pp'][0]>=th['map_delta_pp'],ci_positive=pair['ci95_pp'][0,0]>th['ci_lower_pp'],
            new_visual_candidates=novelty[mode]['counts']['new_vs_raw_union_0.75']>=th['new_raw_union_gt_at_75'],
            sm_coverage=sum(result[name]['coverage_by_size'][:2,1]-result['V10']['coverage_by_size'][:2,1])>=th['small_medium_coverage75_net'],
            classes=sum(v>0 for v in class_gain.values())>=th['positive_classes'],
            folds=sum(pair['scene_fold_pp']>0)>=th['positive_scene_folds'],
            high_iou=not(any(pair['ci95_pp'][j,1]<0 for j in (3,4)) or all(pair['point_pp'][j]<0 for j in (3,4))))
        gates[mode]=dict(checks={k:bool(v) for k,v in checks.items()},research_admission=bool(all(checks.values())),
                         class_delta_pp=class_gain,production_authorized=False)
    cost=dict(measured_index_seconds=infer['seconds'],measured_peak_reserved_bytes=infer['peak_reserved_bytes'],
              planned_A_local_forwards=2400,planned_B_local_forwards=1200,full_control_forwards=600)
    for mode in ('A','B'):
        cost[mode+'_local_seconds']=sum(v['seconds'] for v in infer['timing'] if v['view']>=0 and
            (mode=='A' or v['view'] in plan[v['stem']]['selected']))
        cost[mode+'_map_pp_per_added_gpu_minute']=float(pairs[f'V10Local-{mode} minus V10']['point_pp'][0]/max(cost[mode+'_local_seconds']/60,1e-9))
    jsave(OUT/'evaluation.json',dict(results=result,pairs=pairs,novelty=novelty,edge_counts=edge_counts,edge_quality=edge_quality,keys=KEYS,gates=gates,cost=cost,
        caveat='GT max-IoU coverage is not one-to-one recall/AP. Fixed-prediction scene CI excludes historical H600/Best87 selection. No label-generated crops.'))
    print('Frozen R29 evaluation complete',flush=True)


def verify_scoring():
    """One baseline replay and scorer/order contract, before any new GPU candidates."""
    from postproc_eval import fuse,submit
    from r4b_evaluate import rank_diagnostics
    from r9_validate_cpu import weighted_metrics
    import r14_astra_research as R
    man,base,gt=public(); par,_=parent(); d=R.load(); d['banks']['W']=par
    names,weights=R.components(d,dict(Y=3.5,R=2,D=2,F=4)); names+=['W']; weights+=[4]
    for s in man['holdout']:
        per=[R.nms(d['banks'][n][s],.7) if n in ('F','W') else d['banks'][n][s] for n in names]
        assert submit(fuse(per,.75,weights),0)==base[s],s
    ordered={s:base[s] for s in man['holdout']}; rank,count,size=rank_diagnostics(gt,ordered,man['dims'])
    table=weighted_metrics(rank,count,[np.ones(600,int)]); score=metrics(gt,ordered)
    assert max(abs(table[0,j]-score[k]) for j,k in enumerate(KEYS))<1e-12
    assert abs(score['mAP50-95']-CFG['reference_map'])<1e-12
    jsave(OUT/'scoring_contract.json',dict(passed=True,images=600,identity_exact=True,metrics={k:score[k] for k in KEYS},area_restricted=size,
        config_sha256=sha('r29_astra_protocol.json'),source_sha256=sha(__file__)))
    print('V10 complete replay and scoring contract passed',flush=True)


def fixture_check():
    """Exercise the complete evaluator with explicitly synthetic empty crop outputs.

    An empty added family only rescales WBF scores. This is an engineering check,
    never evidence for a crop detector. All outputs are segregated from real runs.
    """
    import shutil
    global OUT
    original=OUT; OUT=original/'cpu-fixture'
    assert not OUT.exists(), 'Preserve earlier fixture checks'
    OUT.mkdir(parents=True)
    for n in ('plan.json','diagnostics.json','objects.json.gz'):
        shutil.copy2(original/n,OUT/n)
    plan=read(OUT/'plan.json'); shards={}; timing=[]
    for s,r in plan.items():
        path=OUT/'inference'/f'{s}.json.gz'
        save(path,dict(synthetic_fixture=True,views={str(i):dict(raw=[],accepted=[],counts={}) for i in range(4)}))
        shards[s]=sha(path)
        timing.extend(dict(stem=s,view=i,seconds=.0001) for i in range(4))
    save(OUT/'inference/index.json',dict(images=600,shards=shards,config_sha256=sha('r29_astra_protocol.json'),
        synthetic_fixture=True,seconds=0,peak_reserved_bytes=0,timing=timing))
    evaluate()
    e=read(OUT/'evaluation.json')
    assert e['results']['Local-A']['rows']==e['results']['Local-B']['rows']==0
    assert all(not row['research_admission'] for row in e['gates'].values())
    assert unpack(read(OUT/'predictions/FullLocal-A.json.gz'))==unpack(read(OUT/'predictions/Full.json.gz'))
    assert unpack(read(OUT/'predictions/FullLocal-B.json.gz'))==unpack(read(OUT/'predictions/Full.json.gz'))
    save(original/'evaluation_contract.json',dict(passed=True,cpu_only=True,synthetic_fixture=True,
        cases=8,empty_crop_identity=True,source_sha256=sha(__file__),not_detector_evidence=True))
    print('Synthetic complete evaluation pipeline passed',flush=True)


def main():
    p=argparse.ArgumentParser(); p.add_argument('phase',choices=['prepare','evaluate','verify_scoring','fixture_check']); a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    save(OUT/f'source-{a.phase}-{time.time_ns()}.json',dict(files={str(p):sha(p) for p in [*Path('.').glob('r29_astra_*'),Path('e05_competition_eval.py'),Path('postproc_eval.py'),Path('r24_data.py')] if p.is_file()}))
    globals()[a.phase]()


if __name__=='__main__': main()
