"""CPU trace of one frozen H600 recipe. No recipe scoring/search or GT-selected outputs."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import argparse,json,sys,time,resource
from pathlib import Path
import numpy as np


def main(a):
    start=time.monotonic();cpu=time.process_time();root=a.root;os.chdir(root);sys.path.insert(0,str(root))
    import joblib
    import r15_score as P
    import r38_r39_evaluate as E
    from research.r45 import evaluate as Ev
    from research import rpsb_final60_pool as C
    from research.r44_production import fusion as F
    from postproc_eval import fuse,CUTOFF
    from e05_competition_eval import Box,valid_box,top_predictions
    from r9_cpu.d2_rt_duplicates_lib import nms
    from r9_cpu.util import same_class_iou
    import ensemble_boxes.ensemble_boxes_wbf as W
    a.out.mkdir(parents=True,exist_ok=False)
    old=root/'runs/ops/rpsb-final60-pool-20261208/attempt-06/results';m=P.read(old/'manifest.json')
    recipe,_=Ev.frozen_assets(root);spec=P.read(root/'mmd_r38_r39_v16.json')
    stems=[p.stem for p in Ev.validation_images(Ev.checked(root,spec['manifest']),root)];truth,_=E.truth_inputs(root,spec,stems)
    folds=P.read(Ev.checked(root,spec['folds']))['folds'];fold={r['stem']:i for i,rs in enumerate(folds) for r in rs}
    base=root/'runs/ops/ecdet-closeout-fusion-20261210/results';name='V36-dual22-addRGB2-ECDet2';result=P.read(base/name/'result.json');job=result['job']
    finalpath=base/name/'predictions.json.gz'
    if C.sha(finalpath)!=result['prediction_sha256']:raise ValueError('frozen final changed')
    saved=E.unpack(P.read(finalpath));sources={}
    for f,h in m['source_sha256'].items():
        if C.sha(root/f)!=h:raise ValueError('frozen source changed: '+f)
    sources.update(m['source_sha256'])
    records,extras=Ev.source_records(root,spec)
    raw={};post={};weights={}
    def load(n,rec,nms_iou=None):
        rr=dict(rec);rr.pop('nms',None);raw[n]=Ev.load_bank(root,rr,stems)
        cut=rec.get('nms') if nms_iou is None else nms_iou
        post[n]={s:nms(raw[n][s],cut) for s in stems} if cut is not None else raw[n]
        sources['input:'+n]={'path':rec['path'],'sha256':rec['sha256'],'parent_nms':cut}
    for r in records:load(r['name'],r);weights[r['name']]=float(r['weight'])
    ctx,method=C.CTX['V36'];cfg=recipe['contexts'][ctx]
    for n,w in cfg['additions'].items():load(n,m['inputs'][n],cfg['c4_nms'] if n=='C4' else .7);weights[n]=float(w)
    # Native injection uses a distinct NMS90 C4 view; cache retains pre-NMS rows.
    native_c4=raw.get('C4') or Ev.load_bank(root,{k:v for k,v in m['inputs']['C4'].items() if k!='nms'},stems)
    native_best=raw.get('Best') or Ev.load_bank(root,{k:v for k,v in m['inputs']['Best'].items() if k!='nms'},stems)
    for n,w in job['r45']:
        rec=m['inputs'][n]
        # Existing plan contains original candidate identity; prepared NMS banks below are frozen.
        prepared=root/'runs/ops/r45-joint-production-20261207/attempt-02/results/prepared'/f'{n}-nms70.json.gz'
        if C.sha(prepared)!=rec['cache_sha256']:raise ValueError('R45 prepared candidate changed')
        post[n]=E.unpack(P.read(prepared));raw[n]=post[n];weights[n]=float(w)
        sources['input:'+n]={'prepared':str(prepared),'sha256':rec['cache_sha256'],'earliest_available':'already NMS70; pre-NMS not traced'}
    for n,w in job['family']:
        if n=='RGB':
            rec=m['inputs'][n];bank=P.read_candidate_rows(Ev.checked(root,rec),stems);sources['input:'+n]=rec
        elif n=='ECDet':
            p=root/'runs/research/ecdet_x_migration_20261209/formal-final-20261209a/final_export/final_ema_h600_raw_top300.json'
            expected=P.read(base/'plan.json')['ecdet_raw_sha256']
            if C.sha(p)!=expected:raise ValueError('ECDet raw changed')
            bank=E.unpack(P.read(p)['rows']);sources['input:'+n]={'path':str(p),'sha256':expected}
        else:raise ValueError(n)
        raw[n]=bank;post[n]={s:nms([b for b in bank[s] if b.confidence>=.001],.7) for s in stems};weights[n]=float(w)
    heads=[joblib.load(Ev.checked(root,r)) for r in spec['heads']]
    names=list(weights);ww=list(weights.values());total=sum(ww)
    stage_names=['available_input','parent_policy','wbf_prefilter','wbf_coordinates','fused_valid_cutoff','fused_pre200','expanded_pool','quality_rank','quality_nms90','final_cutoff','final_top100']
    thresholds=(.75,.90,.95);stats={str(t):{'coverage':{n:0 for n in stage_names},'transitions':{n:{'lost':0,'gained':0} for n in stage_names[1:]},'terminal_loss':{n:0 for n in stage_names[1:]},'input_covered_final_missing':0,'coordinate_loss':0,'coordinate_loss_with_multi_gt_cluster':0,'coordinate_loss_with_repeated_source':0} for t in thresholds}
    rowsfile=(a.out/'gt-stages.jsonl').open('w');parity={'images':0,'max_coordinate_difference':0.,'max_score_difference':0.};counts={n:0 for n in stage_names};cluster_counts={'total':0,'multi_member':0};times=[]
    def box(r):
        x1,y1,x2,y2=r[4:];return Box(int(r[0]),((x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1),min(float(r[1]),1.))
    for si,s in enumerate(stems):
        tick=time.monotonic();gt=truth[s];per=[post[n][s] for n in names]
        # Reuse R23 exact trace algorithm and upstream native association/coordinate operators.
        filtered=W.prefilter_boxes([[list(np.clip(b.xyxy,0,1)) for b in rs] for rs in per],[[b.confidence for b in rs] for rs in per],[[b.category for b in rs] for rs in per],np.array(ww),.001)
        allrows=[];members=[];member_sources=[];pref=[]
        for rs in filtered.values():
            clusters=[];weighted=np.empty((0,8))
            pref.extend(box(r) for r in rs)
            for r in rs:
                ix,_=W.find_matching_box_fast(weighted,r,.75)
                if ix<0:clusters.append([r.copy()]);weighted=np.vstack((weighted,r.copy()))
                else:clusters[ix].append(r);weighted[ix]=W.get_weighted_box(clusters[ix],'avg')
            for j,c in enumerate(clusters):weighted[j,1]=weighted[j,1]*min(len(ww),len(c))/np.array(ww).sum()
            allrows.extend(weighted);members.extend([[box(r) for r in c] for c in clusters]);member_sources.extend([[int(r[3]) for r in c] for c in clusters])
        allrows=np.asarray(allrows);order=allrows[:,1].argsort()[::-1];fused=[box(allrows[j]) for j in order];members=[members[j] for j in order];member_sources=[member_sources[j] for j in order]
        expected=fuse(per,.75,ww)
        if fused!=expected:raise ValueError('trace changed native WBF output: '+s)
        valid=sorted([b for b in fused if valid_box(b) and b.confidence>CUTOFF],key=lambda b:-b.confidence)
        pool,kinds=F.make_pool(fused,nms(native_c4[s],.9),nms(native_best[s],.7),total,cfg['best_weight'])
        x=F.pool_features(pool,post['R6'][s],post['R7'][s],kinds,method);u=heads[fold[s]].predict(x)
        ranked=[Box(b.category,b.xywh,float(np.sqrt(b.confidence*np.clip(v,.001,1)))) for b,v in zip(pool,u)]
        suppressed=nms(ranked,.9);cut=[b for b in suppressed if b.confidence>CUTOFF];final=top_predictions(cut)
        if len(final)!=len(saved[s]) or any(b.category!=z.category for b,z in zip(final,saved[s])):raise ValueError('final candidate membership changed: '+s)
        cd=max((max(abs(x-y) for x,y in zip(b.xywh,z.xywh)) for b,z in zip(final,saved[s])),default=0);sd=max((abs(b.confidence-z.confidence) for b,z in zip(final,saved[s])),default=0)
        if cd>1e-7 or sd>1e-7:raise ValueError('material final replay difference: '+s)
        parity['images']+=1;parity['max_coordinate_difference']=max(parity['max_coordinate_difference'],cd);parity['max_score_difference']=max(parity['max_score_difference'],sd)
        stages=[sum([raw[n][s] for n in names],[]),sum(per,[]),pref,fused,valid,valid[:200],pool,ranked,suppressed,cut,final]
        qs=np.stack([E.quality(gt,bs) for bs in stages]);gt_count=len(gt)
        for n,bs in zip(stage_names,stages):counts[n]+=len(bs)
        cluster_counts['total']+=len(members);cluster_counts['multi_member']+=sum(len(cs)>1 for cs in members)
        # Per-cluster measurements only where any member reaches high IoU; no Oracle output construction.
        cq=[same_class_iou(gt,cs) for cs in members]
        for t in thresholds:
            stat=stats[str(t)];covered=qs>=t
            for j,n in enumerate(stage_names):stat['coverage'][n]+=int(covered[j].sum())
            for j,n in enumerate(stage_names[1:],1):stat['transitions'][n]['lost']+=int((covered[j-1]&~covered[j]).sum());stat['transitions'][n]['gained']+=int((~covered[j-1]&covered[j]).sum())
            missing=covered[0]&~covered[-1];stat['input_covered_final_missing']+=int(missing.sum())
            for g in np.where(missing)[0]:
                last=int(np.where(covered[:,g])[0][-1]);stat['terminal_loss'][stage_names[last+1]]+=1
            coord=covered[2]&~covered[3];stat['coordinate_loss']+=int(coord.sum())
            collision=np.zeros(gt_count,bool);repeat=np.zeros(gt_count,bool)
            for j,mat in enumerate(cq):
                hit=(mat>=t).any(0)
                if hit.sum()>1:collision|=hit
                if len(set(member_sources[j]))<len(member_sources[j]):repeat|=hit
            stat['coordinate_loss_with_multi_gt_cluster']+=int((coord&collision).sum());stat['coordinate_loss_with_repeated_source']+=int((coord&repeat).sum())
        for g in range(gt_count):rowsfile.write(json.dumps({'image':s,'gt':g,'class':gt[g].category,'iou_by_stage':dict(zip(stage_names,map(float,qs[:,g])))})+'\n')
        times.append(time.monotonic()-tick)
        if (si+1)%100==0:print(json.dumps({'images':si+1,'wall_s':time.monotonic()-start}),flush=True)
        if time.process_time()-cpu>1180:raise TimeoutError('CPU budget')
    rowsfile.close()
    report={'recipe':name,'job':job,'reference_h600_map':result['metrics']['mAP50-95'],'stems':len(stems),'gt':sum(map(len,truth.values())),
        'cutoff':CUTOFF,'weights':weights,'total_weight':total,'statistics':stats,'candidate_counts':counts,'cluster_counts':cluster_counts,'parity':parity,
        'cpu_s':time.process_time()-cpu,'wall_s':time.monotonic()-start,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'cuda_visible_devices':os.environ['CUDA_VISIBLE_DEVICES'],'script_sha256':C.sha(Path(__file__)),'sources':sources,'reference_predictions':{'path':str(finalpath),'sha256':result['prediction_sha256']},
        'interpretation':'GT-wise same-class coverage, not AP/recall or realizable gain. terminal loss uses last covered stage for input-covered/final-missing GT, no double counting. WBF association and averaging coupled; collision/repeated-source subsets overlap. R45 earliest inputs already NMS70.'}
    (a.out/'summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ('sources','statistics')}),flush=True);print(json.dumps(stats),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/home/luqie/projects/mmd'));p.add_argument('--out',type=Path,required=True);main(p.parse_args())
