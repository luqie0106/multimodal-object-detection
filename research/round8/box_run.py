"""Window CPU lineage investigation of cached parents. Generic --inputs adapter.

Large aligned per-GT, residual, cluster and detection tables stay in ignored runs.
No score fitting, parameter selection, detector inference or new production arm.
"""
import os,sys
from pathlib import Path
if os.name!='nt' or not __debug__: raise RuntimeError('Windows CPU with assertions required')
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import argparse,gzip,json,time,gc
from collections import Counter,defaultdict
import numpy as np,psutil,joblib
from threadpoolctl import threadpool_info,threadpool_limits
import r15_score as P
import r38_r39_evaluate as E
from r38_r39_credit import credited
from r9_cpu.d2_rt_duplicates_lib import nms
from r9_cpu.util import iou_matrix
from e05_competition_eval import CLASSES,iou
from postproc_eval import fuse,CUTOFF
from research.round8.box_api import trace,quality,pretop,greedy
from research.round8.box_metrics import localization,_summary

TS=(.5,.75,.9,.95)

def guard():
    assert 'torch' not in sys.modules
    assert psutil.Process().nice()==psutil.BELOW_NORMAL_PRIORITY_CLASS
    if psutil.virtual_memory().available<2*2**30: raise RuntimeError('Yield CPU investigation: <2GiB available')

def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);P.write(path,obj)

def transitions(a,b):
    return {str(t):dict(gained=int(((a<t)&(b>=t)).sum()),lost=int(((a>=t)&(b<t)).sum())) for t in TS}

def pair_counts(a,b,mask):
    return {str(t):dict(left_only=int((mask&(a>=t)&(b<t)).sum()),right_only=int((mask&(a<t)&(b>=t)).sum()),both=int((mask&(a>=t)&(b>=t)).sum()),neither=int((mask&(a<t)&(b<t)).sum())) for t in TS}

def run(args):
    started=time.monotonic();out=args.output;out.mkdir(parents=True,exist_ok=False)
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS);guard()
    desc=P.read(args.inputs); assert desc['schema']=='mmd-box-analysis-input-v1'
    study=Path(desc['study']);report=P.read(study/'report.json');assert report['exit_code']==0
    spec=P.read('mmd_r38_r39_v16.json');E.check_assets(Path('.'),spec)
    stems=[p.stem for p in E.validation_images(E.checked(Path('.'),spec['manifest']),Path('.'))]
    truth,dims=E.truth_inputs(Path('.'),spec,stems)
    r35=Path('runs/research/mmd-r35-astra/census-01/evidence/objects.json.gz')
    assert P.sha(r35)=='764924f4e80ed6c451f594a176c66b7852e8a40f642f9afbf5127f17e0d1271d'
    old_objects=P.read(r35);assert len(old_objects)==4028
    flat=[(s,j) for s in stems for j in range(len(truth[s]))]
    assert flat==[(r['stem'],r['j']) for r in old_objects]
    raw={};pins={str(r35):P.sha(r35),str(study/'report.json'):P.sha(study/'report.json'),str(args.inputs):P.sha(args.inputs)}
    for rec in desc['banks']:
        p=Path(rec['path']);assert P.sha(p)==rec['sha256'];pins[str(p)]=rec['sha256'];raw[rec['name']]=P.read_candidate_rows(p,stems)
    loc,arrays=localization(truth,raw,dims);save(out/'localization.json',loc)
    early={k:v for k,v in arrays.items() if not isinstance(v,dict)}
    for family in ('iou','residual','residual_pixels'):
        for k,v in arrays[family].items():early[family+'__'+k]=v
    np.savez_compressed(out/'localization_arrays.npz',**early)
    q={name:v for name,v in arrays['iou'].items()}
    all_names=list(raw)
    raw={k:v for k,v in raw.items() if k in [*desc['parents'],'Full','X','R7']};gc.collect()
    assert list(arrays['stems'])==[s for s,j in flat]
    q['V16_input']=np.array([r['q']['input'] for r in old_objects]);q['V16_final']=np.array([r['q']['final100'] for r in old_objects])
    records=E.baseline_streams(spec);names=[r['name'] for r in records];weights=[r['weight'] for r in records];base=[]
    for rec in records:
        reuse={'R7':'R7','XFinal':'X'}.get(rec['name'])
        b=raw[reuse] if reuse else E.asset_bank(Path('.'),rec,stems)
        base.append({s:nms(b[s],rec['nms']) for s in stems} if rec.get('nms') is not None else b)
    del b
    raw={k:v for k,v in raw.items() if k in [*desc['parents'],'Full']};gc.collect();guard()
    folds=P.read(E.checked(Path('.'),spec['folds']))['folds'];fid={r['stem']:i for i,f in enumerate(folds) for r in f}
    heads=[joblib.load(E.checked(Path('.'),r)) for r in spec['heads']]
    n6,n7=names.index('R6'),names.index('R7')
    selected=desc['parents'];nmsbanks={k:{s:nms(raw[k][s],.7) for s in stems} for k in [*selected,'Full']}
    finalbanks={}
    for label in ['V20',*[f'{p}-{b}-add4' for p in selected for b in ('V16','V20')]]:
        result_name=desc.get('result_names',{}).get(label,label)
        cached=desc.get('cached_results',{}).get(label)
        if cached:
            path=Path(cached['path']);expected=cached['sha256']
        else:
            path=study/(result_name+'.json.gz');expected=report['results'][result_name]['prediction_sha256']
        assert P.sha(path)==expected;pins[str(path)]=expected
        finalbanks[label]=E.unpack(P.read(path))
    q['V20_input']=np.zeros(4028);q['V20_final']=np.zeros(4028)
    for parent in selected:
        q[parent+'_nms']=np.zeros(4028)
    case_names=[f'{p}-{b}' for p in selected for b in ('V16','V20')]
    stages=('input','eligible','wbf','valid','pre200','static100','final100')
    cq={case:{stage:np.zeros(4028) for stage in stages} for case in case_names}
    lineage={c:Counter() for c in case_names};geometry={c:defaultdict(list) for c in case_names};counts={c:Counter() for c in case_names}
    detcounts={c:{str(t):{band:Counter() for band in ('top10','top20','all100')} for t in TS} for c in case_names}
    slices={};offset=0;replays=Counter()
    clusterfile=gzip.open(out/'clusters.jsonl.gz','wt',encoding='utf-8',compresslevel=3)
    detfile=gzip.open(out/'detections.jsonl.gz','wt',encoding='utf-8',compresslevel=3)
    try:
        for ii,s in enumerate(stems):
            if ii%50==0:guard()
            gt=truth[s];ng=len(gt);idx=slice(offset,offset+ng);gxy=np.array([b.xyxy for b in gt]).reshape(-1,4);gcats=np.array([b.category for b in gt])
            per=[b[s] for b in base];fulln=nmsbanks['Full'][s];q['V20_input'][idx]=np.maximum(q['V16_input'][idx],quality(gt,fulln));q['V20_final'][idx]=quality(gt,finalbanks['V20'][s])
            if ii<8: assert np.allclose(quality(gt,sum(per,[])),q['V16_input'][idx],rtol=0,atol=1e-14)
            for parent in selected:q[parent+'_nms'][idx]=quality(gt,nmsbanks[parent][s])
            for b in ('V16','V20'):
                old=per if b=='V16' else [*per,fulln];ww=weights if b=='V16' else [*weights,4]
                for parent in selected:
                    case=parent+'-'+b;new=nmsbanks[parent][s];pp=[*old,new];ws=[*ww,4]
                    fused,clusters=trace(pp,ws)
                    if ii<8: assert fused==fuse(pp,.75,ws),('trace parity',case,s)
                    final=finalbanks[case+'-add4'][s]
                    assert credited(fused,per[n6],per[n7],heads[fid[s]])==final,('saved final replay',case,s);replays[case]+=1
                    valid=sorted((r for r in fused if r.confidence>CUTOFF and E.P.valid_box(r)),key=lambda r:-r.confidence)
                    pre=pretop(fused);static=P.submit(fused,0)
                    rows_by_stage=dict(wbf=fused,valid=valid,pre200=pre,static100=static,final100=final)
                    cq[case]['input'][idx]=np.maximum(q[b+'_input'][idx],q[parent+'_nms'][idx])
                    for st,rows in rows_by_stage.items():cq[case][st][idx]=quality(gt,rows);counts[case][st+'_rows']+=len(rows)
                    eligible_q=np.zeros(ng);finalkeys={(r.category,r.xywh) for r in final};prekeys={(r.category,r.xywh) for r in pre};newid=len(pp)-1
                    for ci,(f,cl) in enumerate(zip(fused,clusters)):
                        z=np.asarray(cl);m=iou_matrix(z[:,4:],gxy)*(int(f.category)==gcats[None,:]);mq=m.max(0);fq=quality(gt,[f]);eligible_q=np.maximum(eligible_q,mq)
                        isnew=z[:,3].astype(int)==newid;involves=bool(isnew.any());saved=(f.category,f.xywh) in finalkeys;pr=(f.category,f.xywh) in prekeys
                        lineage[case]['clusters']+=1
                        if not involves:continue
                        lineage[case]['new_involved_clusters']+=1
                        lineage[case]['new_only_clusters' if isnew.all() else 'mixed_new_old_clusters']+=1
                        lineage[case]['new_clusters_pre200']+=int(pr);lineage[case]['new_clusters_final100']+=int(saved)
                        nq=m[isnew].max(0);oq=m[~isnew].max(0) if (~isnew).any() else np.zeros(ng)
                        relevant=mq>=.5
                        for t in TS:
                            loss=(mq>=t)&(fq<t);gain=(mq<t)&(fq>=t)
                            lineage[case][f'member_hit_fused_miss_pairs_{t}']+=int(loss.sum());lineage[case][f'fused_hit_member_miss_pairs_{t}']+=int(gain.sum())
                            lineage[case][f'final_member_hit_fused_miss_pairs_{t}']+=int(loss.sum())*int(saved)
                            lineage[case][f'new_hit_fused_miss_pairs_{t}']+=int(((nq>=t)&(fq<t)).sum())
                        if relevant.any():
                            geometry[case]['fused_minus_best_member_iou'].extend((fq[relevant]-mq[relevant]).tolist())
                            geometry[case]['fused_minus_new_member_iou'].extend((fq[relevant]-nq[relevant]).tolist())
                            lineage[case]['pairs_better_than_best_member_ge5']+=int(((fq>mq+1e-9)&relevant).sum())
                            lineage[case]['pairs_worse_than_best_member_ge5']+=int(((fq<mq-1e-9)&relevant).sum())
                        claims=set(int(v) for v,hit in zip(m.argmax(1),m.max(1)>=.5) if hit) if ng else set()
                        lineage[case]['multi_object_cluster']+=int(len(claims)>1)
                        if relevant.any() or (pr and max(z[isnew,1]/ws[newid])>=.2):
                            clusterfile.write(json.dumps(dict(case=case,stem=s,cluster=ci,fused=[f.category,*f.xywh,f.confidence],pre200=pr,final100=saved,members=z.tolist(),member_source_names=[names+([] if b=='V16' else ['Full'])+[parent]][0],gt_hits=[dict(j=int(j),best_member=float(mq[j]),best_new=float(nq[j]),best_old=float(oq[j]),fused=float(fq[j])) for j in np.where(relevant|(fq>=.5))[0]]),allow_nan=False)+'\n')
                    cq[case]['eligible'][idx]=eligible_q
                    # Same ordered final bank, one-to-one greedy diagnostic error taxonomy.
                    mat=np.array([[iou(r.xyxy,g.xyxy) for g in gt] for r in final]).reshape(len(final),ng)
                    pc=np.array([r.category for r in final]);same=mat*(pc[:,None]==gcats[None,:]);other=mat*(pc[:,None]!=gcats[None,:]);assign={str(t):greedy(same,t) for t in TS}
                    for rank,r in enumerate(final):
                        sq=float(same[rank].max()) if ng else 0.;oq=float(other[rank].max()) if ng else 0.;err={}
                        for t in TS:
                            tag=('TP' if assign[str(t)][rank]>=0 else 'duplicate' if sq>=t else 'classification' if oq>=t else 'localization' if sq>=.1 else 'class_and_localization' if oq>=.1 else 'background')
                            err[str(t)]=tag
                            for band,cap in [('top10',10),('top20',20),('all100',100)]:
                                if rank<cap:detcounts[case][str(t)][band][tag]+=1
                        detfile.write(json.dumps(dict(case=case,stem=s,rank=rank,box=[r.category,*r.xywh,r.confidence],same_iou=sq,other_iou=oq,errors=err))+'\n')
            offset+=ng
            if (ii+1)%100==0:print(f'{ii+1}/600 lineage replay',flush=True)
    finally:clusterfile.close();detfile.close()
    assert offset==4028
    del base,heads,finalbanks,nmsbanks;gc.collect();guard()
    # Store reusable aligned arrays once. NaN only denotes missing residuals in NPZ.
    packed={k:v for k,v in arrays.items() if not isinstance(v,dict)}
    for family in ('residual','residual_pixels'):
        for k,v in arrays[family].items():packed[family+'__'+k]=v
    for k,v in q.items():packed['q__'+k]=v
    for case,st in cq.items():
        for k,v in st.items():packed['stage__'+case+'__'+k]=v
    np.savez_compressed(out/'aligned_gt.npz',**packed)
    case_summary={}
    for case,st in cq.items():
        parent,b=case.rsplit('-',1);baseq=q[b+'_input'];rawq=q[parent];nq=q[parent+'_nms']
        cov={stage:{str(t):int((v>=t).sum()) for t in TS} for stage,v in st.items()}
        retain={}
        for t in TS:
            mask=(baseq<t)&(rawq>=t)
            retain[str(t)]={stage:int((mask&(v>=t)).sum()) for stage,v in dict(raw=rawq,nms=nq,**st).items()}
        partition={}
        for t in TS:
            new=(baseq<t)&(rawq>=t)
            conditions=[('final_covered',st['final100']>=t),('ranking_loss',st['pre200']>=t),('pre200_cap_loss',st['valid']>=t),('cutoff_or_validity_loss',st['wbf']>=t),('WBF_geometry_loss',st['eligible']>=t),('prefilter_loss',nq>=t)]
            remaining=new.copy();counter={}
            for label,mask in conditions:hit=remaining&mask;counter[label]=int(hit.sum());remaining&=~hit
            counter['NMS_loss']=int(remaining.sum());assert sum(counter.values())==int(new.sum());partition[str(t)]=counter
        case_summary[case]=dict(stage_coverage=cov,unique_raw_new_retention=retain,new_unique_final_partition=partition,
            stage_transitions={a+'->'+b:transitions(st[a],st[b]) for a,b in zip(('input','eligible','wbf','valid','pre200'),('eligible','wbf','valid','pre200','final100'))},
            final_change_vs_baseline=transitions(q[b+'_final'],st['final100']),lineage=dict(lineage[case]),cluster_geometry={k:_summary(v) for k,v in geometry[case].items()},stage_rows=dict(counts[case]),detection_errors=detcounts[case])
    # Pairwise information overlap is descriptive; no Best+Final joint fusion run.
    pairs={};keys=all_names
    for i,left in enumerate(keys):
        for right in keys[i+1:]:
            pairs[left+'__'+right]=dict(all=pair_counts(q[left],q[right],np.ones(4028,bool)),
                missed_by_V16_input={str(t):dict(left_only=int(((q['V16_input']<t)&(q[left]>=t)&(q[right]<t)).sum()),right_only=int(((q['V16_input']<t)&(q[left]<t)&(q[right]>=t)).sum()),both=int(((q['V16_input']<t)&(q[left]>=t)&(q[right]>=t)).sum())) for t in TS},
                missed_by_V20_input={str(t):dict(left_only=int(((q['V20_input']<t)&(q[left]>=t)&(q[right]<t)).sum()),right_only=int(((q['V20_input']<t)&(q[left]<t)&(q[right]>=t)).sum()),both=int(((q['V20_input']<t)&(q[left]>=t)&(q[right]>=t)).sum())) for t in TS})
    with gzip.open(out/'objects.jsonl.gz','wt',encoding='utf-8',compresslevel=3) as f:
        for k,(s,j) in enumerate(flat):
            old=old_objects[k];f.write(json.dumps(dict(stem=s,j=j,gt=[truth[s][j].category,*truth[s][j].xywh],dimensions=dims[s],scene=old['scene'],scene_slice=old['scene_slice'],size=old['size'],q={n:float(v[k]) for n,v in q.items()},stages={c:{n:float(v[k]) for n,v in d.items()} for c,d in cq.items()}),allow_nan=False)+'\n')
    # Original per-class/size/scene partitions remain available without rescoring.
    for field in ('class','size','scene_slice'):
        groups=sorted({str(CLASSES[truth[s][j].category]) if field=='class' else old_objects[k][field] for k,(s,j) in enumerate(flat)})
        slices[field]={}
        for value in groups:
            mask=np.array([(CLASSES[truth[s][j].category] if field=='class' else old_objects[k][field])==value for k,(s,j) in enumerate(flat)])
            slices[field][value]=dict(gt=int(mask.sum()),raw_coverage={p:{str(t):int((mask&(q[p]>=t)).sum()) for t in TS} for p in selected},cases={c:{str(t):dict(gained=int((mask&(q[c.rsplit('-',1)[1]+'_final']<t)&(st['final100']>=t)).sum()),lost=int((mask&(q[c.rsplit('-',1)[1]+'_final']>=t)&(st['final100']<t)).sum())) for t in TS} for c,st in cq.items()})
    source=[Path(__file__),Path(__file__).with_name('box_api.py'),Path(__file__).with_name('box_metrics.py')]
    save(out/'summary.json',dict(schema='mmd-box-analysis-v1',inputs=desc,verified_sha256=pins,localization_path='localization.json',pairs=pairs,cases=case_summary,slices=slices,replayed_final_images=dict(replays),full_trace_parity_first_images=8,
        resource=dict(threads=threadpool_info(),workers=0,priority=str(psutil.Process().nice()),peak_wset=psutil.Process().memory_info().peak_wset,torch_imported=False),seconds=time.monotonic()-started,exit_code=0,
        source_sha256={str(p):P.sha(p) for p in source},artifacts={p.name:dict(bytes=p.stat().st_size,sha256=P.sha(p)) for p in out.iterdir() if p.is_file()},
        definitions=dict(coverage='GT-wise same-class max IoU, reuse allowed, not one-to-one recall/AP',cluster_pairs='new-involved actual(cluster,GT) pairs, may repeat GT',cluster_artifact='new-involved clusters touching GT>=.5 or pre200 with native new score>=.2; aggregate counters include all new-involved clusters',partition='backward descriptive final-miss partition on raw-parent-new GT, not isolated causal loss',residual='GT-best geometry, not score-selected detector output',scope='V16 image holdout with historical/shared-scene bias; V20 Full overlaps all H600; no production selection, weights, Test1000, detector inference or head fitting')))
    print('box investigation completed '+str(out/'summary.json'),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--inputs',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    with threadpool_limits(limits=1):run(args)
