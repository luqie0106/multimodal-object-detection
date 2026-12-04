"""R44: family-aware geometry and joint native/fused set selection on cached H600."""
import os
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
if os.name!='nt':raise RuntimeError('Windows CPU research only')
os.environ['CUDA_VISIBLE_DEVICES']='-1'

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import time
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
import r15_score as P
import r38_r39_evaluate as E
from e05_competition_eval import Box,valid_box
from postproc_eval import CUTOFF,fuse,submit
from r38_r39_credit import credited,features,credit
from r9_cpu.d2_rt_duplicates_lib import nms
from r9_cpu.util import arr,iou_matrix,same_class_iou
from research.round8.box_api import trace,quality,pretop
from research.r38_round8.increment import assets,resource
from research.r38_round8.joint import errors,empty_errors,add_errors,transitions
from research.r43.analyze import load

PROTOCOL=Path('research/r44/protocol.json')
R43=Path('runs/research/mmd-r43/analysis-01/evidence')


def families(names):
    return [0]*12+[1,2,3,4,5,5,6,6,5,7]


def balanced_geometry(fused,clusters,family):
    cap=[];med=[]
    for b,cl in zip(fused,clusters):
        z=np.asarray(cl);fid=np.array([family[int(x)] for x in z[:,3]])
        mass=z[:,1].copy()
        for f in np.unique(fid):
            mask=fid==f;mass[mask]*=mass[mask].max()/mass[mask].sum()
        xy=(z[:,4:]*mass[:,None]).sum(0)/mass.sum()
        x1,y1,x2,y2=xy
        cap.append(Box(b.category,((x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1),b.confidence))
        support=iou_matrix(z[:,4:],z[:,4:])@mass
        j=int(support.argmax());x1,y1,x2,y2=z[j,4:]
        med.append(Box(b.category,((x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1),b.confidence))
    return cap,med


def make_pool(fused,c4,best,total):
    records=[(b,0) for b in pretop(fused)]
    for kind,bank in ((1,c4),(2,best)):
        for b in bank:
            if b.confidence>CUTOFF and valid_box(b):records.append((Box(b.category,b.xywh,b.confidence*4/total),kind))
    records.sort(key=lambda p:-p[0].confidence)
    seen=set();out=[];kinds=[]
    for b,kind in records:
        key=(b.category,b.xywh)
        if key in seen:continue
        seen.add(key);out.append(b);kinds.append(kind)
    return out,np.array(kinds)


def extra_features(rows,per,family,c3,c4,best):
    c,x,_=arr(rows);blocks=[]
    for fid in range(8):
        native=sum([r for r,f in zip(per,family) if f==fid],[])
        k,z,p=arr(native);m=iou_matrix(x,z)*(c[:,None]==k[None,:])
        blocks.append(np.column_stack([np.where(m>=t,p[None,:],0).max(1) if len(p) else np.zeros(len(rows)) for t in (.5,.75,.9)]))
    return np.column_stack([*blocks,credit(rows,c3),credit(rows,c4),credit(rows,best)]).astype('float32')


def targets(rows,gt):
    m=same_class_iou(gt,rows);marginal=np.zeros(len(rows));absolute=np.zeros(len(rows))
    if not len(gt):return marginal,absolute
    best=m.max(1)
    for t in np.arange(50,100,5)/100:
        absolute+=(best>=t)
        used=np.zeros(len(gt),bool)
        for i in range(len(rows)):
            values=np.where(used,-1,m[i]);j=int(values.argmax())
            if values[j]>=t:marginal[i]+=1;used[j]=True
    return marginal/10,absolute/10


def contract_checks():
    """Meaningful geometry/capacity invariants, independent of H600 outcomes."""
    a=Box(0,(.3,.3,.2,.2),.8);b=Box(0,(.32,.3,.2,.2),.7)
    native=[np.array([0.,.8,1.,0.,*a.xyxy]),np.array([0.,.7,1.,1.,*b.xyxy])]
    fused=[Box(0,(.31,.3,.2,.2),.75)]
    cap,med=balanced_geometry(fused,[native],[0,1])
    repeated=[native[0],native[0].copy(),native[1]]
    cap2,_=balanced_geometry(fused,[repeated],[0,1])
    assert np.allclose(cap[0].xywh,cap2[0].xywh,rtol=0,atol=1e-15)
    assert any(np.allclose(med[0].xywh,r.xywh,rtol=0,atol=1e-15) for r in (a,b))
    assert cap[0].confidence==med[0].confidence==.75
    gt=[Box(0,a.xywh)];marginal,absolute=targets([a,a],gt)
    assert np.array_equal(marginal,[1.,0.]) and np.array_equal(absolute,[1.,1.])
    pooled,kind=make_pool([a],[a],[a],32.5)
    assert len(pooled)==1 and kind.tolist()==[0]
    assert not any(targets([a],[])[0])
    return dict(family_duplicate_coordinate_invariance=True,medoid_native_member=True,
        score_preserved=True,greedy_capacity_and_absolute_targets=True,pool_exact_dedup=True,exit_code=0)


def worker(task):
    with threadpool_limits(limits=1):return worker_body(*task)


def worker_body(shard,stems,truth,records,extras,fid,out):
    start=time.monotonic();dest=Path(out)/f'shard-{shard}';dest.mkdir()
    spec=P.read('mmd_r38_r39_v16.json');names=[r['name'] for r in records]+['C3','Best','C4']
    family=families(names);assert len(family)==len(names)==22
    banks=[load(r,stems) for r in records];raw={n:load(r,stems) for n,r in extras.items()}
    extra={n:{s:nms(rows,.7) for s,rows in bank.items()} for n,bank in raw.items()}
    heads=[joblib.load(r['path']) for r in spec['heads']]
    ref=load(dict(path=str(R43/'CB-V16-C4.json.gz')),stems)
    weights=[r['weight'] for r in records]+[4,4,4];assert sum(weights)==32.5
    preds={n:{} for n in ('FamilyCap','FamilyMedoid','TransferExpanded')}
    pool={};mats=defaultdict(list);stage=defaultdict(list);replay=0;counts=defaultdict(int)
    for ii,s in enumerate(stems):
        per=[b[s] for b in banks]+[extra[n][s] for n in ('C3','Best','C4')]
        fused,clusters=trace(per,weights)
        if ii<2:assert fused==fuse(per,.75,weights)
        baseline=credited(fused,per[16],per[17],heads[fid[s]])
        assert baseline==ref[s],s;replay+=1
        cap,med=balanced_geometry(fused,clusters,family)
        for n,rows in (('FamilyCap',cap),('FamilyMedoid',med)):
            preds[n][s]=credited(rows,per[16],per[17],heads[fid[s]])
        # Shared candidate population for learned architectures, with no GT-directed selection.
        rr,kind=make_pool(fused,nms(raw['C4'][s],.9),extra['Best'][s],sum(weights))
        pool[s]=rr
        x0=features(rr,per[16],per[17]);onehot=np.eye(3,dtype='float32')[kind]
        base=np.column_stack([x0,onehot]).astype('float32')
        rich=np.column_stack([base,extra_features(rr,per,family,extra['C3'][s],extra['C4'][s],extra['Best'][s])]).astype('float32')
        y,absolute=targets(rr,truth[s])
        mats['base'].append(base);mats['rich'].append(rich);mats['y'].append(y);mats['absolute'].append(absolute)
        mats['fold'].append(np.full(len(rr),fid[s],dtype='int8'));mats['kind'].append(kind)
        # Existing head extrapolation is a proposal-pool migration control, not a fitted architecture.
        utility=heads[fid[s]].predict(x0)
        old=[Box(b.category,b.xywh,float(np.sqrt(b.confidence*np.clip(u,.001,1)))) for b,u in zip(rr,utility)]
        preds['TransferExpanded'][s]=submit(nms(old,.9),0)
        counts['pool_rows']+=len(rr);counts['fused_rows']+=int((kind==0).sum());counts['c4_rows']+=int((kind==1).sum());counts['best_rows']+=int((kind==2).sum())
        for n,bank in preds.items():stage[n].extend(quality(truth[s],bank[s]).tolist())
        stage['baseline'].extend(quality(truth[s],baseline).tolist())
    for n,bank in preds.items():E.save_bank(dest/(n+'.json.gz'),bank)
    E.save_bank(dest/'pool.json.gz',pool)
    np.savez_compressed(dest/'features.npz',**{k:np.concatenate(v) for k,v in mats.items()})
    np.savez_compressed(dest/'stages.npz',**{k:np.array(v) for k,v in stage.items()})
    P.write(dest/'report.json',dict(stems=stems,counts=counts,baseline_replay=replay,seconds=time.monotonic()-start,resource=resource(),exit_code=0))
    return str(dest)


def fit_task(task):
    name,j,out,params=task;out=Path(out)
    with threadpool_limits(limits=1):
        with np.load(out/'training.npz',allow_pickle=False) as z:
            x=z['base' if name=='ExpandedContext' else 'rich'];y=z['absolute' if name=='ExpandedQuality' else 'y'];fold=z['fold']
        te=fold==j
        head=HistGradientBoostingRegressor(**params).fit(x[~te],y[~te])
        pred=head.predict(x[te]);assert np.isfinite(pred).all()
        path=out/'models'/f'{name}-{j}.joblib';joblib.dump(head,path)
        return name,j,pred,dict(path=str(path),sha256=P.sha(path),train_rows=int((~te).sum()),test_rows=int(te.sum()))


def score_task(task):
    name,truth,rows=task
    with threadpool_limits(limits=1):return name,E.metrics(truth,rows)


def main(out):
    started=time.monotonic();protocol=P.read(PROTOCOL)
    # R44 executes only after this task's production delivery has been signed on Mac.
    delivery=P.read('runs/ops/r43-production/mac-delivery-receipt.json');assert delivery['exit_code']==0
    out.mkdir(parents=True,exist_ok=False);(out/'models').mkdir()
    P.write(out/'contract_checks.json',contract_checks())
    spec=P.read('mmd_r38_r39_v16.json');verified=E.check_assets(Path('.'),spec)
    previous=P.read(R43/'report.json');assert previous['exit_code']==0
    checked=previous['results']['CB-V16-C4'];assert P.sha(R43/'CB-V16-C4.json.gz')==checked['prediction_sha256']
    objects,truth,dims,_,pins=assets();stems=list(truth)
    desc=P.read('research/round8/box_inputs.json')
    extras={r['name']:r for r in desc['banks'] if r['name']=='Best'}
    extras['C3']=dict(path='runs/ops/r38-c3/endpoint/candidates.json.gz',sha256='168e1c920eed4ef801ebb4ce8435debaf43f839ab4abf1fce173bd291466d9cc')
    extras['C4']=dict(path='runs/incoming/r43-c4/endpoint/candidates.json.gz',sha256='875e5e7a9f569e150c9606fedb6a87e922781157d28b7b8150b2d7eb4d183e08')
    for r in extras.values():E.checked(Path('.'),r)
    folds=P.read(E.checked(Path('.'),spec['folds']))['folds'];fid={r['stem']:i for i,f in enumerate(folds) for r in f}
    scene_sets=[{r['scene'] for r in f} for f in folds]
    assert all(not scene_sets[i]&scene_sets[j] for i in range(5) for j in range(i))
    records=E.baseline_streams(spec)
    tasks=[(i,list(chunk),{s:truth[s] for s in chunk},records,extras,fid,str(out)) for i,chunk in enumerate(np.array_split(stems,4))]
    with ProcessPoolExecutor(max_workers=4) as pool:shards=list(pool.map(worker,tasks))
    methods=('FamilyCap','FamilyMedoid','TransferExpanded','ExpandedContext','ExpandedFamilyCredit','ExpandedQuality')
    preds={n:{} for n in methods};poolrows={};mats=defaultdict(list);stage=defaultdict(list);resources=[];counts=defaultdict(int);replay=0
    for dest in map(Path,shards):
        r=P.read(dest/'report.json');resources.append(r['resource']);replay+=r['baseline_replay']
        for k,v in r['counts'].items():counts[k]+=v
        for n in methods[:3]:preds[n].update(E.unpack(P.read(dest/(n+'.json.gz'))))
        poolrows.update(E.unpack(P.read(dest/'pool.json.gz')))
        with np.load(dest/'features.npz',allow_pickle=False) as z:
            for k in z.files:mats[k].append(z[k])
        with np.load(dest/'stages.npz',allow_pickle=False) as z:
            for k in z.files:stage[k].append(z[k])
    data={k:np.concatenate(v) for k,v in mats.items()};assert np.isfinite(data['rich']).all() and np.isfinite(data['base']).all()
    np.savez_compressed(out/'training.npz',**data)
    P.write(out/'pool_receipt.json',dict(counts=counts,baseline_exact_images=replay,features_base=data['base'].shape[1],features_rich=data['rich'].shape[1],
        fold_manifest_sha256=spec['folds']['sha256'],protocol_sha256=P.sha(PROTOCOL),source_sha256=P.sha(__file__),exit_code=0))
    learned={n:np.full(len(data['y']),np.nan) for n in methods[3:]};model_records=[]
    fits=[(n,j,str(out),protocol['head']) for n in learned for j in range(5)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for name,j,pred,rec in pool.map(fit_task,fits):learned[name][data['fold']==j]=pred;model_records.append(rec)
    for n,values in learned.items():
        assert np.isfinite(values).all();pos=0
        for s in stems:
            rows=poolrows[s];u=values[pos:pos+len(rows)];pos+=len(rows)
            ranked=[Box(b.category,b.xywh,float(np.sqrt(b.confidence*np.clip(v,.001,1)))) for b,v in zip(rows,u)]
            preds[n][s]=submit(nms(ranked,.9),0)
        assert pos==len(values)
    np.savez_compressed(out/'oof_predictions.npz',**learned,fold=data['fold'])
    with ProcessPoolExecutor(max_workers=4) as pool:scores=dict(pool.map(score_task,[(n,truth,b) for n,b in preds.items()]))
    baselineq=np.concatenate(stage['baseline']);result={};aligned={}
    for n,bank in preds.items():
        q=np.concatenate(stage[n]) if n in stage else np.concatenate([quality(truth[s],bank[s]) for s in stems]);aligned[n]=q
        ec=empty_errors()
        for s in stems:add_errors(ec,errors(truth[s],bank[s])[0])
        slices={}
        for field in ('size','scene_slice','fold'):
            vals=[fid[r['stem']] if field=='fold' else r[field] for r in objects];slices[field]={}
            for v in sorted(set(vals)):
                mask=np.array([x==v for x in vals]);slices[field][str(v)]=dict(gt=int(mask.sum()),changes=transitions(baselineq[mask],q[mask]))
        path=out/(n+'.json.gz');E.save_bank(path,bank)
        result[n]=dict(metrics=scores[n],delta_pp={k:100*(scores[n][k]-checked['metrics'][k]) for k in P.KEYS},
            prediction_sha256=P.sha(path),final_changes=transitions(baselineq,q),slices=slices,errors=ec,
            per_class_delta_pp={c:100*(v['AP50-95']-checked['metrics']['per_class'][c]['AP50-95']) for c,v in scores[n]['per_class'].items()})
    np.savez_compressed(out/'coverage.npz',baseline=baselineq,**aligned)
    P.write(out/'report.json',dict(protocol=protocol,protocol_sha256=P.sha(PROTOCOL),baseline_metrics=checked['metrics'],results=result,
        counts=counts,baseline_exact_images=replay,resources=resources,model_records=model_records,
        fold_manifest=spec['folds'],head_fits=15,detector_forwards=0,test_reads=0,
        seconds=time.monotonic()-started,source_sha256=P.sha(__file__),exit_code=0))
    print(out/'report.json',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    with threadpool_limits(limits=1):main(a.output)
