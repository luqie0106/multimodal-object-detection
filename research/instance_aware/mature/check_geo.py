"""B-old-fold reconstruction and geometry score-support certificate; no new H labels."""
from collections import Counter, defaultdict
from pathlib import Path
import gzip
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from instance_smoke import (ROOT,SEED,digest,setup,frame,pair_tensor,train,merge,iou,clipped)
from e05_competition_eval import Box, valid_box
from formal_b import hd

OLD=ROOT/'runs/research/astra-instance-aware-b243-20261218a/output'
OUT=Path(sys.argv[1])
ARMS=('P2E2','P13E2')

def xyz(rows):
    return [Box(int(r[0]),tuple(r[1:5]),float(r[5])) for r in rows]

def json_write(path,x):
    assert not path.exists(),path
    path.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')

def reconstruct():
    # There was no serialized head. Exact previous fold execution/code/data only.
    assert digest(OLD/'private_replay.json.gz')=='080181fa6ed09e84ee00cb4de9f6a61fb2c148720ff87303f28241c8f477a7a1'
    assert digest(OLD/'summary.json')=='367bf31d7b6b4d068ae331788ffd5dd061a8906756ffb6849c4004011734e65d'
    with gzip.open(OLD/'private_replay.json.gz','rt') as f: old=json.load(f)
    summary=json.loads((OLD/'summary.json').read_text())
    docs,truth,scenes=setup(full=True)
    eligible=defaultdict(list)
    for n,key in scenes.items():eligible[key].append(n)
    folds=[[] for _ in range(5)]
    for s in sorted(eligible,key=lambda v:hd(f'{SEED}:fold:{v}')):
        folds[min(range(5),key=lambda j:(len(folds[j]),j))].extend(eligible[s])
    fidx={n:k for k,ids in enumerate(folds) for n in ids}
    assert fidx==old['fold_index']
    fs={n:frame([d[n] for d in docs],truth[n],record_identity=True) for n in scenes}
    models=[];checks=[]
    for k in range(5):
        tr=pair_tensor([fs[n] for n in scenes if fidx[n]!=k])
        m=train(tr,False).eval(); models.append(m)
        target=summary['folds'][k]; nb=0; labels=[];confidence=[]
        assert len(tr[-1])==target['train_labelled'] and int((tr[-1]==0).sum())==target['train_negative']
        for n in scenes:
            if fidx[n]!=k:continue
            fr=fs[n]
            with torch.inference_mode():
                q=torch.sigmoid(m(*pair_tensor([fr],False)[:-1])).numpy()
            z,log=merge(fr,q)
            assert z==xyz(old['predictions']['GEO'][n]), (k,n)
            assert not any(log.get(a,0) for a in ('bridges','veto_override'))
            split=fr[9]>=0
            labels+=fr[9][split].tolist()
            confidence+=q[split].tolist()
            nb+=len(z)
        auc=roc_auc_score(labels,confidence)
        assert len(labels)==target['test_labelled'] and labels.count(0)==target['test_negative'] and auc==target['pair_auc_descriptive']['GEO']
        rec=OUT/f'geo-fold{k}.pt';torch.save(m.state_dict(),rec)
        checks.append(dict(k=k,exact_oof_rows=nb,exact_auc=auc,sha256=digest(rec)))
    return models,checks

def pair_scores(models, streams):
    # Independently build only original cross-family .45 same-class native candidate edges.
    # Raw six-column carrier exactly matches B features; no GT enters this routine.
    rows=[];coords=[];fam=[];rawid=[]
    for j,part in enumerate(streams):
        for index,b in enumerate(xyz(part)):
            if b.confidence<.001 or not valid_box(b):continue
            q=clipped(b)
            if q[0]>=q[2] or q[1]>=q[3]:continue
            rows.append([b.category,*b.xywh,b.confidence]);coords.append(q);fam.append(j);rawid.append(index)
    rows=np.asarray(rows,np.float32);xs=np.asarray(coords)
    fam=np.asarray(fam,np.int64);ids=np.asarray(rawid,np.int32)
    stats=dict(pairs=0,raw_min_sigmoid=1.,raw_max_sigmoid=0.)
    rare={}
    with torch.inference_mode():
        for i,j in ((0,1),(0,2),(1,2)):
            u=np.flatnonzero(fam==i);v=np.flatnonzero(fam==j)
            m=iou(xs[u,None,:],xs[None,v,:])
            a0,b0=np.nonzero((m>=.45)&(rows[u,0,None]==rows[None,v,0]))
            if not len(a0):continue
            x,y=rows[u[a0]],rows[v[b0]]
            geom=np.column_stack((m[a0,b0],np.abs(x[:,1:3]-y[:,1:3])/np.maximum(.002,np.minimum(x[:,3:5],y[:,3:5])),
                           np.log(np.maximum(x[:,3:5],y[:,3:5])/np.minimum(x[:,3:5],y[:,3:5])),
                           np.minimum(x[:,-1],y[:,-1]),np.maximum(x[:,-1],y[:,-1]))).astype(np.float32)
            a=torch.full((len(a0),),i,dtype=torch.int64);b=torch.full((len(a0),),j,dtype=torch.int64)
            g=torch.from_numpy(geom)
            probs=torch.stack([torch.sigmoid(model(a,b,None,None,g)) for model in models]).mean(dim=0).numpy()
            stats['pairs']+=len(probs)
            stats['raw_min_sigmoid']=min(stats['raw_min_sigmoid'],float(np.min(probs)))
            stats['raw_max_sigmoid']=max(stats['raw_max_sigmoid'],float(np.max(probs)))
            # If an image could act, the integration needs every cross-family edge to
            # determine the strict "no >=.50 relative" veto or a complete bridge.
            rare[i,j]=(list(zip(ids[u[a0]].tolist(),ids[v[b0]].tolist())),probs.tolist())
    armed=stats['raw_min_sigmoid']<=.15 or stats['raw_max_sigmoid']>=.90
    return stats,([[i,j,a,b,s] for (i,j),(ab,p) in rare.items() for (a,b),s in zip(ab,p)] if armed else [])

def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and len(os.sched_getaffinity(0))==1
    assert not (OUT/'support.json').exists()
    t0=time.monotonic(); c0=time.process_time()
    models,checks=reconstruct()
    json_write(OUT/'reconstruction.json',checks)
    pre=json.loads((OUT/'bank_manifest.json').read_text())
    pp=OUT/'bank.json.gz';assert digest(pp)==pre['bank_sha256']
    with gzip.open(pp,'rt') as f: ds=json.load(f)
    assert len(ds)==600
    stats=Counter(); peak=0.;floor=1.; rare={}
    for n,parts in ds.items():
        receipt,r=pair_scores(models,parts)
        stats['eligible_pairs']+=receipt['pairs']
        stats['images']+=1
        if receipt['pairs']:
            peak=max(peak,receipt['raw_max_sigmoid'])
            floor=min(floor,receipt['raw_min_sigmoid'])
        stats['images_with_veto_support']+=int(receipt['raw_min_sigmoid']<=.15)
        stats['images_with_bridge_support']+=int(receipt['raw_max_sigmoid']>=.90)
        if r:rare[n]=r
    if rare:
        with gzip.open(OUT/'rare_edges.json.gz','wt',compresslevel=2) as f:json.dump(rare,f,separators=(',',':'),allow_nan=False)
    result=dict(**stats,rare_images=len(rare),natural_scores_min=floor,natural_scores_max=peak,
        deterministic_original_B_head_checks=checks, deployment='unweighted mean of five B-OOF sigmoid scores',
        match_orig_contract=True,cpu_sec=time.process_time()-c0,wall_sec=time.monotonic()-t0,
        gpu_sec=0,read_H_gt=False)
    json_write(OUT/'support.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()
