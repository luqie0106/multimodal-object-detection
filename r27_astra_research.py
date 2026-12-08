"""Astra-only R27 Windows CPU study. Public R26 inputs are strictly read-only."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import argparse
from collections import defaultdict
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import sys
import time
import numpy as np
from e05_competition_eval import Box, CLASSES, IOU_THRESHOLDS, score_competition, valid_box
from r24_data import read, save, sha, unpack, write_predictions
from r9_cpu.util import iou_matrix

CFG = read('r27_astra_protocol.json')
OUT = Path(CFG['output'])
PUBLIC = Path(CFG['public'])
KEYS = ['mAP50-95', 'AP50', 'AP75', 'AP90', 'AP95']


def jsave(path, obj):
    save(path, json.loads(json.dumps(obj, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item())))


def metrics(truth, pred):
    v = score_competition(truth, pred)
    return dict(v, AP50=v['mAP50'], AP90=v['by_iou']['0.90'], AP95=v['by_iou']['0.95'])


def quality(xy, gt):
    return iou_matrix(np.asarray(xy).reshape(-1, 4), np.asarray(gt).reshape(-1, 4))


def utility(q):
    return (np.asarray(q)[..., None] >= np.asarray(IOU_THRESHOLDS)).mean(-1)


def band(xy, dims):
    side = np.sqrt(np.prod((np.asarray(xy)[2:] - np.asarray(xy)[:2]) * dims))
    return int(side >= 32) + int(side >= 96)


def box_at(old, xy=None, score=None):
    if xy is None:
        return Box(old.category, old.xywh, float(score))
    x1, y1, x2, y2 = xy
    b = Box(old.category, ((x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1), old.confidence)
    assert valid_box(b)
    return b


def native_features(data):
    """Dimensionless shape; LQE is part of G to control its existing information."""
    z = data['logits'].numpy().astype(float)
    p = np.exp(z-z.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
    support = data['support'].numpy().reshape(-1)
    refs = data['refs'].numpy().astype(float)
    scale = abs(float(data['reg_scale']))
    pos = refs[:, [0,1,0,1], None] + np.array([-1,-1,1,1])[None,:,None] * refs[:, [2,3,2,3], None] / scale * (scale/2+support)
    mean = (p*pos).sum(-1); var = (p*(pos-mean[...,None])**2).sum(-1); std = np.sqrt(var)
    wh = np.maximum(mean[:,2:]-mean[:,:2], 1e-6); wh4 = np.tile(wh, (1,2))
    centered = (pos-mean[...,None])/np.maximum(std[...,None], 1e-9)
    mode = np.take_along_axis(pos, p.argmax(-1)[...,None], -1)[...,0]
    medidx = (p.cumsum(-1)<.5).sum(-1).clip(max=p.shape[-1]-1)
    median = np.take_along_axis(pos, medidx[...,None], -1)[...,0]
    return np.concatenate([np.log1p(std/wh4), -(p*np.log(np.maximum(p,1e-30))).sum(-1),
        (p*p).sum(-1), p.max(-1), (p*centered**3).sum(-1),
        np.minimum((p*centered**4).sum(-1),100), (mode-mean)/wh4, (median-mean)/wh4], axis=1).astype(np.float32)


def prepare():
    import torch
    from sklearn.model_selection import GroupKFold
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT/'prepared.npz').exists(), 'Refuse to overwrite completed preparation'
    start=time.monotonic()
    save(OUT/'config.json', CFG)
    man=read(PUBLIC/'data/manifest.json'); stems=man['holdout']
    base=unpack(read(PUBLIC/'data/baseline.json.gz')); truth=unpack(read(PUBLIC/'data/truth.json.gz'))
    assert len(stems)==600 and sum(map(len,base.values()))==60000 and sum(map(len,truth.values()))==4028
    assert sha(PUBLIC/'data/baseline.json.gz')=='4740185dd498b7d49db210f8f525d863cd9b6fdddc11183b4eb7ddeee1943e8e'
    sc=metrics(truth,base); assert abs(sc['mAP50-95']-.5846211900083598)<1e-12
    write_predictions(OUT/'predictions/Identity.json.gz',base); save(OUT/'scores/Identity.json',sc)
    index=read(PUBLIC/'A/associations/index.json'); wi=index['W_index']; names=index['names']
    fam=np.asarray([0 if n not in ('R','D','F','W') else ('Y','R','D','F','W').index(n) for n in names])
    imfold=np.zeros(600,int)
    for f,(_,te) in enumerate(GroupKFold(5).split(stems,groups=[man['scenes'][s] for s in stems])): imfold[te]=f
    # Store compact top100 set summaries, one native row per unique query, and five actions per anchor.
    G=[]; options=[]; valid=[]; target=[]; aq=[]; oq=[]; bind=[]; qids=[]; nrows=[]; qmeta=[]; labels=[]
    r26=[]; diagnostics=[]; member_count=0
    distbank=unpack(read(PUBLIC/'A/cases/Distribution/predictions.json.gz'))
    pubhash={str(p).replace('\\','/'):sha(p) for p in [PUBLIC/'data/manifest.json',PUBLIC/'data/truth.json.gz',PUBLIC/'data/baseline.json.gz',PUBLIC/'A/associations/index.json',PUBLIC/'A/native/index.json',Path('mmd_r20_v10.json')]}
    for ii,s in enumerate(stems):
        data=torch.load(PUBLIC/'A/native'/f'{s}.pt',map_location='cpu',weights_only=False)
        assert sha(PUBLIC/'A/native'/f'{s}.pt')==read_native_index()[s]
        assoc=read(PUBLIC/'A/associations'/f'{s}.json.gz')['rows']; assert len(assoc)==100
        assert sha(PUBLIC/'A/associations'/f'{s}.json.gz')==index['shards'][s]
        nf=native_features(data); localq={}; dims=np.asarray(man['dims'][s]); scene=man['scenes'][s]
        # Greedy TP quality of the Identity decisions (including duplicates), exact grader order.
        tp=np.zeros((100,10))
        for c in range(12):
            ids=[j for j,b in enumerate(base[s]) if b.category==c]
            gt=[b.xyxy for b in truth[s] if b.category==c]
            if not ids or not gt: continue
            mat=quality([base[s][j].xyxy for j in ids],gt)
            for ti,t in enumerate(IOU_THRESHOLDS):
                used=set()
                for jj,j in enumerate(ids):
                    for gi in np.argsort(-mat[jj],kind='stable'):
                        if mat[jj,gi]>=t and gi not in used:
                            used.add(gi); tp[j,ti]=1; break
        for j,r in enumerate(assoc):
            old=base[s][j]; a=np.asarray(r['anchor']); wh=np.maximum(a[2:]-a[:2],1e-6); wh4=np.tile(wh,2)
            m=np.asarray(r['members']); mf=fam[m[:,3].astype(int)]; cat=old.category
            assert r['candidate_id']==j and np.max(np.abs(a-old.xyxy))<1e-14
            rel=(m[:,4:8]-a)/wh4
            fstats=[]; opts=np.tile(a,(5,1)); vv=np.zeros(5,bool)
            for k in range(5):
                ids=np.flatnonzero(mf==k)
                if len(ids):
                    selected=ids[np.argmax(m[ids,1])]; opts[k]=m[selected,4:8]; vv[k]=np.max(abs(opts[k]-a))>1e-12
                    fstats.extend([len(ids),float(m[ids,1].sum()),float((m[ids,1]/m[ids,2]).max()),*np.average(rel[ids],axis=0,weights=m[ids,1]),*np.std(rel[ids],axis=0)])
                else: fstats.extend([0.]*11)
            gt=np.asarray([b.xyxy for b in truth[s] if b.category==cat]).reshape(-1,4)
            qa=quality([a],gt)[0] if len(gt) else np.zeros(0)
            q=float(qa.max()) if len(qa) else 0.; bound=gt[qa.argmax()] if len(qa) else a
            qopt=quality(opts,[bound])[:,0] if len(gt) else np.zeros(5)
            du=utility(qopt)-utility(q)
            ty=np.maximum(du,0)-2*np.maximum(-du,0)
            qlist=[]; lqe=[]
            for mi,rid in enumerate(r['raw_ids']):
                if rid<0: continue
                member_count+=1
                top=data['candidate_top300_index'][rid]; query=int(data['top300_query'][top])
                assert int(data['top300_category'][top])==cat
                if query not in localq:
                    localq[query]=len(nrows); nrows.append(nf[query])
                    native_xy=data['stats']['mean'][query].numpy()
                    qmeta.append([ii,query,int(data['pred_logits'][query].argmax()),band(native_xy,dims),scene, int(imfold[ii])])
                qlist.append(localq[query]); lqe.append(float(data['lqe_delta'][query,cat]))
                if q>=.5:
                    native_err=(m[mi,4:8]-bound)/wh4; anchor_err=(a-bound)/wh4
                    disagreement=(m[mi,4:8]-a)/wh4
                    diagnostics.append([*native_err,*anchor_err,*disagreement,*(data['stats']['std'][query].numpy()/wh4)])
            # Neighbor set interactions, from fixed pool only; no GT-derived input.
            neighbors=[b for jj,b in enumerate(base[s]) if jj!=j and b.category==cat]
            overlaps=quality([a],[b.xyxy for b in neighbors])[0] if neighbors else np.zeros(0)
            ns=np.asarray([b.confidence for b in neighbors])
            neighbor=[float(overlaps.max()) if len(overlaps) else 0.,int((overlaps>.3).sum()),int((overlaps>.5).sum()),int(((overlaps>.5)&(ns>old.confidence)).sum())]
            features=[old.confidence,np.log(max(old.confidence,1e-8)),j/100,*np.log1p(wh*dims),np.log(wh[0]/wh[1]),*a,*np.eye(12)[cat],len(m),len(set(mf)),*np.std(rel,axis=0),*fstats,*neighbor,len(qlist),np.mean(lqe) if lqe else 0.]
            G.append(features); options.append(opts); valid.append(vv); target.append(ty); aq.append(q); oq.append(qopt); bind.append(bound); qids.append(qlist); labels.append(tp[j].mean())
            dr=np.asarray(distbank[s][j].xyxy); dq=float(quality([dr],[bound])[0,0]) if len(gt) else 0.
            r26.append([q,dq,float(np.max(abs(dr-a))),float(np.dot((dr-a)/wh4,(bound-a)/wh4))])
        if (ii+1)%100==0: print('prepared images',ii+1,flush=True)
    nmax=max(map(len,qids)); qi=np.full((60000,nmax),-1,int)
    for i,q in enumerate(qids): qi[i,:len(q)]=q
    np.savez_compressed(OUT/'prepared.npz',G=np.asarray(G,np.float32),options=np.asarray(options),valid=np.asarray(valid),target=np.asarray(target,np.float32),aq=np.asarray(aq),oq=np.asarray(oq),bind=np.asarray(bind),qids=qi,native=np.asarray(nrows,np.float32),labels=np.asarray(labels,np.float32),imfold=imfold)
    jsave(OUT/'metadata.json',dict(stems=stems,query_metadata=qmeta,folds=imfold,public_hashes=pubhash,native_members=member_count,unique_queries=len(nrows),max_queries_per_cluster=nmax))
    dx=np.asarray(diagnostics); rr=np.asarray(r26); matched=rr[:,0]>=.5; changed=rr[:,2]>1e-12; hi=rr[:,0]>=.9
    corr=lambda x,y:float(np.corrcoef(np.ravel(x),np.ravel(y))[0,1])
    diag=dict(matched_native_member_occurrences=len(dx),r26_changed=int(changed.sum()),r26_matched_changed=int((changed&matched).sum()),
        r26_matched_improved=int(((rr[:,1]-rr[:,0]>1e-6)&matched).sum()),r26_matched_harmed=int(((rr[:,1]-rr[:,0]<-1e-6)&matched).sum()),
        r26_high90_count=int(hi.sum()),r26_high90_improved=int(((rr[:,1]-rr[:,0]>1e-6)&hi).sum()),r26_high90_harmed=int(((rr[:,1]-rr[:,0]<-1e-6)&hi).sum()),
        r26_signed_direction_positive=float((rr[matched&changed,3]>0).mean()),native_anchor_signed_error_corr=corr(dx[:,:4],dx[:,4:8]),
        native_std_absolute_member_error_corr=corr(dx[:,12:],abs(dx[:,:4])),native_std_member_minus_anchor_absolute_error_corr=corr(dx[:,12:],abs(dx[:,:4])-abs(dx[:,4:8])),
        interpretation='Necessary mechanism diagnostic, not a repeat of R26 controlled correlations or an Oracle; pooled repeated edges, no independence claim')
    jsave(OUT/'diagnostic.json',diag)
    import psutil
    jsave(OUT/'prepare.json',dict(seconds=time.monotonic()-start,peak_working_set_bytes=psutil.Process().memory_info().peak_wset,
        features=len(G[0]),query_features=len(nrows[0]),images=600,rows=len(G),cpu_only=True,workers=0,threads=2,
        versions={k:importlib.metadata.version(k) for k in ['numpy','scikit-learn','torch','scipy']},platform=platform.platform(),exit_code=0))


_NATIVE_INDEX=None
def read_native_index():
    global _NATIVE_INDEX
    if _NATIVE_INDEX is None: _NATIVE_INDEX=read(PUBLIC/'A/native/index.json')['shards']
    return _NATIVE_INDEX


def donors(meta, eligible, seed):
    """Query-level permutation, partition-local, preserving repeated-query identity."""
    rng=np.random.default_rng(seed); out=np.arange(len(meta)); buckets=defaultdict(list); fallback=0
    for i in eligible: buckets[(meta[i][2],meta[i][3])].append(int(i))
    for key,ids in buckets.items():
        groups=defaultdict(list)
        for i in rng.permutation(ids): groups[meta[i][4]].append(int(i))
        order=list(groups); rng.shuffle(order); ordered=[i for s in order for i in groups[s]]
        shift=max(map(len,groups.values()))
        if shift*2<=len(ids):
            for i,j in zip(ordered,ordered[shift:]+ordered[:shift]): out[i]=j
        else:
            for i in ids:
                pool=[j for j in eligible if meta[j][2]==key[0] and meta[j][4]!=meta[i][4]]
                assert pool, ('No cross-scene same-class query donor',key)
                near=min(abs(meta[j][3]-meta[i][3]) for j in pool)
                pool=[j for j in pool if abs(meta[j][3]-meta[i][3])==near]
                out[i]=int(rng.choice(pool)); fallback+=1
        assert all(meta[i][4]!=meta[out[i]][4] for i in ids)
    assert set(out[eligible]).issubset(set(eligible))
    return out, fallback


def aggregate_native(data, mapping=None):
    qids=data['qids']; native=data['native'] if mapping is None else data['native'][mapping]
    mask=qids>=0; values=native[np.maximum(qids,0)]*mask[...,None]
    mean=values.sum(1)/np.maximum(mask.sum(1)[:,None],1)
    maximum=np.where(mask[...,None],values,-np.inf).max(1); maximum[~mask.any(1)]=0
    return np.c_[mean,maximum].astype(np.float32)


def action_features(G, native, data, indices):
    opts=data['options'][indices]; anchor=data['anchor'][indices]
    wh=np.maximum(anchor[:,2:]-anchor[:,:2],1e-6)
    delta=(opts-anchor[:,None,:])/np.tile(wh,(1,2))[:,None,:]
    gi=np.repeat(G[indices],5,axis=0)
    x=np.c_[gi,np.tile(np.eye(5),(len(indices),1)),delta.reshape(-1,4),np.abs(delta).reshape(-1,4)]
    if native is not None: x=np.c_[x,np.repeat(native[indices],5,axis=0)]
    return x.astype(np.float32)


def learn():
    from sklearn.ensemble import HistGradientBoostingRegressor
    import joblib
    import psutil
    from threadpoolctl import threadpool_limits
    start=time.monotonic(); data=dict(np.load(OUT/'prepared.npz')); meta=read(OUT/'metadata.json')
    base=unpack(read(PUBLIC/'data/baseline.json.gz')); stems=meta['stems']; truth=unpack(read(PUBLIC/'data/truth.json.gz'))
    data['anchor']=np.asarray([b.xyxy for s in stems for b in base[s]])
    G=data['G']; folds=np.repeat(data['imfold'],100); native=aggregate_native(data)
    config=dict(CFG['model'],random_state=27)
    logs=[]; decisions={}; models=OUT/'models'; models.mkdir(exist_ok=True)
    (OUT/'shuffle').mkdir(exist_ok=True)
    assert not (OUT/'training.json').exists(), 'Refuse to overwrite completed training'
    for mode in CFG['modes']:
        predgain=np.zeros((60000,5)); predrank=np.zeros(60000)
        for f in range(5):
            tr=np.flatnonzero(folds!=f); te=np.flatnonzero(folds==f)
            assert {meta['query_metadata'][i][4] for i in range(len(meta['query_metadata'])) if meta['query_metadata'][i][5]==f}.isdisjoint(
                {meta['query_metadata'][i][4] for i in range(len(meta['query_metadata'])) if meta['query_metadata'][i][5]!=f})
            N=None if mode=='G' else native
            fallback=0
            if mode=='S':
                qm=meta['query_metadata']; qt=np.asarray([q[5] for q in qm]); perm=np.arange(len(qm))
                for part,ids in enumerate([np.flatnonzero(qt!=f),np.flatnonzero(qt==f)]):
                    p,n=donors(qm,ids,27000+f*2+part); perm[ids]=p[ids]; fallback+=n
                N=aggregate_native(data,perm)
                np.savez_compressed(OUT/f'shuffle/fold{f}.npz',donor=perm)
            # A uses cluster-normalized action weights; absent and duplicate identity actions excluded.
            t=time.monotonic(); xa=action_features(G,N,data,tr); va=data['valid'][tr].reshape(-1)
            weights=np.repeat(1/np.maximum(data['valid'][tr].sum(1),1),5)
            model=HistGradientBoostingRegressor(**config)
            with threadpool_limits(limits=2):
                model.fit(xa[va],data['target'][tr].reshape(-1)[va],sample_weight=weights[va])
            trainsec=time.monotonic()-t; t=time.monotonic()
            predgain[te]=model.predict(action_features(G,N,data,te)).reshape(-1,5)
            infersec=time.monotonic()-t
            joblib.dump(model,models/f'A-{mode}-fold{f}.joblib',compress=3)
            logs.append(dict(arch='A',mode=mode,fold=f,train_seconds=trainsec,infer_seconds=infersec,train_rows=int(va.sum()),shuffle_fallback_queries=fallback))
            del xa,model
            X=G if N is None else np.c_[G,N]
            t=time.monotonic(); model=HistGradientBoostingRegressor(**config)
            with threadpool_limits(limits=2): model.fit(X[tr],data['labels'][tr])
            trainsec=time.monotonic()-t; t=time.monotonic(); predrank[te]=model.predict(X[te]); infersec=time.monotonic()-t
            joblib.dump(model,models/f'B-{mode}-fold{f}.joblib',compress=3)
            logs.append(dict(arch='B',mode=mode,fold=f,train_seconds=trainsec,infer_seconds=infersec,train_rows=len(tr),shuffle_fallback_queries=fallback))
            jsave(OUT/'training_progress.json',logs); print('completed',mode,f,flush=True)
        predgain[~data['valid']]=-np.inf
        chosen=predgain.argmax(1); best=predgain.max(1); use=best>0
        xy=data['anchor'].copy(); xy[use]=data['options'][np.flatnonzero(use),chosen[use]]
        score=np.sqrt(np.clip(predrank,1e-6,1)*G[:,0])
        pa={}; pb={}; offset=0
        for s in stems:
            pa[s]=[box_at(b,xy=xy[offset+j]) if use[offset+j] else b for j,b in enumerate(base[s])]
            pb[s]=[box_at(b,score=score[offset+j]) for j,b in enumerate(base[s])]; offset+=100
        for arch,pred in [('A',pa),('B',pb)]:
            write_predictions(OUT/f'predictions/{arch}-{mode}.json.gz',pred)
            sc=metrics(truth,pred); save(OUT/f'scores/{arch}-{mode}.json',sc)
            print(arch,mode,sc['mAP50-95'],flush=True)
        decisions[mode]=dict(replacements=int(use.sum()),positive_predicted_net=float(best[use].mean()) if use.any() else 0.)
        np.savez_compressed(OUT/f'decisions-{mode}.npz',chosen=chosen,use=use,predgain=predgain,predrank=predrank)
    # Mechanism-equivalent score-only control, same frozen regression complexity and blend.
    score_pred=np.zeros(60000)
    for f in range(5):
        tr=folds!=f; te=~tr
        # Monotone calibration is explicitly the B baseline, avoids adding set interactions.
        m=HistGradientBoostingRegressor(**config,monotonic_cst=[1])
        with threadpool_limits(limits=2): m.fit(G[tr,:1],data['labels'][tr])
        score_pred[te]=np.sqrt(np.clip(m.predict(G[te,:1]),1e-6,1)*G[te,0]); joblib.dump(m,models/f'B-score-fold{f}.joblib',compress=3)
    pred={s:[box_at(b,score=score_pred[i*100+j]) for j,b in enumerate(base[s])] for i,s in enumerate(stems)}
    write_predictions(OUT/'predictions/B-score.json.gz',pred); save(OUT/'scores/B-score.json',metrics(truth,pred))
    jsave(OUT/'training.json',dict(logs=logs,decisions=decisions,total_seconds=time.monotonic()-start,peak_working_set_bytes=psutil.Process().memory_info().peak_wset,exit_code=0))


def finalize():
    from r4b_evaluate import rank_diagnostics,scene_resamples
    from r9_validate_cpu import weighted_metrics
    start=time.monotonic(); man=read(PUBLIC/'data/manifest.json'); meta=read(OUT/'metadata.json'); stems=meta['stems']
    truth=unpack(read(PUBLIC/'data/truth.json.gz')); base=unpack(read(OUT/'predictions/Identity.json.gz'))
    data=dict(np.load(OUT/'prepared.npz')); blocks=defaultdict(list)
    for i,s in enumerate(stems): blocks[man['scenes'][s]].append(i)
    groups=sorted(blocks); largest=sorted(groups,key=lambda s:(-len(blocks[s]),s))[:8]
    draws=[np.ones(600,int),*scene_resamples([blocks[s] for s in groups],600,300)]
    for s in largest:
        w=np.ones(600,int); w[blocks[s]]=0; draws.append(w)
    for f in range(5): draws.append((data['imfold']==f).astype(int))
    cases=['Identity','A-G','A-N','A-S','B-G','B-N','B-S','B-score']; tables={}; results={}; size={}; loc={}; coverage={}
    for case in cases:
        pred=unpack(read(OUT/f'predictions/{case}.json.gz')); scores=read(OUT/f'scores/{case}.json')
        rank,counts,size[case]=rank_diagnostics(truth,pred,man['dims']); tables[case]=weighted_metrics(rank,counts,draws)
        assert max(abs(tables[case][0,j]-scores[k]) for j,k in enumerate(KEYS))<1e-12,case
        results[case]=dict(metrics={k:scores[k] for k in KEYS},delta_pp={k:100*(scores[k]-read(OUT/'scores/Identity.json')[k]) for k in KEYS},
            class_delta_pp={k:100*(v['AP50-95']-read(OUT/'scores/Identity.json')['per_class'][k]['AP50-95']) for k,v in scores['per_class'].items()},sha256=sha(OUT/f'predictions/{case}.json.gz'))
        xy=np.asarray([b.xyxy for s in stems for b in pred[s]]); oldxy=np.asarray([b.xyxy for s in stems for b in base[s]])
        bound=data['bind']; inter=np.maximum(0,np.minimum(xy[:,2:],bound[:,2:])-np.maximum(xy[:,:2],bound[:,:2])).prod(1)
        q=inter/np.maximum((xy[:,2:]-xy[:,:2]).prod(1)+(bound[:,2:]-bound[:,:2]).prod(1)-inter,1e-12)
        # Empty-GT rows used anchor as placeholder in prepare; exclude from matched analysis.
        delta=q-data['aq']; masks={'matched50':data['aq']>=.5,'high85':data['aq']>=.85,'high90':data['aq']>=.9,'high95':data['aq']>=.95}
        loc[case]={k:dict(n=int(m.sum()),improved=int((delta[m]>1e-6).sum()),harmed=int((delta[m]<-1e-6).sum()),net_iou=float(delta[m].sum())) for k,m in masks.items()}
        loc[case]['coordinate_changed']=int((abs(xy-oldxy).max(1)>1e-12).sum())
        covered=np.zeros(4,int); reordered=0
        for s in stems:
            reordered+=int(sorted(range(100),key=lambda j:-pred[s][j].confidence)!=list(range(100)))
            for c in range(12):
                gt=[b.xyxy for b in truth[s] if b.category==c]; boxes=[b.xyxy for b in pred[s] if b.category==c]
                if gt and boxes: covered+=(quality(boxes,gt).max(0)[:,None]>=np.array([.5,.75,.9,.95])).sum(0)
        coverage[case]=dict(gt_covered_at_50_75_90_95=covered,top100_identity_changes=0,images_reordered=reordered,boxes=60000)
        print('statistics',case,flush=True)
    pairs={}
    for a,b in [('A-N','Identity'),('A-N','A-G'),('A-N','A-S'),('B-N','Identity'),('B-N','B-G'),('B-N','B-S'),('B-G','Identity'),('B-G','B-score'),('A-G','Identity')]:
        d=100*(tables[a]-tables[b]); pairs[a+' minus '+b]=dict(point_pp=d[0],ci95_pp=np.quantile(d[1:301],[.025,.975],axis=0).T,scene_fold_pp=d[-5:,0],omit_largest_scenes_pp=dict(zip(largest,d[301:309,0])))
    jsave(OUT/'statistics.json',dict(keys=KEYS,results=results,pairs=pairs,size_diagnostics=size,localization=loc,coverage=coverage,scenes=len(groups),bootstrap=300,seed=20261124,seconds=time.monotonic()-start,
        limitations='Research scene-OOF of heads only. Fixed-prediction conditional CI, no retraining or historical selection uncertainty. Parent outputs not true OOF. H600 historical/Best87/232 shared scenes persist.',exit_code=0))
    # Record exact small export list; no native library, shared cache or third-party snapshot.
    files=[]
    for pattern in ('*.json','predictions/*.gz','scores/*.json','models/*.joblib','decisions-*.npz','logs/*/*.log','logs/*/exit_code.txt'):
        files.extend(p for p in OUT.glob(pattern) if p.is_file())
    jsave(OUT/'exports.json',dict(files={str(p).replace('\\','/'):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(set(files))}))


def main():
    p=argparse.ArgumentParser(); p.add_argument('phase',choices=['prepare','learn','finalize']); args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    source={n:sha(n) for n in ['r27_astra_research.py','r27_astra_protocol.json','r27_astra_run.ps1','r24_data.py','r9_cpu/util.py','e05_competition_eval.py','r4b_evaluate.py','r9_validate_cpu.py']}
    jsave(OUT/f'source-{args.phase}-{time.time_ns()}.json',dict(files=source,argv=sys.argv))
    globals()[args.phase]()


if __name__=='__main__': main()
