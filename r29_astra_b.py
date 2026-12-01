"""R29-B bounded CPU candidate architecture study; never imports/runs a detector."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['PYTORCH_ENABLE_MPS_FALLBACK']='0'
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[k]='2'
import argparse
from collections import defaultdict,Counter
import json
from pathlib import Path
import sys
import time
import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from e05_competition_eval import Box,score_competition,IOU_THRESHOLDS
from r24_data import read,save,sha,unpack,write_predictions
from r29_astra_core import best_quality,nms,box
from r9_cpu.util import iou_matrix
from postproc_eval import submit
import r14_astra_research as R

CFG=read('r29_astra_b_protocol.json'); OUT=Path(CFG['output']); SRC=Path(CFG['r29']); SUP=Path(CFG['supplement'])
KEYS=R.KEYS; TS=np.array([.5,.75,.9,.95])


def jsave(path,obj):
    save(path,json.loads(json.dumps(obj,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item())))


def met(gt,pred):
    s=score_competition(gt,pred);return dict(s,AP50=s['mAP50'],AP90=s['by_iou']['0.90'],AP95=s['by_iou']['0.95'])


def elapsed_guard():
    ledger=read(OUT/'execution.json')
    prior=read(SUP/'results.json')['seconds']
    seconds=prior+sum(a.get('seconds',0) for a in ledger['attempts'][:-1])+time.monotonic()-T0
    if seconds>CFG['cpu_seconds_limit']:raise TimeoutError('R29-B 2-hour compute ceiling')


def feature_quality(rows,gt):
    return best_quality(gt,rows)[0]


def prepare():
    assert not (OUT/'prepared.npz').exists()
    d=R.load();stems=d['stems'];gt=d['truth'];dims=d['dims'];plan=read(SRC/'plan.json')
    base=unpack(read(SRC/'predictions/V10.json.gz')); assert sha(SRC/'predictions/V10.json.gz')==read('r29_astra_protocol.json')['reference_sha256']
    parent=unpack(read(Path(read('mmd_r20_v10.json')['reference_report']).parent/'candidates.json.gz'))
    local=unpack(read(SUP/'pretop/Local-A.json.gz')); settings=CFG['stage2']; index=read(SRC/'inference/index.json')
    scenes=read(d['index']['h600']['scene_groups']['path'])['scene_groups']; folds=np.zeros(600,int)
    for f,(_,te) in enumerate(GroupKFold(5).split(stems,groups=[scenes[s] for s in stems])):folds[te]=f
    G=[];L=[];opts=[];valid=[];delta=[];aquality=[];lquality=[];small=[];expert=[];bind=[]
    rescues={};opps={};aggregate=Counter();family_coverage=defaultdict(list);score_conflict=[]
    hashes={'protocol':sha('r29_astra_b_protocol.json'),'original':sha(SRC/'evaluation.json'),'index':sha(SRC/'inference/index.json'),
            'local_A':sha(SUP/'pretop/Local-A.json.gz'),'V10':sha(SRC/'predictions/V10.json.gz')}
    for ii,s in enumerate(stems):
        elapsed_guard();p=SRC/'inference'/f'{s}.json.gz';assert sha(p)==index['shards'][s];raw=read(p)
        rr=local[s];rxy=np.asarray([b.xyxy for b in rr]);rc=np.array([b.category for b in rr]);rs=np.array([b.confidence for b in rr])
        # Each crop contributes at most one strongest agreeing observation. Source identities retained.
        support=np.zeros(len(rr),int);viewstats=[[] for _ in rr]
        for k in range(4):
            vv=unpack({'s':raw['views'][str(k)]['accepted']})['s'];win=plan[s]['windows'][k]
            for c in range(12):
                ids=np.flatnonzero(rc==c);v=[b for b in vv if b.category==c and b.confidence>=settings['local_min_score']]
                if not len(ids) or not v:continue
                mm=iou_matrix(rxy[ids],np.array([b.xyxy for b in v]))
                for j,i in enumerate(ids):
                    choices=np.flatnonzero(mm[j]>=settings['view_agreement_iou'])
                    if len(choices):
                        b=max((v[z] for z in choices),key=lambda b:b.confidence);support[i]+=1
                        xy=np.asarray(b.xyxy)*np.tile(dims[s],2);margin=min(xy[0]-win[0],xy[1]-win[1],win[2]-xy[2],win[3]-xy[3])/max(1,min(win[2]-win[0],win[3]-win[1]))
                        viewstats[i].append([b.confidence,margin,*b.xyxy])
        fams={'W':parent[s],'F':d['banks']['F'][s],'D':d['banks']['D'][s],'R':d['banks']['R'][s],
              'Y':sum((d['banks'][n][s] for n in d['yolo']),[])}
        fsupport=np.zeros((len(rr),5));fscore=np.zeros((len(rr),5))
        qloc,_=best_quality(rr,gt[s])
        for fi,(fam,banks) in enumerate(fams.items()):
            q,_=best_quality(banks,gt[s]);family_coverage[fam].extend(zip(q,qloc))
            for c in range(12):
                ids=np.flatnonzero(rc==c);bb=[b for b in banks if b.category==c and b.confidence>=.05]
                if not len(ids) or not bb:continue
                mm=iou_matrix(rxy[ids],np.array([b.xyxy for b in bb]));sc=np.array([b.confidence for b in bb])
                fsupport[ids,fi]=mm.max(1);fscore[ids,fi]=np.where(mm>=.5,sc[None,:],0).max(1)
        ax=np.asarray([b.xyxy for b in base[s]]);ac=np.array([b.category for b in base[s]])
        scores=np.array([b.confidence for b in base[s]]);match=iou_matrix(ax,rxy);match[ac[:,None]!=rc[None,:]]=0
        rgood=(rs>=settings['local_min_score'])&(support>=settings['minimum_crop_support'])&((fsupport[:,1:]>=.5).sum(1)>=settings['minimum_other_family_support'])
        protected=match[scores>=settings['global_protection_score']].max(0) if (scores>=settings['global_protection_score']).any() else np.zeros(len(rr))
        ids=np.flatnonzero(rgood&(protected<.5))
        rescues[s]=[Box(rr[i].category,rr[i].xywh,rr[i].confidence*settings['local_score_scale']) for i in ids]
        aggregate['rescue_proposals']+=len(ids)
        for j,a in enumerate(base[s]):
            choices=np.flatnonzero((match[j]>=settings['association_iou'])&(rs>=settings['local_min_score']))
            # Best cross-view consensus, then score; no GT-based choice.
            i=max(choices,key=lambda i:(int(support[i]),float(rs[i]),-int(i))) if len(choices) else -1
            b=rr[i] if i>=0 else a;xy=np.asarray(b.xyxy);awh=np.maximum(np.array(a.xywh[2:]),1e-6)
            gg=[g for g in gt[s] if g.category==a.category]
            if gg:
                qq=iou_matrix(ax[j:j+1],np.array([g.xyxy for g in gg]))[0];target=np.asarray(gg[int(qq.argmax())].xyxy);qa=float(qq.max())
                qo=float(iou_matrix(xy[None,:],target[None,:])[0,0])
            else:target=ax[j];qa=qo=0.
            # Smooth threshold utility avoids discontinuous single-IoU regression; same GT for both.
            def utility(q):return float(np.clip((q-np.array(IOU_THRESHOLDS))/.05+.5,0,1).mean())
            dv=utility(qo)-utility(qa)
            others=np.sort(match[j])[::-1];effective=np.sqrt(a.xywh[2]*a.xywh[3])*1024
            geometry=[a.confidence,j/100,a.category,*a.xywh,np.log(max(effective,1e-5)),effective<96,
                      float(((ac==a.category)&(scores>a.confidence)).sum()),float((scores>.05).sum())]
            if i>=0:
                v=np.array(viewstats[i]);rel=(xy-ax[j])/np.tile(awh,2)
                detail=[b.confidence,match[j,i],support[i],*rel,*fsupport[i],*fscore[i],
                    float(v[:,0].mean()) if len(v) else 0,float(v[:,0].std()) if len(v) else 0,
                    float(v[:,1].min()) if len(v) else 0,float(v[:,1].mean()) if len(v) else 0,
                    float(np.std(v[:,2:],axis=0).mean()) if len(v) else 0,
                    int(len(choices)),float(others[1]) if len(others)>1 else 0.]
            else:detail=[0.]*24
            assert len(detail)==24,len(detail)
            G.append(geometry);L.append(detail);opts.append(xy);valid.append(i>=0);delta.append(dv);aquality.append(qa);lquality.append(qo);bind.append(target);small.append(effective<96)
            expert.append(bool(i>=0 and rgood[i] and effective<settings['expert_effective_side_max'] and a.confidence>=settings['expert_anchor_min_score']))
        # Output compact label-free per-image detail to reproduce mechanisms/deployment.
        opps[s]=dict(local_rows=len(rr),multi_view=int((support>=2).sum()),other_support=int(((fsupport[:,1:]>=.5).sum(1)>=1).sum()),rescue=len(rescues[s]))
    np.savez_compressed(OUT/'prepared.npz',G=np.asarray(G,dtype=np.float32),L=np.asarray(L,dtype=np.float32),options=np.asarray(opts),
        valid=np.asarray(valid),delta=np.asarray(delta),aq=np.asarray(aquality),lq=np.asarray(lquality),bind=np.asarray(bind),
        small=np.asarray(small),expert=np.asarray(expert),fold=np.repeat(folds,100),imfold=folds)
    write_predictions(OUT/'rescue_proposals.json.gz',rescues)
    complement={}
    for fam,v in family_coverage.items():
        a=np.array(v);complement[fam]=dict(parent_coverage=(a[:,0,None]>=TS).sum(0),local_coverage=(a[:,1,None]>=TS).sum(0),
            local_only=((a[:,1,None]>=TS)&(a[:,0,None]<TS)).sum(0),parent_only=((a[:,0,None]>=TS)&(a[:,1,None]<TS)).sum(0))
    ar=np.array(aquality);lq=np.array(lquality);vv=np.array(valid);ex=np.array(expert)
    jsave(OUT/'prepared.json',dict(stems=stems,scenes={s:scenes[s] for s in stems},hashes=hashes,G_dim=len(G[0]),L_dim=len(L[0]),
        rows=len(G),candidate_available=int(vv.sum()),expert_selected=int(ex.sum()),rescue_proposals=sum(map(len,rescues.values())),
        selected_diagnostic=dict(improved=int(((lq>ar+1e-6)&ex).sum()),harmed=int(((lq<ar-1e-6)&ex).sum()),
            high90_harmed=int(((ar>=.9)&(lq<ar-1e-6)&ex).sum())),complementarity=complement,per_image=opps))
    print('R29B prepared',len(G),'anchors',sum(expert),'expert',sum(map(len,rescues.values())),'rescue',flush=True)


def get_data():
    meta=read(OUT/'prepared.json');stems=meta['stems'];data=dict(np.load(OUT/'prepared.npz'))
    base=unpack(read(SRC/'predictions/V10.json.gz'));gt=R.load(members=False)['truth'];return meta,stems,data,base,gt


def evaluate_case(name,pred,actions=None):
    path=OUT/'scores'/f'{name}.json';assert not path.exists(),name
    gt=R.load(members=False)['truth'];score=met(gt,pred);write_predictions(OUT/'predictions'/f'{name}.json.gz',pred)
    jsave(path,dict(metrics=score,delta_v10_pp=100*(score['mAP50-95']-.5846211900083598),actions=actions,
        prediction_sha256=sha(OUT/'predictions'/f'{name}.json.gz')))
    print(name,score['mAP50-95'],100*(score['mAP50-95']-.5846211900083598),flush=True)


def architectures():
    meta,stems,data,base,gt=get_data();rescue=unpack(read(OUT/'rescue_proposals.json.gz'))
    cases={n:{} for n in CFG['stage2']['architectures']}
    for i,s in enumerate(stems):
        expert=[]
        for j,b in enumerate(base[s]):
            z=i*100+j;expert.append(box(b.category,data['options'][z],b.confidence) if data['expert'][z] else b)
        # Anchor scores/coordinates remain intact in Rescue; only new candidates compete for the cap.
        cases['Rescue'][s]=submit(base[s]+rescue[s],0)
        cases['Expert'][s]=expert
        cases['Expert-Rescue'][s]=submit(expert+rescue[s],0)
    for n,pred in cases.items():elapsed_guard();evaluate_case(n,pred,dict(expert=int(data['expert'].sum()) if 'Expert' in n else 0,rescue=sum(map(len,rescue.values())) if 'Rescue' in n else 0))


def shuffle_details(ids,meta,stems,data,rng):
    """Feature-only conditional donor control, no access to labels/quality targets."""
    ids=np.asarray(ids);out=np.empty(len(ids),int);groups=defaultdict(list)
    scene=np.array([meta['scenes'][stems[i//100]] for i in ids]);cat=data['G'][ids,2].astype(int)
    scale=np.asarray(data['G'][ids,7]);band=np.digitize(scale,np.log([16,32,64]))
    for j,key in enumerate(zip(cat,band)):groups[key].append(j)
    fallback=0;nulls=0
    for key,positions in groups.items():
        buckets=defaultdict(list)
        for j in positions:buckets[scene[j]].append(j)
        names=list(buckets);rng.shuffle(names);seq=[]
        for n in names:
            rr=buckets[n];rng.shuffle(rr);seq+=rr
        mx=max(map(len,buckets.values()));seq=np.array(seq)
        if mx<=len(seq)/2:
            donor=np.roll(seq,mx)
            assert (scene[seq]!=scene[donor]).all()
            out[seq]=ids[donor]
        else:
            for j in positions:
                pool=np.flatnonzero((cat==cat[j])&(scene!=scene[j]))
                if not len(pool):
                    out[j]=-1;nulls+=1;continue
                dist=abs(scale[pool]-scale[j]);closest=pool[dist==dist.min()]
                out[j]=ids[int(rng.choice(closest))];fallback+=1
    good=out>=0
    assert set(out[good]).issubset(set(ids))
    assert all(meta['scenes'][stems[a//100]]!=meta['scenes'][stems[b//100]] for a,b in zip(ids[good],out[good]))
    assert np.array_equal(data['G'][ids[good],2],data['G'][out[good],2])
    return out,fallback,nulls


def learn():
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor
    meta,stems,data,base,gt=get_data();cfg=read('r29_astra_b_learning.json')
    assert not (OUT/'learning.json').exists()
    save(OUT/'learning_frozen.json',dict(config=cfg,sha256=sha('r29_astra_b_learning.json'),prepared_sha256=sha(OUT/'prepared.npz')))
    eligible=data['valid']&data['small']&(data['G'][:,0]>=.03)
    common=np.c_[data['G'],data['L'][:,[0,1,3,4,5,6]]]
    extra=data['L'][:,[2,*range(7,24)]]
    # There are18 additional fields: support1, families10, view summaries5, competition2.
    assert common.shape[1]==17 and extra.shape[1]==18
    y=np.maximum(data['delta'],0)+cfg['risk_harm']*np.minimum(data['delta'],0)
    logs=[];donors={};predicted={mode:np.zeros(len(y)) for mode in cfg['modes']}
    models=OUT/'models';models.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(cfg['seed'])
    for f in range(5):
        tr=np.flatnonzero(eligible&(data['fold']!=f));te=np.flatnonzero(eligible&(data['fold']==f))
        trsc={meta['scenes'][stems[i//100]] for i in tr};tesc={meta['scenes'][stems[i//100]] for i in te}
        assert trsc.isdisjoint(tesc)
        trdon,trfb,trnull=shuffle_details(tr,meta,stems,data,rng);tedon,tefb,tenull=shuffle_details(te,meta,stems,data,rng)
        donors[f'train_{f}']=trdon;donors[f'test_{f}']=tedon;donors[f'train_ids_{f}']=tr;donors[f'test_ids_{f}']=te
        for mode in cfg['modes']:
            elapsed_guard();t=time.monotonic()
            if mode=='Global':Xtr,Xte=common[tr],common[te]
            else:
                etr=extra[np.maximum(trdon,0) if mode=='Shuffle' else tr].copy()
                ete=extra[np.maximum(tedon,0) if mode=='Shuffle' else te].copy()
                if mode=='Shuffle':etr[trdon<0]=0;ete[tedon<0]=0
                Xtr=np.c_[common[tr],etr];Xte=np.c_[common[te],ete]
            model=HistGradientBoostingRegressor(**cfg['model'],random_state=29)
            model.fit(Xtr,y[tr]);v=model.predict(Xte);predicted[mode][te]=v
            joblib.dump(model,models/f'{mode}-fold{f}.joblib',compress=3)
            logs.append(dict(fold=f,mode=mode,train=len(tr),test=len(te),train_scenes=len(trsc),test_scenes=len(tesc),
                shuffle_train_fallback=trfb,shuffle_test_fallback=tefb,shuffle_train_null=trnull,shuffle_test_null=tenull,seconds=time.monotonic()-t))
    diagnostics={}
    for mode,v in predicted.items():
        use=eligible&(v>cfg['minimum_gain']);pred={}
        for ii,s in enumerate(stems):
            pred[s]=[box(b.category,data['options'][ii*100+j],b.confidence) if use[ii*100+j] else b for j,b in enumerate(base[s])]
        diagnostics[mode]=dict(eligible=int(eligible.sum()),selected=int(use.sum()),positive_realized=int((data['delta'][use]>0).sum()),
            negative_realized=int((data['delta'][use]<0).sum()),utility_sum=float(data['delta'][use].sum()),
            high90_changed=int((use&(data['aq']>=.9)).sum()),high90_harmed=int((use&(data['aq']>=.9)&(data['lq']<data['aq']-1e-6)).sum()),
            selected_prediction_mean=float(v[use].mean()) if use.any() else None)
        evaluate_case('Learn-'+mode,pred,diagnostics[mode])
    np.savez_compressed(OUT/'learning_predictions.npz',**predicted,eligible=eligible)
    np.savez_compressed(OUT/'shuffle_donors.npz',**donors)
    jsave(OUT/'learning.json',dict(logs=logs,diagnostics=diagnostics,config_sha256=sha('r29_astra_b_learning.json'),
        eligible=int(eligible.sum()),target_positive=int((y[eligible]>0).sum()),target_negative=int((y[eligible]<0).sum()),
        feature_dims=dict(common=17,additional=18),scene_oof=True))


def finalize():
    from r4b_evaluate import rank_diagnostics,scene_resamples
    from r9_validate_cpu import weighted_metrics
    meta,stems,data,base,gt=get_data();dims=R.load(members=False)['dims'];blocks=defaultdict(list)
    for i,s in enumerate(stems):blocks[meta['scenes'][s]].append(i)
    draws=[np.ones(600,int),*scene_resamples([blocks[g] for g in sorted(blocks)],600,300)]
    for f in range(5):draws.append((data['imfold']==f).astype(int))
    tables={};results={};sizes={};coverage={};localization={};gates={}
    objects=read(SRC/'objects.json.gz');by=defaultdict(list)
    for r in objects:by[r['stem']].append(r)
    paths={'V10':SRC/'predictions/V10.json.gz',**{p.stem.removesuffix('.json'):p for p in (OUT/'predictions').glob('*.json.gz')}}
    for n,p in paths.items():
        elapsed_guard();pred=unpack(read(p));pred={s:pred[s] for s in stems};score=met(gt,pred)
        rank,count,size=rank_diagnostics(gt,pred,dims);tab=weighted_metrics(rank,count,draws)
        assert max(abs(tab[0,j]-score[k]) for j,k in enumerate(KEYS))<1e-12
        tables[n]=tab;results[n]=score;sizes[n]=size
        cov=np.zeros((3,4),int);new=np.zeros(4,int);lost=np.zeros(4,int);newold=np.zeros(4,int)
        for s in stems:
            q,_=best_quality(pred[s],gt[s])
            for r,v in zip(by[s],q):
                cov[r['band']]+=(v>=TS);new+=((v>=TS)&(r['q_union']<TS));lost+=((v<TS)&(r['q_base']>=TS));newold+=((v>=TS)&(r['q_base']<TS))
        coverage[n]=dict(by_size=cov,new_vs_union=new,new_vs_v10=newold,lost_vs_v10=lost,rows=sum(map(len,pred.values())))
    pairs={};th=read('r29_astra_protocol.json')['admission']
    for n in paths:
        if n=='V10':continue
        delta=100*(tables[n]-tables['V10']);pairs[n]=dict(point_pp=delta[0],ci95_pp=np.quantile(delta[1:301],[.025,.975],axis=0).T,fold_pp=delta[301:,0])
        classd={c:100*(v['AP50-95']-results['V10']['per_class'][c]['AP50-95']) for c,v in results[n]['per_class'].items()}
        smallnet=int((coverage[n]['by_size'][:2,1]-coverage['V10']['by_size'][:2,1]).sum())
        checks=dict(map_gain=delta[0,0]>=th['map_delta_pp'],ci_positive=pairs[n]['ci95_pp'][0,0]>0,sm_coverage=smallnet>=10,
            classes=sum(v>0 for v in classd.values())>=3,folds=sum(delta[301:,0]>0)>=4,
            high_iou=not(any(pairs[n]['ci95_pp'][j,1]<0 for j in (3,4)) or all(delta[0,j]<0 for j in (3,4))),
            new_visual_candidates=read(SRC/'evaluation.json')['novelty']['A']['counts']['new_vs_raw_union_0.75']>=10)
        gates[n]=dict(checks={k:bool(v) for k,v in checks.items()},passed=bool(all(checks.values())),class_delta_pp=classd,
            small_medium_net75=smallnet,production_authorized=False)
    # L vs geometric-only vs no-local controls, if the conditional stage was authorized/frozen.
    for a,b in [('Learn-Local','Learn-Global'),('Learn-Local','Learn-Shuffle')]:
        if a in tables and b in tables:
            dd=100*(tables[a]-tables[b]);pairs[a+' minus '+b]=dict(point_pp=dd[0],ci95_pp=np.quantile(dd[1:301],[.025,.975],axis=0).T)
    jsave(OUT/'statistics.json',dict(results=results,pairs=pairs,area_restricted=sizes,coverage=coverage,gates=gates,keys=KEYS,
        caveat='Adaptive exploratory selection, not independent confirmation. Conditional fixed-prediction CI excludes search/parent selection. Learning, if present, uses scene OOF only.'))
    print('R29B final statistics saved',flush=True)


def main():
    global T0
    a=argparse.ArgumentParser();a.add_argument('phase',choices=['prepare','architectures','learn','finalize']);args=a.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);ledger=read(OUT/'execution.json') if (OUT/'execution.json').exists() else dict(attempts=[])
    assert all(v.get('finished') for v in ledger['attempts']), 'Review interrupted CPU attempt before recovery'
    attempt=dict(phase=args.phase,start_utc_ns=time.time_ns(),source=sha(__file__),config=sha('r29_astra_b_protocol.json'),finished=False)
    archive=OUT/'sources'/f'{args.phase}-{attempt["start_utc_ns"]}'
    archive.mkdir(parents=True,exist_ok=False)
    for p in [Path(__file__),Path('r29_astra_b_protocol.json'),Path('r29_astra_b_learning.json')]:
        if p.is_file():(archive/p.name).write_bytes(p.read_bytes())
    ledger['attempts'].append(attempt);save(OUT/'execution.json',ledger);T0=time.monotonic()
    try:
        with threadpool_limits(limits=2):globals()[args.phase]()
        attempt['exit_code']=0
    except BaseException:
        attempt['exit_code']=1;raise
    finally:
        attempt.update(finished=True,seconds=time.monotonic()-T0);save(OUT/'execution.json',ledger)


if __name__=='__main__':main()
