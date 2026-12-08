"""R32 admitted X joint matrix. Called by the Windows-only R32 CPU study runner."""
import gc
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor


def run(M, phase, args):
    if phase=='deploy':
        assert len(args)==1 and args[0] in ('TriCredit-Final','Refit-Final','Refit-Best','LocalCredit-Final')
        deploy(M,args[0]); return
    assert phase=='x' and not args
    H=M.H; R=M.R; P=M.P
    config=R.read('r32_astra_x_config.json'); root=Path(config['managed_dir']); complete=root/'complete.json'
    complete_record=R.read(complete); assert complete_record['exit_code']==0; admit={'complete_sha256':P.sha(complete)}
    for tag in ('train',*(k+'-'+m for k in ('best','final') for m in ('collect','native_score','score'))):
        stage=R.read(root/tag/'completed.json'); assert stage['exit_code']==0 and stage['cleanup_ok'] and stage['identity']==complete_record['identity']
    d,ss,gt,names,weights,local=M.base(); fid,groups=M.folds(d); raw,records=M.witness_inputs(ss); xn=[]; xq={}; xinfo={}
    for tag in config['checkpoint_tags']:
        folder=root/tag.lower(); score_path=root/(tag.lower()+'-score-output')/'report.json'; scored=R.read(score_path)
        assert scored['exit_code']==0 and not scored['preview'] and scored['validation']['fusion_eligible'] and scored['validation']['candidate_hash_verified'] and scored['validation']['checkpoint_hash_verified'] and scored['validation']['candidate_coverage_verified']
        report=P.read(folder/'report.json'); assert report==scored['candidate'] and report['architecture']=='DEIMv2-DINOv3-X'
        cfg={**{k:report[k] for k in ('checkpoint_sha256','candidate_sha256','checkpoint_epoch')},'report_sha256':P.sha(folder/'report.json'),'r28_score_sha256':P.sha(score_path)}; admit[tag]=cfg
        assert report['checkpoint_selection_bias'] is (tag=='Best') and (tag!='Final' or report['checkpoint_epoch']==100)
        report,bank,gate=P.validate_candidate_dir(folder,ss,'deim'); assert gate['fusion_eligible'] and gate['checkpoint_hash_verified'] and not report['h600_training_overlap']
        assert report['inference']['precision']=='FP32' and report['inference']['loader']=='official validation RGB square1024/ImageNet normalize'
        xinfo[tag]=dict(**cfg,loaded_ema_sha256=report['loaded_ema_sha256'],checkpoint_path=report['checkpoint_path'],gate=gate,inference=report['inference'])
        xq[tag]={s:H.q(bank[s],gt[s]) for s in ss}; xn.append({s:R.nms(bank[s],.7) for s in ss}); del bank; gc.collect()
    M.dump('admission.json',dict(managed_complete=str(complete),config=admit,identities=xinfo,witness_sources=records,matrix_config_sha256=P.sha('r32_astra_x_config.json')))
    nms=[{s:R.nms(b[s],.7) for s in ss} for b in raw]; qraw={k:{s:H.q(b[s],gt[s]) for s in ss} for k,b in zip(('R6','R7'),raw)}; del raw; gc.collect()
    hist=historical(M,ss,gt)
    rawq={k:np.concatenate([v[s] for s in ss]) for k,v in {**qraw,**xq}.items()}; del qraw,xq
    tags=config['checkpoint_tags']; pools={k:{} for k in tags}; static={k:{} for t in tags for k in ('V12-'+t,'Cross-'+t)}; local_pool={}
    a1024=d['banks']['a1024']; src=d['sources']['a1024']; assert names[0]=='a1024' and src['id']=='F1/a1024' and src['json_selector']=='members.a1024.predictions'
    assert src['checkpoint_sha256']=='d83f2c95df6ef35e4a40a8a73cc33e13e23651ed7d8818f0e6e11b47162de2bf' and src['inference']=={'imgsz':1024,'horizontal_flip':False} and src['postprocess'].startswith('YOLO class-aware NMS .70/')
    asset=Path(R.read(H.CFG['v12_recipe'])['assets']); prod=R.read(asset)['members'][0]; assert prod['id']=='a1024' and prod['weight']==src['f1_weight'] and weights[0]==.5*3.5/11
    M.dump('local-witness.json',dict(h600_member=src,production_member_spec=prod,production_manifest_sha256=P.sha(asset),additional_nms=False,production_v12_index=0,modality='frozen RGBDT YOLO11s (visible BGR, IR BGR, depth = 7 channels); standard 1024',witness_order=['a1024-as-is','XFinal-NMS70']))
    for i,s in enumerate(ss):
        if i%50==0: H.safe_memory()
        per=M.base_per(d,s,names,local); cross=per+[n[s] for n in nms]
        for t,xnms in zip(tags,xn):
            v12x=M.fuse(per+[xnms[s]],.75,weights+[4]); static['V12-'+t][s]=M.submit(v12x,0)
            if t=='Final':
                assert per[0] is a1024[s]; local_pool[s]=M.pretop(v12x); assert M.submit(local_pool[s],0)==static['V12-Final'][s]
            fused=M.fuse(cross+[xnms[s]],.75,weights+[.5,.5,4]); pools[t][s]=M.pretop(fused)
            static['Cross-'+t][s]=M.submit(pools[t][s],0); assert static['Cross-'+t][s]==M.submit(fused,0)
    del d['banks'],local; gc.collect()
    for n,rows in static.items(): M.score(n,gt,rows)
    del static; gc.collect()
    names=['V12','Cross','RealCredit','LocalCredit-Final']; pairs=[('LocalCredit-Final','V12-Final'),('LocalCredit-Final','V12-Best')]
    fit_native(M,local_pool,ss,gt,fid,[a1024,xn[0]],None,'LocalCredit-Final'); del local_pool,a1024; gc.collect()
    for t,xt in zip(tags,xn):
        p=pools.pop(t); a='V12-'+t; b='Cross-'+t; refit='Refit-'+t; tr=refit+'-transfer'
        out=M.fit_oof(p,ss,gt,fid,nms,refit,transfer=True)
        for k,rows in out.items(): M.score(k,gt,rows)
        del out; names += [a,b,refit,tr]; pairs.extend([(b,a),(tr,b),(refit,b),(refit,tr)])
        if t=='Final':
            name='TriCredit-Final'; fit_native(M,p,ss,gt,fid,nms,xt,name); names.append(name); pairs.extend([(name,refit),(name,tr),(name,b)])
        del p; gc.collect()
    pairs.extend([(k,r) for k in names[3:] for r in ('V12','Cross','RealCredit')]); pairs.extend([(k+'-Best'+s,k+'-Final'+s) for k,s in [('V12',''),('Cross',''),('Refit',''),('Refit','-transfer')]])
    qs=M.summary(d,groups,fid,names,list(dict.fromkeys(pairs)))
    coverage(M,ss,gt,hist,rawq,qs)


def historical(M,ss,gt):
    H=M.H; R=M.R; root=H.R29
    M.require_hash(root/'objects.json.gz','4c845ed179b5b8b2acaa4a092b480ec3eec1b518ddad983e07807380f223f7bb')
    M.require_hash(root/'inference/index.json','e72989095f13f7d244120d2efa2d537aeca658cae4b648fa08e3908cad9073b3')
    ix=R.read(root/'inference/index.json'); prior={(r['stem'],r['j']):r['q_union'] for r in R.read(root/'objects.json.gz')}; assert len(prior)==4028
    hist=[]
    for s in ss:
        shard=root/'inference'/(s+'.json.gz'); M.require_hash(shard,ix['shards'][s]); v=R.read(shard)['views']; accepted=R.unpack({'s':sum((v[str(k)]['accepted'] for k in range(4)),[])})['s']; hist.extend(np.maximum(H.q(accepted,gt[s]),[prior[s,j] for j in range(len(gt[s]))]))
    return np.array(hist)


def fit_native(M,pool,ss,gt,fid,nms,xn,name):
    def feat(s):
        x=M.features(pool[s],nms[0][s],nms[1][s]); return x if xn is None else np.column_stack((x,M.H.credit(pool[s],xn[s]))).astype(np.float32)
    x=np.vstack([feat(s) for s in ss]); y=np.concatenate([M.H.target(pool[s],gt[s]) for s in ss]); sizes=[len(pool[s]) for s in ss]; rowfold=np.repeat(fid,sizes); assert x.shape==(len(y),32 if xn is None else 44)
    pred=np.full(len(y),np.nan); models={}
    for j in range(5):
        te=rowfold==j; model=HistGradientBoostingRegressor(**M.H.CFG['head']).fit(x[~te],y[~te]); pred[te]=model.predict(x[te]); mp=M.E.parent/'heads'/f'{name}-{j}.joblib'; mp.parent.mkdir(exist_ok=True); assert not mp.exists(); joblib.dump(model,mp); models[str(mp)]=M.P.sha(mp)
    assert np.isfinite(pred).all(); ix=np.cumsum([0,*sizes]); M.score(name,gt,{s:M.rerank(pool[s],pred[ix[i]:ix[i+1]]) for i,s in enumerate(ss)})
    M.dump('training/'+name+'.json',dict(rows=len(y),nonzero_target=int(sum(y>0)),features=x.shape[1],models=models,fold_manifest=M.CFG['r31_split'],params=M.H.CFG['head'],full_head_used=False))
    p=M.E.parent/'features'/(name+'.npz'); p.parent.mkdir(exist_ok=True); assert not p.exists(); np.savez_compressed(p,x=x,y=y); M.dump('fit-input/'+name+'.json',dict(path=str(p),sha256=M.P.sha(p)))


def coverage(M,ss,gt,hist,raw,final):
    ids=[(s,j) for s in ss for j in range(len(gt[s]))]; out={}; expected=M.R.read(M.H.E/'build.json')['history_plus_raw_four_windows']
    for t in M.H.TS:
        h=hist>=t; hit={k:q>=t for k,q in raw.items()}; unique={k:m&~h for k,m in hit.items()}; r=unique['R6']|unique['R7']; ref=expected[str(t)]; assert int(h.sum())==ref['hist'] and int(r.sum())==ref['R6_only_vs_hist']+ref['R7_only_vs_hist']-ref['shared_new']
        row=dict(historical=int(h.sum()),native_hits={k:int(m.sum()) for k,m in hit.items()},route2_new=int(r.sum()),best_final_new_intersection=int(sum(unique['Best']&unique['Final'])),endpoints={})
        for k in ('Final','Best'):
            u=unique[k]; z=u&~r; row['endpoints'][k]=dict(new_vs_historical=int(u.sum()),overlap_route2_union=int(sum(u&r)),overlap_r6=int(sum(u&unique['R6'])),overlap_r7=int(sum(u&unique['R7'])),x_only=int(z.sum()),route2_only=int(sum(r&~u)),union_new=int(sum(u|r)),x_only_gt=[ids[i] for i in np.flatnonzero(z)],top100_hit_of_x_only={n:int(sum((q>=t)&z)) for n,q in final.items()})
        out[str(t)]=row
    M.dump('raw_coverage.json',dict(thresholds=M.H.TS,ground_truth=len(ids),baseline='R29 original raw union + all four accepted-window shards; S = each source raw same-class per-GT maxIoU, prior to NMS',rows=out))


def deploy(M,selection):
    ready=[p.parent.parent for p in M.OUT.glob('x-*/evidence/execution.json') if (p.parent.parent/'logs/exit_code.txt').read_text().strip()=='0']; assert len(ready)==1
    root=ready[0]; fit=M.R.read(root/'evidence/fit-input'/(selection+'.json')); M.require_hash(fit['path'],fit['sha256'])
    with np.load(fit['path'],allow_pickle=False) as v: x,y=v['x'],v['y']
    assert len(x)==len(y) and x.shape[1]==(44 if selection=='TriCredit-Final' else 32)
    head=HistGradientBoostingRegressor(**M.H.CFG['head']).fit(x,y); p=M.E.parent/(selection+'-full.joblib'); assert not p.exists(); joblib.dump(head,p)
    M.dump('deployment.json',dict(name=selection,path=str(p),sha256=M.P.sha(p),rows=len(y),features=x.shape[1],fit_input=fit,scored_on_training_labels=False))
