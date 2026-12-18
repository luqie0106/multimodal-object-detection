"""Fixed mature S0 replay. Independent read-only assets; H600 labels only after seal."""
from __future__ import annotations
import os,pickle,sys,time
from dataclasses import replace
import numpy as np
from extension import ROOT,OUT,CORE,AUTHOR,OLD_QF_SHA,read,put,chk,sha,prepared,schema

def main():
    assert __debug__ and sys.argv[1:2]==[AUTHOR] and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert len(os.sched_getaffinity(0))==1
    sys.path[:0]=[str(CORE),str(ROOT)]
    chk(CORE/'core.py')
    import core as O
    from r9_cpu.d2_rt_duplicates_lib import nms
    from postproc_eval import fuse,submit
    from research.r44_production.fusion import make_pool,pool_features
    from guidance_only import ADD_WEIGHT
    meta=read(OUT/'reserve-receipt.json')
    assert meta['old_B2_sha']=='42c813e597f86e528c8e65feacc4adc4c6bdf3b469cec8edeca7ee7996ad0c98'
    assert (meta['existing'],meta['exported'],meta['native_exact'],meta['learned_head_used'])==(371,229,600,False)
    assert meta['native_sha']==OLD_QF_SHA and ADD_WEIGHT==2.
    data=read(chk(OUT/'B2-full-600.json.gz',meta['merged_sha']))
    ids=prepared('identity.json'); native=prepared('dense_native.json.gz')
    assert data['NATIVE']==native and set(O.stems)==set(ids['val'])
    conf={'P2E2':38.5,'P13E2':42.5}
    names=[k for k,*_ in O.streams];assert len(names)==len(set(names))==25
    assert all(k in names for k in ('C3','RF-native-Final','ECDet','XFinal','C4','Best','R6','R7'))
    assert not any('Dense' in k for k in names)
    for arm in ('NATIVE','GUIDANCE'):schema(data[arm],100,O.stems)
    banks={a:O.E.unpack({k:data[a][k] for k in O.stems}) for a in ('NATIVE','GUIDANCE')}
    preds={}; refs={}
    def row(b):
        return (b.category,tuple(b.xywh),b.confidence)
    for name,total in conf.items():
        O.switch(name);w=O.ww.tolist()
        assert sum(w)==total and w[names.index('C3')]==4 and w[names.index('ECDet')]==2
        siblings={a:{} for a in ('REF','Dense-native+2','Dense-GUIDANCE+2')}
        for i,s in enumerate(O.stems):
            per=[bank[s] for _,bank,_ in O.streams]
            witnesses=[per[O.ix[k]] for k in ('R6','R7')]
            def replay(inputs,ww,tw):
                fused=fuse(inputs,.75,ww)
                pool,kinds=make_pool(fused,O.c4[s],O.best[s],tw,O.cfg['best_weight'])
                rc=np.clip(O.heads[O.fold[s]].predict(pool_features(pool,*witnesses,kinds,'TransferExpanded')),.001,1.)
                return submit(nms([replace(b,confidence=float(np.sqrt(b.confidence*v))) for b,v in zip(pool,rc)],.90),0)
            reference=replay(per,w,total)
            assert list(map(row,reference))==list(map(row,O.refs[name][s])),('REF mismatch',name,s,i)
            siblings['REF'][s]=reference
            for a in ('NATIVE','GUIDANCE'):
                label='Dense-native+2' if a=='NATIVE' else 'Dense-GUIDANCE+2'
                siblings[label][s]=replay(per+[banks[a][s]],w+[ADD_WEIGHT],total+ADD_WEIGHT)
            if (i+1)%100==0:print('replayed exact REF and both fixed arms',name,i+1,flush=True)
        preds.update({name+'/'+k:v for k,v in siblings.items()})
        refs[name]=len(siblings['REF'])
    p=OUT/'sealed-s0.pkl'; tmp=p.with_suffix('.tmp')
    with tmp.open('xb') as f:pickle.dump(preds,f,5);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
    seal=sha(p)
    S,truth,ws,cnt,keys=O.evaluation()
    scopes={k:set(ids[v]) for k,v in (('H371','old'),('H229','missing'),('Dense-scene-novel','novel'))}
    assert (len(scopes['H371']),len(scopes['H229']),len(scopes['Dense-scene-novel']))==(371,229,145)
    ws=np.vstack((ws,*[np.array([int(k in subset) for k in O.stems]) for subset in scopes.values()]))
    evaluation={k:S.assess_arm(v,truth,O.stems,ws,cnt,keys,None,k) for k,v in preds.items()}
    report={}
    for domain in conf:
        ev={k:evaluation[domain+'/'+k] for k in ('REF','Dense-native+2','Dense-GUIDANCE+2')}
        arms={k:dict(overall=x['ap'][0],per_class=np.asarray(x['per_class']).mean(1),
            subsets={p:x['ap'][606+i] for i,p in enumerate(scopes)},rows=int(x['lengths'].sum())) for k,x in ev.items()}
        comparisons={}
        for k,n in (('Dense-native+2','REF'),('Dense-GUIDANCE+2','REF'),('Dense-GUIDANCE+2','Dense-native+2')):
            a,b=ev[k],ev[n]; d=a['ap']-b['ap']
            old,new=b['winners']>=0,a['winners']>=0
            comparisons[k+' vs '+n]=dict(point=d[0],scene_ci95=np.quantile(d[1:601],[.025,.975],axis=0),
                by_class=(a['per_class']-b['per_class']).mean(1),folds=d[601:606],
                subsets={p:d[606+i] for i,p in enumerate(scopes)},new=(new&~old).sum(0),lost=(old&~new).sum(0))
        report[domain]=dict(exact_REF=refs[domain],REF_total_weight=conf[domain],added_total_weight=conf[domain]+ADD_WEIGHT,
            arms=arms,contrasts=comparisons)
    put(OUT/'metrics.json',dict(outcome='FORMAL_COMPLETE',scope='H600 S0, no SAM/Agree20/HS or Test1000',
        real_credit='fixed fold-specific R6/R7 TransferExpanded',canonical_sha=meta['merged_sha'],sealed_s0_sha=seal,
        report=report,notes=dict(train_image_overlap=0,unseen_dense_scenes_images=145,h229_dense_unseen_scenes_images=0,
        shared_H600=True,fit_or_tune=False)))
if __name__=='__main__': main()
