"""R22-R H1 locked transfer. Run via the resource-capped TX launch.sh."""
import joblib
import numpy as np
from rank import A, C, CLASSES, JOB, K, ROOT, T, Box, HistGradientBoostingRegressor, IsotonicRegression, compact, info, paired, read, sha, support
from r22 import features
import os
from collections import Counter

OUT = ROOT/'runs/research/r22-r-h1-20261215'
NAMES = ['mAP50-95']+[f'AP{round(t*100)}' for t in T]
CFG = dict(max_iter=80,max_leaf_nodes=15,min_samples_leaf=100,l2_regularization=1,
           learning_rate=.08,early_stopping=False,random_state=31)
STRATA = ('A','B','new')


def setup(d):
    d.s=np.asarray([r.ref.confidence for r in d.rows])
    d.cls=np.asarray([r.ref.category for r in d.rows])
    d.wh=np.asarray([r.ref.xywh[2:] for r in d.rows])
    d.rank=np.empty(len(d.rows),int)
    for c in range(K):
        ix=np.flatnonzero(d.cls==c)
        d.rank[ix[np.argsort(-d.s[ix],kind='stable')]]=np.arange(len(ix))
    return d


def matrix(d,kind,base,paths=None):
    paths=paths or (C.FA[kind],A.R20/f'R/{kind}.json.gz',A.R20/f'D/{kind}.json.gz')
    x=[base]
    for p in paths:
        native=C.candidates(p,d.stems)
        x.append(np.vstack([support(d.ref[s],native[s]) for s in d.stems]))
    out=np.column_stack(x).astype('float32')
    assert out.shape==(len(d.rows),49) and np.isfinite(out).all()
    return out


def prepare_head():
    lock=OUT/'heads.json'; model=OUT/'heads.joblib'
    if lock.exists():
        rec=read(lock)
        assert rec['source']==os.environ['H1_SOURCE'] and rec['model_sha']==sha(model)
        return joblib.load(model),rec
    # Never fit again if serialization was reached but locking failed.
    assert not model.exists()
    d=setup(C.Domain('B'))
    prior=read(JOB/'admission.json')
    bfeatures=JOB/'features.npy'
    n=read(JOB/'rank.json')
    assert n['passed'] and n['config']==CFG and n['features']==49
    assert len(d.rows)==70000 and d.info['paths']==prior['identity']['paths']
    assert np.max(abs(C.point(d.gt,d.ref)-np.asarray(n['W0']))) < 1e-8
    x=matrix(d,'B',np.load(bfeatures,allow_pickle=False))
    targets=np.zeros(len(x)); keys={s:i for i,s in enumerate(d.stems)}
    groups,_=A.group_data(d)
    for g in groups:
        targets[100*keys[g.stem]+np.asarray([i for i,b in g.rows])]=(g.base>=0).mean(0)
    heads={'R22-R':HistGradientBoostingRegressor(**CFG).fit(x,targets),
           'monotone':IsotonicRegression(out_of_bounds='clip').fit(d.s,targets)}
    joblib.dump(heads,model)
    rec=dict(source=os.environ['H1_SOURCE'],model_sha=sha(model),inputs=d.info['paths'],
             config=CFG,bfeatures_sha=sha(bfeatures),rows=len(targets),target_mean=float(targets.mean()),
             w0_ap=n['W0'],quantiles=np.quantile(x,[0,.01,.5,.99,1],axis=0),
             rank_max={str(c):int(d.rank[d.cls==c].max()) for c in range(K)},
             boxes_gt=int(sum(map(len,d.gt.values()))))
    compact(lock,rec)
    info('B-only heads persisted and locked',rec['model_sha'])
    assert rec['model_sha']==sha(model)
    return joblib.load(model),read(lock)


def weights(d):
    by=C.read(C.C3/'hgroups.json')
    strata={k:np.asarray([by[s]==k for s in d.stems]) for k in STRATA}
    scenes=np.asarray([d.groups[s] for s in d.stems])
    ns=len(set(scenes))
    assert ns==364 and {k:int(v.sum()) for k,v in strata.items()}=={'A':229,'B':226,'new':145}
    table=[]; where={}
    def add(key, rows):
        start=len(table);table.extend(np.atleast_2d(rows));where[key]=slice(start,len(table))
    add('overall',[np.ones(600,int),*d.draws])
    for j in range(5):add(f'fold{j}',d.masks[f'fold{j}'])
    add('delete',[(scenes!=s).astype(int) for s in sorted(set(scenes))])
    for k,m in strata.items():
        ss,idx=np.unique(scenes[m],return_inverse=True)
        nd=len(ss)
        boot=np.zeros((600,len(scenes)),int)
        boot[:,m]=np.random.default_rng(20261207).multinomial(nd,np.ones(nd)/nd,size=600)[:,idx]
        add(k,[m.astype(int),*boot])
    return np.asarray(table,dtype=np.int32),where,strata,scenes


def assess(d,pred,W,where):
    prep=C.Prepared(pred,d.gt,d.stems)
    official=C.E.metrics(d.gt,pred)
    ap=np.zeros((len(W),len(T)))
    sch={k:np.zeros((K,len(T))) for k in ('overall',*STRATA)}
    counts={k:np.zeros((K,len(T)),int) for k in ('overall',*STRATA)}
    support_count={k:np.zeros(K,int) for k in ('overall',*STRATA)}
    for c in range(K):
        order=np.argsort(-prep.conf[c],kind='stable')
        mask=np.asarray(prep.flag[c])[:,order]
        hit=mask.sum(1)
        indices=np.nonzero(mask)[1]
        im=prep.img[c][order]
        n=W@prep.gt[:,c]
        a=paired(W,n,im,indices,np.r_[0,hit.cumsum()])
        ap+=a/K
        for k in sch:
            p=where[k].start
            sch[k][c]=a[p]
            counts[k][c]=mask[:,W[p,im]>0].sum(1)
            support_count[k][c]=n[p]
    official_point=np.asarray(list(official['by_iou'].values()))*100
    assert np.max(abs(official_point-ap[0]))<1e-8
    for c,cls in enumerate(CLASSES):
        prior=np.asarray(list(official['per_class'][cls]['by_iou'].values()))*100
        assert np.max(abs(prior-sch['overall'][c]))<1e-8
    return np.column_stack((ap.mean(1),ap)),sch,counts,support_count


def compare(arm,ref,where,scenes):
    ap,by,hits,gt=arm
    ap0,by0,h0,_=ref
    diff=ap-ap0
    delta={}
    for k, sl in where.items():
        v=diff[sl]
        if k=='delete':
            ids=sorted(set(scenes))
            delta[k]=[dict(scene=ids[i],mAP_pp=v[i,0]) for i in (v[:,0].argmin(),v[:,0].argmax())]
            continue
        delta[k]=dict(ap_pct=ap[sl][0],delta_pp=v[0])
        if len(v)>1:
            delta[k].update(ci95_pp=np.quantile(v[1:],[.025,.975],axis=0).T,
                            scenes=len(set(scenes)),gt=gt[k],classes_with_gt=int((gt[k]>0).sum()),
                            per_class_ap_pct=by[k],per_class_delta_pp=by[k]-by0[k],
                            per_class_net_tp=hits[k]-h0[k],net_tp=(hits[k]-h0[k]).sum(0),
                            per_class_tp=hits[k])
    return delta


def run():
    assert not (OUT/'result.json').exists()
    heads,lock=prepare_head()
    # H600 accessed only after model lock. H labels are never supplied to heads or features.
    d=setup(C.Domain('H'))
    expected=read(A.R20/'assets.json')['H']
    assert len(d.stems)==600 and sum(map(len,d.gt.values()))==4028
    assert (C.FA['H'].as_posix(),d.info['paths'][C.FA['H'].as_posix()])==(expected['F_A'],expected['raw_sha'])
    x0,edge=features(d,'H')
    d_supervised=int(sum((r.a[:,3]==2).any() for r in d.rows))
    assert edge['joined']==d_supervised
    X=matrix(d,'H',x0)
    raw={k:v.predict(X if k=='R22-R' else d.s) for k,v in heads.items()}
    assert all(np.isfinite(v).all() for v in raw.values())
    scores={'W0':d.s,**{k:np.sqrt(d.s*np.clip(v,.001,1)) for k,v in raw.items()}}
    np.savez_compressed(OUT/'scores.npz',image=np.asarray([r.stem for r in d.rows]),
                        box=np.asarray([r.ref.xywh for r in d.rows]),category=d.cls,**scores)
    info('H fixed rows and three score arms saved',X.shape)
    W,where,strata,scenes=weights(d)
    results={}
    for k,score in scores.items():
        pred={s:[] for s in d.stems}
        for row,q in zip(d.rows,score):
            pred[row.stem].append(Box(row.ref.category,row.ref.xywh,float(q)))
        results[k]=assess(d,pred,W,where)
        info('score',k,results[k][0][0].tolist())
    ref=results['W0']
    assert np.max(abs(results['monotone'][0]-ref[0]))<1e-8
    obs={k:compare(v,ref,where,scenes) for k,v in results.items()}
    direct=compare(results['R22-R'],results['monotone'],where,scenes)
    for z in [*obs.values(),direct]:
        for k,m in strata.items():z[k]['scenes']=len(set(scenes[m]));z[k]['images']=int(m.sum())
        z['overall']['images']=600
    v=obs['R22-R']['overall']; g=v['delta_pp']; ci=v['ci95_pp'][0]
    gate=dict(delta=bool(g[0]>=.10),ci_lower=bool(ci[0]>0),AP50=bool(g[1]>=-.10),vs_monotone=bool(direct['overall']['delta_pp'][0]>0))
    reviewed=read(C.SCENES)['scene_groups']
    train_scene={k:{reviewed[s] for s in C.image_set(C.SPLITS[k])} for k in ('A','B')}
    actual=np.asarray([reviewed[s] for s in d.stems])
    by_a=np.isin(actual,list(train_scene['A']))
    by_b=np.isin(actual,list(train_scene['B']))
    assert np.array_equal(by_a,strata['A']) and np.array_equal(by_b,strata['B'])
    bq=np.asarray(lock['quantiles'])
    bmin,bmax=bq[0],bq[-1]
    above=np.asarray([d.rank[i]>lock['rank_max'][str(c)] for i,c in enumerate(d.cls)])
    diag=dict(quantiles=np.quantile(X,[0,.01,.5,.99,1],axis=0),b_reference_quantiles=bq,
              feature_share_outside_B=(np.less(X,bmin)|np.greater(X,bmax)).mean(0),
              abs_rank_exceed_by_class={name:[int((above & (d.cls==c)).sum()),int((d.cls==c).sum())]
                                       for c,name in enumerate(CLASSES)},
              member_patterns=Counter(''.join(str(int(v)) for v in row) for row in X[:,1:4]),
              clip_rate={k:[float((v<.001).mean()),float((v>1).mean())] for k,v in raw.items()},
              F_R_D_scores_in_cluster_q_01_50_99=[np.quantile(X[X[:,j]>0,j+3],[.01,.5,.99]) for j in range(1,4)],
              no_seat_change=True,scene_overlap={k:len(set(actual[m])) for k,m in strata.items()})
    compact(OUT/'result.json',dict(phase='H1 only',source=lock['source'],model_sha=lock['model_sha'],
            metrics=NAMES,classes=list(CLASSES),H=d.info,edge=edge,arms=obs,increment_over_monotone=direct,
            gate=gate,verdict='pass' if all(gate.values()) else ('target_lift_excluded' if ci[1]<.10 else 'stop_no_pass'),
            diagnostics=diag,score_sha=sha(OUT/'scores.npz')))
    info('H1 complete',gate)

if __name__=='__main__':
    run()
