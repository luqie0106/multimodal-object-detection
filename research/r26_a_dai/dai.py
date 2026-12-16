"""DAI v1, B700-only. Run from the TX project root in the R25 CPU environment."""
from pathlib import Path
import sys, time, os, hashlib, json
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from e05_competition_eval import score_competition

D = Path(__file__).resolve().parent
P = D.parent
sys.path.insert(0, str(P/'r22-kiro-20261215'))
import r22 as R

SPEC = 'fcf7dd2e371e6982f0c4a50aaa7bfa1bc1b86042'
CFG = dict(max_iter=80, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=1,
           learning_rate=.08, early_stopping=False, random_state=31)
F = [.25, .5, .75]
SEEDS = [1,2,3]
MODES = ['raw', 'k10', 'k50']
HASH = {'B0.json':'907bc98619f0b6a4813c050bdb3f97a71ce706450954a8be2866e0c2214377bf',
        'B1.json':'d7cf1a9b1ba1de4538deb643d23b482afc80ac93de491c772a1a9ff81d36c853'}

def assets():
    b0,b1,req=P/'r25-a-20261215',P/'r25-a-b1-20261215',P/'r24-a-20261215'
    for path in [b0/'B0.json',b1/'B1.json']:
        assert R.sha(path)==HASH[path.name],path
    b=R.read(b1/'B1.json')
    hashes=HASH|R.read(b0/'B0.json')['hashes']|b['hashes']
    files=[b0/'B0_oof.npz',b1/'B1_oof.npz',req/'requests.npz',req/'parents.npz']
    for path in files:
        assert R.sha(path)==hashes[path.name],path
    assert b['fit_config']==CFG and b['source']=='9e0a19ea5137c18bddfb3c8e780637d6f5e9895a'
    for path,sha in b['inputs']['paths'].items():
        assert R.sha(Path(path))==sha,path
    # Domain("B") rebuilds W0 only. No H, no historical B1 rescoring.
    d=R.A.Domain('B')
    assert d.info['paths']==b['inputs']['paths'] and len(d.rows)==70000
    d.index={s:i for i,s in enumerate(d.stems)}
    d.im=np.repeat(np.arange(700),100)
    d.fo=np.repeat([d.fold[s] for s in d.stems],100)
    d.cls=np.array([r.ref.category for r in d.rows])
    d.s=np.array([r.ref.confidence for r in d.rows])
    d.nc=np.bincount([g.category for s in d.stems for g in d.gt[s]])
    assert list(d.nc)==b['gt_count'] and list(R.CLASSES)==b['classes']
    d.orders=[np.flatnonzero(d.cls==c) for c in range(12)]
    d.rank=np.empty(len(d.rows),int)
    for c,ids in enumerate(d.orders):
        ids=ids[np.argsort(-d.s[ids],kind='stable')]
        d.orders[c]=ids
        d.rank[ids]=np.arange(len(ids))
    z=np.zeros((70000,10),bool)
    for g in R.A.group_data(d)[0]:
        ids=d.index[g.stem]*100+np.array([i for i,_ in g.rows])
        z[ids]=(g.base>=0).T
    with np.load(files[0]) as a,np.load(files[1]) as t,np.load(files[2]) as h,np.load(files[3]) as r:
        assert all(d.stems==list(data['stems']) for data in (a,t,h,r))
        assert list(a['arms'])==['X','Xh'] and list(t['arms'])==['W0','split-h','split-no-h','direct-h','R22-R']
        assert np.array_equal(d.fo,a['fold']) and np.array_equal(d.fo,t['fold'])
        assert np.array_equal(d.rank,t['within_class_rank'][:,0])
        assert np.array_equal(d.cls,r['cls']) and np.array_equal(r['boxes'],[w.ref.xywh for w in d.rows])
        assert all(v.row==i%100 and v.stem==d.stems[i//100] for i,v in enumerate(d.rows))
        d.height=r['dims'][:,1]
        assert set(d.height)=={360,1080}
        x,e,y,ep,u,hidden=a['X'],a['E'],a['Y'],a['pred'],t['utility'],h['hidden']
        assert np.array_equal(y,z.mean(1)) and e.sum()==9630
        assert x.shape==(70000,73) and hidden.shape==(700,100,256) and hidden.dtype==np.float32
        assert np.array_equal(x[:,49:61],np.eye(12)[d.cls])
        assert np.array_equal(x[:,61:65],r['boxes'].astype('f'))
        assert np.array_equal(x[:,65:69],h['raw_cxcywh'].reshape(-1,4).astype('f'))
        assert np.array_equal(d.s,r['confidence']) and np.array_equal(d.s,t['scores'][:,0])
        assert np.array_equal(t['scores'][:,1:],np.sqrt(d.s[:,None]*np.clip(u,.001,1)))
        assert np.array_equal(u[:,:2],ep[:,::-1]*t['Q'][:,None])
    ap={k:v['AP'] for k,v in b['arms'].items()}
    info=dict(protocol=SPEC,source=os.environ['SRC'],hashes={p.name:hashes[p.name] for p in files}|HASH,
              domain=d.info,rows=70000,classes=R.CLASSES,class_GT=d.nc,
              checks='match: stems, row, class, parent boxes, W0 scores & ranks, query boxes, scene folds, Y, split probabilities, B1 scores',
              config=CFG,fit_library='sklearn '+sys.modules['sklearn'].__version__,
              ref='OOF train-fold class mean Y, also for the E contrast per §2',B1_AP=ap)
    return d,x,hidden.reshape(-1,256),e.astype(float),ep,y,u,z,info

def influence(z,k):
    """Sum over adjacent swaps; opposite-label crossings all have the same sign.
    Prefix hit count excludes the moving row. For either neighbour state one
    hypothetical z moves a TP past an FP and the other has no effect.
    """
    n=len(z)
    p=np.arange(n)
    a=z.mean(1)
    before=np.r_[0,a.cumsum()]
    w=np.zeros(n)
    for t in range(1,min(k,n-1)+1):
        j=p[:-t]
        # Up: exchange with j. Down: exchange with j+t, excluding moving j.
        w[t:]+=(before[j]+1)/((j+1)*(j+2))
        w[:-t]+=(before[j+t]-a[:-t]+1)/((j+t)*(j+t+1))
    return .5*w

def weights(d,z):
    w=np.ones((3,len(z)))
    stats={}
    for m,k in [(1,10),(2,50)]:
        for c,ids in enumerate(d.orders):
            w[m,ids]=influence(z[ids],k)/(12*d.nc[c])
        mu=w[m].mean()
        w[m]/=mu
        assert np.isfinite(w[m]).all() and w[m].min()>0
        stats[MODES[m]]=dict(before_normalization_mean=mu,mean=w[m].mean(),
            quantile_0_25_50_75_90_95_99_100=np.quantile(w[m],[0,.25,.5,.75,.9,.95,.99,1]),
            top1pct_mass=np.sort(w[m])[-700:].sum()/len(z))
    return w,stats

def summarize(v):
    assert np.isfinite(v).all()
    return dict(point=v[0],ci95=np.quantile(v[1:],[.025,.975]))

def skills_fn(d,w,y):
    pref=np.empty(len(y))
    for j in range(5):
        held=d.fo==j
        pref[held]=(np.bincount(d.cls[~held],y[~held])/np.bincount(d.cls[~held]))[d.cls[held]]
    draws=np.vstack([np.ones(700),d.draws])
    def loss(p,target):
        p=np.clip(p,1e-6,1-1e-6)
        ll=-target*np.log(p)-(1-target)*np.log1p(-p)
        a=np.array([(p-target)**2,ll])[:,None,:]*w[None,:,:]
        return a.reshape(2,3,700,100).sum(3)@draws.T
    def family(target):
        reference=loss(pref,target)
        assert reference.min()>0
        return lambda p: 1-loss(p,target)/reference
    return family

def compare(v,ap_delta=None):
    out={}
    for i,f in enumerate(['BS','LL']):
        a={m:summarize(v[i,j]) for j,m in enumerate(MODES)}
        for j,m in enumerate(MODES[1:],1):
            a['kappa_'+m]=summarize(v[i,j]/v[i,0]) if a['raw']['ci95'][0]>0 else None
        out[f]=a
    if ap_delta is not None:
        out.update(delta_map12_pp=ap_delta,descriptive_pp_per_BS_weighted_dSS=ap_delta/v[0,1,0] if v[0,1,0]!=0 else None)
    return out

def dilution(comp):
    bs,ll=[comp[t]['kappa_k10'] for t in ('BS','LL')]
    if bs is None or ll is None:return 'unresolved'
    if max(bs['point'],ll['point'])<=.25 and bs['ci95'][1]<1:return 'supported'
    if min(bs['point'],ll['point'])>=.75:return 'not_supported'
    return 'unresolved'

def permute(d,j):
    rng=np.random.default_rng(20261231+j)
    ix=np.arange(len(d.s))
    for part in (d.fo!=j,d.fo==j):
        ids=np.flatnonzero(part)
        decile=np.searchsorted(np.quantile(d.s[ids],np.arange(1,10)/10),d.s[ids])
        key=(d.cls[ids]*10+decile)*2+(d.height[d.im[ids]]==360)
        for cell in np.unique(key):
            rows=ids[key==cell]
            ix[rows]=rng.permutation(rows)
    assert np.array_equal(d.fo==j,d.fo[ix]==j)
    return ix

def fit_all(d,x,h,y):
    xh=np.column_stack((x,h))
    scene_id,scene=np.unique([d.groups[s] for s in d.stems],return_inverse=True)
    counts=np.bincount(scene,weights=[len(d.gt[s]) for s in d.stems])
    scene=scene[d.im]
    path=D/'predictions'
    path.mkdir(exist_ok=True)
    stats=[]
    pred={}
    for j in range(5):
        te=d.fo==j
        tr=~te
        ids=np.unique(scene[tr])
        assert not np.intersect1d(ids,scene[te]).size
        def once(key,feat,mask):
            file=path/f'{j}-{key}.npz'
            dest=pred.setdefault(key,np.full(len(y),np.nan))
            if not file.exists():
                start=time.process_time()
                model=HistGradientBoostingRegressor(**CFG).fit(feat[mask],y[mask])
                assert model.n_iter_==80 and model.loss=='squared_error'
                u=model.predict(feat[te])
                assert np.isfinite(u).all()
                elapsed=time.process_time()-start
                temp=path/'partial.npz'
                np.savez(temp,probability=u,test_rows=np.flatnonzero(te),seconds=elapsed)
                temp.replace(file)
            with np.load(file) as a:
                assert np.array_equal(np.flatnonzero(te),a['test_rows'])
                dest[te]=a['probability']
                stats.append(dict(fold=j,arm=key,train_GT=int(counts[np.unique(scene[mask])].sum()),
                  train_scenes=int(np.unique(scene[mask]).size),train_rows=int(mask.sum()),test_rows=int(te.sum()),
                  fit_cpu_s=float(a['seconds']),sha256=R.sha(file)))
        for seed in SEEDS:
            order=np.random.default_rng(20261230+10*j+seed).permutation(ids)
            seen=counts[order].cumsum()
            for f in F:
                prefix=order[:np.searchsorted(seen,f*seen[-1])+1]
                mask=np.isin(scene,prefix)
                assert not np.any(mask & te) and counts[prefix].sum()>=f*seen[-1]
                for name,data in [('X',x),('Xh',xh)]:
                    once(f'{name}_{int(f*100)}_{seed}',data,mask)
        once('X_100',x,tr)
        ix=permute(d,j)
        once('Xh_perm',np.column_stack((x,h[ix])),tr)
        R.info('completed fold',j,len(stats),'of 100')
    assert len(stats)==100 and all(np.isfinite(v).all() for v in pred.values())
    return pred,stats

def full_ap(d,p):
    scores=np.sqrt(d.s*np.clip(p,.001,1))
    official=score_competition(d.gt,R.rescore(d,scores))
    per=np.array([list(official['per_class'][c]['by_iou'].values()) for c in R.CLASSES])*100
    return dict(mAP12=per.mean(),mAP10=per[[c not in ('ball','tricycle') for c in R.CLASSES]].mean())

def run():
    d,x,h,e,ep,y,u,z,doc=assets()
    w,doc['weights']=weights(d,z)
    wt=D/'weights.npz'
    np.savez(wt,stems=d.stems,W0_rank=d.rank,k10=w[1],k50=w[2],fold=d.fo)
    doc.update(weights_sha256=R.sha(wt),draws='R20/R22 600 paired scene resamples, seed 20261207, original OOF predictions and reference weights fixed')
    family=skills_fn(d,w,y)
    sy,se=family(y),family(e)
    a=doc['B1_AP']
    first=dict(split=compare(sy(u[:,0])-sy(u[:,1]),a['split-h'][0]-a['split-no-h'][0]),
               direct_vs_R22=compare(sy(u[:,2])-sy(u[:,3]),a['direct-h'][0]-a['R22-R'][0]),
               existence=compare(se(ep[:,1])-se(ep[:,0])))
    doc.update(part1=first)
    R.compact(D/'part1.json',doc)
    R.info('Part 1 complete',first['split']['BS'])
    pred,doc['fits']=fit_all(d,x,h,y)
    curve={}
    vec={}
    for f in (25,50,75):
        vec[f]=np.stack([sy(pred[f'Xh_{f}_{s}'])-sy(pred[f'X_{f}_{s}']) for s in SEEDS])
        curve[str(f)]=dict(mean=compare(vec[f].mean(0)),by_seed=[compare(v) for v in vec[f]],
             seed_min_max={k:{m:np.quantile(vec[f][:,i,j,0],[0,1]) for j,m in enumerate(MODES)} for i,k in enumerate(['BS','LL'])})
    full=sy(u[:,2])-sy(pred['X_100'])
    perm=sy(u[:,2])-sy(pred['Xh_perm'])
    curve['100']=dict(mean=compare(full))
    # The two direct f=1 E05 point readings here, no rescoring of B1's split arms.
    ap={'X':full_ap(d,pred['X_100']),'Xh':full_ap(d,u[:,2])}
    assert abs(ap['Xh']['mAP12']-a['direct-h'][0])<1e-8 and abs(ap['Xh']['mAP10']-a['direct-h'][-1])<1e-8
    steps={f:full[0,1]-vec[f][:,0,1] for f in (50,75)}
    a50,a75=[steps[f].mean(0) for f in [50,75]]
    positive=[(steps[f][:,0]>0) for f in (50,75)]
    sign_count=int(np.sum(positive[0]&positive[1]))
    hd={'split':dilution(first['split']),'direct':dilution(curve['100']['mean'])}
    h1d='supported' if 'supported' in hd.values() else ('not_supported' if 'not_supported' in hd.values() else 'unresolved')
    control=compare(perm)
    h2=all(lo<=0<=hi for lo,hi in (control['BS'][m]['ci95'] for m in MODES[:2]))
    doc.update(curve=curve,permutation=control,E05_pp=ap,seed_delta100_minus50_75=[v[:,0] for v in steps.values()],
               delta100_minus50=summarize(a50),delta100_minus75=summarize(a75),same_positive=sign_count,
               H1d=h1d,H1d_by_comparison=hd,H1n=bool(a50[0]>0 and a75[0]>=.25*a50[0] and sign_count>=2),H2local=h2,
               fit_seconds=sum(t['fit_cpu_s'] for t in doc['fits']),tx_root=str(D),prediction_files='predictions/{fold}-{arm}.npz')
    R.compact(D/'DAI.json',doc)
    R.info('Done',h1d,doc['H1n'],h2,ap)

if __name__=='__main__':run()
