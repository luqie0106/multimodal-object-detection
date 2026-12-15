"""B700 only: four frozen scores on identical W0 seats. B0 probabilities reused."""
from pathlib import Path
import os, sys, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from e05_competition_eval import score_competition
OUT=Path(__file__).resolve().parent
B0=OUT.parent/'r25-a-20261215'
REQUESTS=OUT.parent/'r24-a-20261215'/'requests.npz'
sys.path.insert(0,str(OUT.parent/'r22-kiro-20261215'))
import r22 as R

ARMS=('W0','split-h','split-no-h','direct-h','R22-R')
KEEP=[i for i,c in enumerate(R.CLASSES) if c not in ('ball','tricycle')]
METRICS=['mAP12',*[f'AP{round(100*t):02d}' for t in R.T],'mAP10']

def fit(d,x,xh,e,y,p,cfg):
    result={a:np.zeros(len(y)) for a in ('Q','direct-h','R22-R')}
    times=[]
    for fold in range(5):
        held=d.fo==fold
        train=~held
        assert not set(d.groups[s] for s in d.stems if d.fold[s]!=fold)&set(d.groups[s] for s in d.stems if d.fold[s]==fold)
        spent={}
        for a,feat,mask,n in [('Q',x,train&e,40),('direct-h',xh,train,80),('R22-R',x[:,:49],train,80)]:
            start=time.process_time()
            head=HistGradientBoostingRegressor(**(cfg|{'max_iter':n})).fit(feat[mask],y[mask])
            result[a][held]=head.predict(feat[held])
            assert head.n_iter_==n
            spent[a]=time.process_time()-start
        times.append(spent)
        R.info('held fold',fold,spent)
    q=result['Q']
    u=np.column_stack([p[:,1]*q,p[:,0]*q,result['direct-h'],result['R22-R']])
    assert np.isfinite(u).all()
    return u,q,times

def pack(d,groups):
    rowids=[d.index[g.stem]*100+np.array([i for i,_ in g.rows]) for g in groups]
    base=np.full((10,len(d.rows)),-1,dtype=np.int16)
    dup=np.zeros_like(base,dtype=bool)
    for rows,g in zip(rowids,groups):
        base[:,rows]=g.base
        best=np.array([q[0][1] if q else 0. for q in g.table])
        dup[:,rows]=(g.base<0)&(best>=np.asarray(R.T)[:,None])
    return rowids,base,dup

def evaluate(d,groups,rowids,base,dup,score,mask,e,y):
    # Reassign actual GT within each image/class using the mature A0 assigner;
    # iterate only the stable order of existing rows (no new NMS or truncation).
    hit=np.empty_like(base)
    local=np.empty(len(score),dtype=int)
    old_local=np.empty_like(local)
    gained=np.zeros(10,int)
    lost=np.zeros(10,int)
    for rows,g in zip(rowids,groups):
        pos=np.argsort(-score[rows],kind='stable')
        ix=rows[pos]
        local[ix]=np.arange(len(ix))
        old_local[rows]=np.arange(len(rows))
        tbl=[g.table[k] for k in pos]
        for j,t in enumerate(R.T):
            match=R.A.assign(tbl,t,len(g.truth))
            hit[j,ix]=match
            was,now=set(g.base[j]),set(match)
            was.discard(-1);now.discard(-1)
            gained[j]+=len(now-was);lost[j]+=len(was-now)
    cnt=np.zeros((700,len(R.CLASSES)),int)
    for i,s in enumerate(d.stems):
        cnt[i]=np.bincount([b.category for b in d.gt[s]],minlength=len(R.CLASSES))
    rank=np.empty_like(local)
    ap=np.empty((len(R.CLASSES),len(d.W),10))
    for c in range(len(R.CLASSES)):
        ids=np.flatnonzero(d.cls==c)
        ids=ids[np.argsort(-score[ids],kind='stable')]
        rank[ids]=np.arange(len(ids))
        flags=hit[:,ids]>=0
        ap[c]=R.paired(d.W,d.W@cnt[:,c],d.im[ids],np.nonzero(flags)[1],np.r_[0,flags.sum(1).cumsum()])
    official=score_competition(d.gt,R.rescore(d,score))
    check=np.array([list(official['per_class'][c]['by_iou'].values()) for c in R.CLASSES])*100
    assert np.max(abs(ap[:,0]-check))<1e-8
    ok,was=hit>=0,base>=0
    assert np.array_equal(ok.sum(1)-was.sum(1),gained-lost)
    dr=d.rank-rank
    dl=old_local-local
    def slice_stats(z):
        return dict(rows=int(z.sum()),changed_scores=int((z&(score!=d.s)).sum()),
                    class_rank_promoted=int((dr[z]>0).sum()),class_rank_demoted=int((dr[z]<0).sum()),
                    class_rank_median_delta=float(np.median(dr[z])) if z.any() else None,
                    local_rank_promoted=int((dl[z]>0).sum()),local_rank_demoted=int((dl[z]<0).sum()),
                    row_TP_up=(ok[:,z]&~was[:,z]).sum(1),row_TP_down=(was[:,z]&~ok[:,z]).sum(1))
    subsets={k:slice_stats(z) for k,z in [('all',np.ones(len(score),bool)),('E1_Y0',e&(y==0)),('W0_duplicate50',dup[0]),('noF',mask)]}
    subsets['W0_duplicate_by_threshold']=[{
        'rows':int(z.sum()),'class_rank_promoted':int((dr[z]>0).sum()),'class_rank_demoted':int((dr[z]<0).sum()),
        'obtained_TP':int(ok[j,z].sum())} for j,z in enumerate(dup)]
    return ap,dict(net_TP=gained-lost,GT_gained=gained,GT_lost=lost,
        original_TP_rematched=(ok&was&(hit!=base)).sum(1),original_TP_deactivated=(was&~ok).sum(1),
        new_TP_rows=(ok&~was).sum(1),TP=ok.sum(1),subsets=subsets,
        output_images=len(d.stems),each_box_count=100),hit,rank

def metrics(x):
    aps=x.mean(0)
    return np.c_[aps.mean(1),aps,x[KEEP].mean((0,2))]

def contrast(a,b,scene):
    by=a-b
    mains=metrics(by)
    largest=np.argsort(-by[:,0,:].mean(1),kind='stable')[:2]
    reduced=by[np.setdiff1d(np.arange(len(R.CLASSES)),largest)].mean((0,2))
    return dict(delta=R.describe(mains,scene),fold_positive=(mains[601:606]>0).sum(0),
        per_class_delta=by[:,0],drop_largest=dict(classes=[R.CLASSES[i] for i in largest],
        point=reduced[0],ci95=np.quantile(reduced[1:601],[.025,.975])),)

def run():
    b0=R.read(B0/'B0.json')
    h0=R.sha(B0/'B0_oof.npz');hh=R.sha(REQUESTS)
    assert b0['B1_review'] and h0==b0['hashes']['B0_oof.npz'] and hh==b0['hashes']['requests.npz']
    d=R.initialize()
    with np.load(B0/'B0_oof.npz') as z, np.load(REQUESTS) as req:
        assert d.stems==list(z['stems'])==list(req['stems'])
        assert np.array_equal(d.fo,z['fold']) and list(z['arms'])==['X','Xh']
        x,ep,e,y,mask=[z[k] for k in ['X','pred','E','Y','noF']]
        h=req['hidden']
        assert h.shape==(700,100,256) and h.dtype==np.float32
        assert np.array_equal(req['raw_cxcywh'].reshape(-1,4).astype('f'),x[:,65:69])
        xh=np.column_stack((x,h.reshape(-1,256)))
    assert x.shape==(70000,73) and xh.shape==(70000,329)
    assert 0<=ep.min()<=ep.max()<=1 and not y[~e].any() and mask.sum()==15131 and e.sum()==9630
    rank0=R.read(R.JOB/'rank.json')
    cfg=R.read(R.ROOT/'r31_astra_config.json')['head']
    assert cfg==rank0['config'] and cfg['max_iter']==80 and not cfg['early_stopping']
    groups,_=R.A.group_data(d)
    ids,base,duplicates=pack(d,groups)
    assert np.array_equal((base>=0).mean(0),y)
    u,q,times=fit(d,x,xh,e,y,ep,cfg)
    del x,xh,h
    scores=np.column_stack((d.s,np.sqrt(d.s[:,None]*np.clip(u,.001,1))))
    ap={}; match={}; ranks={}; report={}
    for k,score in zip(ARMS,scores.T):
        ap[k],counts,match[k],ranks[k]=evaluate(d,groups,ids,base,duplicates,score,mask,e,y)
        m=metrics(ap[k])
        report[k]=dict(AP=m[0],per_class_AP=ap[k][:,0],fold_AP=m[601:606],events=counts)
        R.info(k,m[0])
    assert np.max(abs(metrics(ap['W0'])[:,:11]-d.ref_ap))<1e-8
    m=metrics(ap['R22-R'])[:,:11]; old=rank0['arms']['learned']
    olddelta=R.describe(m-d.ref_ap,d.scene)
    parity=max(np.max(abs(m[0]-old['ap'])),*(np.max(abs(olddelta[k]-old['delta'][k])) for k in ('point','ci95','fold')))
    assert parity<1e-8,parity
    contrasts={f'{a} minus {b}':contrast(ap[a],ap[b],d.scene)
               for i,a in enumerate(ARMS) for b in ARMS[:i]}
    z=contrasts['R22-R minus split-h']['delta']
    v=-z['point']; low=-z['ci95'][0,1]
    w=contrasts['split-h minus W0']['delta']['point']
    gates=dict(over_R22_ge_point10=v[0]>=.10,over_R22_ci_lower_positive=low>0,
               over_no_h_strict=contrasts['split-no-h minus split-h']['delta']['point'][0]<0,
               over_direct_strict=contrasts['direct-h minus split-h']['delta']['point'][0]<0,
               over_W0_mAP12_positive=w[0]>0,AP50_noninferior_to_W0=w[1]>=0,
               over_R22_mAP10_positive=v[-1]>0)
    np.savez_compressed(OUT/'B1_oof.npz',stems=d.stems,fold=d.fo,arms=ARMS,
        Q=q,utility=u,scores=scores,within_class_rank=np.column_stack(list(ranks.values())))
    R.compact(OUT/'B1.json',dict(source=os.environ['SRC'],protocol='c8a8633c1524fa77b2533b7abc0b02bdf5bb12e0',
        inherited='c49371e9ab1f6d59b7f77b8da6647a7974f4485f',inputs=d.info,fit_config=cfg,
        Q_iter=40,n_train_Q=[int((e&(d.fo!=f)).sum()) for f in range(5)],
        cpu_fit_seconds=times,hashes={'B0_oof.npz':h0,'requests.npz':hh,'R22_rank.json':R.sha(R.JOB/'rank.json'),
        'B1_oof.npz':R.sha(OUT/'B1_oof.npz')},original_R22_reconstructed=True,R22_parity_max_pp=parity,
        metrics=METRICS,iou=R.T,classes=R.CLASSES,rare_excluded=['ball','tricycle'],gt_count=d.nc,
        draws='600 paired scene resamples seed 20261207',arms=report,contrasts=contrasts,gate=gates,passed=all(gates.values())))
    R.info('passed',all(gates.values()),gates)

if __name__=='__main__':run()
