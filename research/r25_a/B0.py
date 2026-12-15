"""B700 only: paired existence probes, no rescoring, routing or interpolation."""
import os,sys,time
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss,brier_score_loss
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'r22-kiro-20261215'))
import r22 as R
from rank import support
from r9_cpu.util import same_class_iou

def design(d):
    prior=out.parent/'r24-a-20261215'
    p=np.load(prior/'parents.npz'); req=np.load(prior/'requests.npz')
    assert d.stems==list(p['stems'])==list(req['stems'])
    assert R.sha(prior/'parents.npz')==R.read(prior/'capture.json')['parent_sha']
    assert np.array_equal(d.dim,p['dims']) and np.array_equal(d.cls,p['cls'])
    assert np.array_equal(d.s,p['confidence']) and np.array_equal(p['boxes'],[r.ref.xywh for r in d.rows])
    assert d.info['paths']==R.read(R.JOB/'admission.json')['identity']['paths']
    assert abs(d.ref_ap[0,0]-43.301306)<1e-6 and abs(d.ref_ap[0,1]-68.65236)<1e-5
    h=req['hidden'];q=req['raw_cxcywh'].reshape(-1,4)
    assert h.shape==(700,100,256) and h.dtype==np.float32
    cols=[np.load(R.JOB/'features.npy')]
    assert np.array_equal(cols[0][:,-3],d.s) and np.array_equal(cols[0][:,13],d.rank)
    for path in (R.C.FA['B'],R.A.R20/'R/B.json.gz',R.A.R20/'D/B.json.gz'):
        seen=R.C.candidates(path,d.stems)
        cols.append(np.vstack([support(d.ref[s],seen[s]) for s in d.stems]))
        del seen
    noF=cols[1][:,0]==0
    x0=np.column_stack(cols).astype('f')
    x=np.column_stack((x0,np.eye(12)[d.cls],p['boxes'],q,q-p['boxes'])).astype('f')
    xh=np.column_stack([x,h.reshape(-1,256)])
    assert xh.shape==(70000,329) and np.isfinite(xh).all()
    return [x,xh],noF

def targets(d):
    e=np.concatenate([same_class_iou(d.gt[s],d.ref[s]).max(1,initial=0.)>=.30 for s in d.stems])
    y=np.zeros(len(e))
    for g in R.A.group_data(d)[0]:
        y[100*d.index[g.stem]+np.array([i for i,b in g.rows])]=(g.base>=0).mean(0)
    assert not np.any(y[~e])
    return e,y

def summarize(d,mask,e,y,pred):
    count=np.bincount(d.im[mask],minlength=700)
    w=d.W[:606]
    n=w@count
    assert n.min()>0
    def mean(v):
        return (w@np.bincount(d.im[mask],weights=v,minlength=700))/n
    def stats(z):
        return dict(point=z[0],ci95=np.quantile(z[1:601],[.025,.975]),fold=z[601:606])
    loss=[]; brier=[]
    t=e[mask]
    for p in pred[mask].T:
        eps=np.finfo(p.dtype).eps
        log=mean(-np.log(np.clip(np.where(t,p,1-p),eps,1-eps)))
        br=mean((t-p)**2)
        assert abs(log[0]-log_loss(t,p,labels=[0,1]))<1e-10 and abs(br[0]-brier_score_loss(t,p))<1e-10
        loss.append(log);brier.append(br)
    ll=loss[0]-loss[1]
    return dict(rows=n[0],positive=int(t.sum()),positive_zero_Y=int((t&(y[mask]==0)).sum()),
                X_LL=stats(loss[0]),Xh_LL=stats(loss[1]),LL_saved=stats(ll),
                fractional_reduction=stats(ll/loss[0]) if loss[0].min()>0 else None,
                X_Brier=stats(brier[0]),Xh_Brier=stats(brier[1]),Brier_saved=stats(brier[0]-brier[1]))

def run():
    d=R.initialize()
    xx,noF=design(d)
    e,y=targets(d)
    cfg=dict(R.read(R.ROOT/'r31_astra_config.json')['head'],loss='log_loss',max_iter=40)
    assert cfg['early_stopping']==False
    pred=np.full((len(e),2),np.nan)
    fit_times=[]
    for f in range(5):
        held=d.fo==f
        train=~held
        assert not set(d.groups[s] for s in d.stems if d.fold[s]!=f)&set(d.groups[s] for s in d.stems if d.fold[s]==f)
        times=[]
        for j,x in enumerate(xx):
            start=time.process_time()
            head=HistGradientBoostingClassifier(**cfg).fit(x[train],e[train])
            pred[held,j]=head.predict_proba(x[held])[:,1]
            assert head.n_iter_==40
            times.append(time.process_time()-start)
        R.info('held-out fold',f,'times',times)
        fit_times.append(times)
    assert np.isfinite(pred).all()
    np.savez(out/'B0_oof.npz',stems=d.stems,fold=d.fo,pred=pred,arms=['X','Xh'],X=xx[0],E=e,Y=y,noF=noF)
    doc=dict(source=os.environ['SRC'],cfg=cfg,cpu_fit_predict=fit_times,cohort=d.info,
             reference_map12=d.ref_ap[0,0],reference_ap50=d.ref_ap[0,1],feature_dims=[x.shape[1] for x in xx],
             draws='600 paired scene resamples seed 20261207',
             hashes={p.name:R.sha(p) for p in [out/'B0_oof.npz',R.JOB/'features.npy',
                *(out.parent/'r24-a-20261215'/n for n in ['parents.npz','requests.npz'])]})
    for label,mask in [('all',np.ones(len(e),bool)),('noF',noF),('top10',np.arange(len(e))%100<10)]:
        doc[label]=summarize(d,mask,e,y,pred)
    z=doc['all']['fractional_reduction']
    gates=dict(one_percent=z is not None and z['point']>=.01,lower_positive=z is not None and z['ci95'][0]>0,
               noF_noninferior=doc['noF']['LL_saved']['point']>=0)
    doc.update(gate=gates,B1_review=all(gates.values()))
    R.compact(out/'B0.json',doc)
    R.info('B0',z,gates)

if __name__=='__main__':run()
