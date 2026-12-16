"""CF-MRC stage 1: R20 raw-candidate adapter, R22 scene paired AP and exact GT ledgers."""
from prepare import *
import time
from collections import Counter
sys.path.insert(0,str(R/'r22-kiro-20261215'))
import r22 as r
import clusters as c
import w3_coverage_ablation as ledger
from e05_competition_eval import top_predictions, iou
ledger.Counter=Counter  # previously imported only by its CLI
arms=['real','rgb','real2','realA']
assert os.environ['CUDA_VISIBLE_DEVICES']==''
allnames,truth,_=c.annotation('B')
fold,gr,_,_=c.partition(allnames,truth,'B')
names=[Path(a['file_name']).stem for a in read(D/'H1.json')['images']]
assert [s for s in allnames if s in set(names)]==names and len(names)==363
gt={s:truth[s] for s in names}
scenes=sorted({gr[s] for s in names});assert len(scenes)==145
sid=np.array([scenes.index(gr[s]) for s in names])
draws=np.random.default_rng(20261207).multinomial(len(scenes),np.full(len(scenes),1/len(scenes)),size=600)[:,sid]
weights=np.vstack([np.ones(len(sid),int),draws,*[[int(fold[s]==i) for s in names] for i in range(5)],*[sid!=j for j in range(len(scenes))]])
def bank(path,stems):
    return {s:top_predictions(v) for s,v in c.candidates(path,stems).items()}
def aps(pred):
    prep=r.A.Prepared(pred,gt,names)
    scores=[]
    for k in range(12):
        order=np.argsort(-prep.conf[k],kind='stable')
        hits=np.asarray(prep.flag[k])[:,order]
        flat=np.nonzero(hits)[1]
        scores.append(r.paired(weights,weights@prep.gt[:,k],prep.img[k][order],flat,np.r_[0,hits.sum(1).cumsum()]))
    out=[]
    for indices in [range(12),[i for i in range(12) if i not in (7,11)]]:
        x=np.array(scores)[list(indices)].mean(0)
        out.append(np.c_[x.mean(1),x])
    return np.stack(out)
def describe(a):return {k:r.describe(v,scenes) for k,v in zip(['mAP12','mAP10'],a)}
def metric(pred,base):
    z=ledger.eval_exact(gt,pred)
    a=aps(pred)
    assert abs(a[0,0]-np.r_[100*z['metrics']['mAP50-95'],100*np.array(list(z['metrics']['by_iou'].values()))]).max()<1e-8
    gain={}
    for t,win in z['winner'].items():
        prior=base['winner'][t]
        gain[str(t)]={'TP':len(win),'new':len(win.keys()-prior.keys()),'lost':len(prior.keys()-win.keys())}
    gain['0.5']['new_no_FA_edge']=len(z['winner'][.5].keys()-base['coverage'][.5])
    err=[]
    for (s,i),j in z['winner'][.5].items():
        b=pred[s][j];g=gt[s][i]
        err.append(np.r_[iou(b.xyxy,g.xyxy),(np.array(b.xyxy)-g.xyxy)/np.tile(g.xywh[2:],2)])
    err=np.array(err)
    return a,z['winner'][.5],dict(score=e05(z['metrics']),resample=describe(a),events=gain,matched_geometry=dict(
        n=len(err),mean_iou=err[:,0].mean(),mean_abs_ltrb=np.abs(err[:,1:]).mean(0),mean_signed_ltrb=err[:,1:].mean(0)))
def e05(x):return {'units':'fraction',**x}
def direction(native,black,matches):
    # Fix native .50 GT identities. Associate the corresponding counterfactual by
    # highest same-category overlap to the native detection; no GT-driven search.
    z=[]
    for (s,i),j in matches.items():
        g=gt[s][i]; b=native[s][j]
        q=max((a for a in black[s] if a.category==b.category),key=lambda a:iou(a.xyxy,b.xyxy),default=None)
        if q is None or iou(q.xyxy,b.xyxy)<=0:continue
        scale=np.tile(g.xywh[2:],2)
        z.append(np.r_[g.category,(np.array(b.xyxy)-q.xyxy)/scale,(np.array(g.xyxy)-q.xyxy)/scale])
    a=np.array(z);d=a[:,1:5];e=a[:,5:]
    def cosine(u,v):
        n=np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1);ok=n>0
        return dict(n=int(ok.sum()),value=float(np.mean((u[ok]*v[ok]).sum(1)/n[ok])) if ok.any() else None)
    dm=d.copy();classes={}
    for cl in np.unique(a[:,0]):
        ii=a[:,0]==cl;dm[ii]-=d[ii].mean(0)
        classes[r.CLASSES[int(cl)]]=cosine(dm[ii],e[ii])
    return dict(n=len(z),unpaired=len(matches)-len(z),cos=cosine(d,e),mean_sq_gain=np.mean((e*e-(e-d)**2).sum(1)),
                centered=cosine(dm,e),by_class_centered=classes)
def write_result(path,q):
    r.compact(D/path,q)
def preflight():
    assert sha(c.FA['B'])=='75abddeb667e48ec0f2065b59aae091b17f530c2e5cbe535092d7d3c433f0ddc'
    ref=bank(c.FA['B'],allnames)
    pred={s:ref[s] for s in names};base=ledger.eval_exact(gt,pred)
    a,_,report=metric(pred,base)
    np.save(D/'ref-aps.npy',a)
    write_result('ref.json',report)
    print('FA H1 reference:',a[:,0,0])
def arm(key):
    st=time.monotonic()
    done=read(D/f'{key}-done.json')
    ref=bank(c.FA['B'],allnames);base=ledger.eval_exact(gt,{s:ref[s] for s in names})
    a0=np.load(D/'ref-aps.npy')
    rho=read(D/f'{key}-rho.json')
    summary=dict(arm=key,rho_H1=np.mean([rho[s] for s in names]),AP_order=['mAP']+[f'AP{i}' for i in range(50,100,5)])
    full=key in ['real','realA']
    if full:summary['M1_descriptive_B700']={'rho':np.mean(list(rho.values())),'training_overlap':key=='real'}
    pred={};ap={};matches={}
    for k,info in done['exports'].items():
        p=Path(info['path']);assert sha(p)==info['sha']
        b=bank(p,allnames if full else names)
        pred[k]={s:b[s] for s in names}
        ap[k],matches[k],summary[k]=metric(pred[k],base)
        summary[k]['minus_FA_pp']=describe(ap[k]-a0)
        if full:summary['M1_descriptive_B700'][k]=100*c.E.metrics(truth,b)['mAP50-95']
    if full:
        mixed=summary['M1_descriptive_B700'];mixed['r_pp']=mixed['native']-mixed['black']
    if key in ['real','rgb']:summary['M2']=direction(pred['native'],pred['black'],matches['native'])
    summary['r_pp']=describe(ap['native']-ap['black'])
    summary['score_wall']=time.monotonic()-st
    np.savez(D/f'{key}-aps.npz',**ap)
    write_result(f'{key}-score.json',summary)
    print(key,'H1 mAP12/10',ap['native'][:,0,0],flush=True)
def finish():
    a={k:np.load(D/f'{k}-aps.npz')['native'] for k in arms}
    zero=np.load(D/'real-aps.npz')['black']
    diff=a['real']-a['rgb'];seed=a['real']-a['real2'];dep=a['real']-zero
    delta=lambda x:x[0,0,0]
    passed=[delta(diff)>=.30,abs(delta(seed))<=.5*delta(diff),delta(dep)>=.30]
    m1={}
    for key in ('real','realA'):
        s=read(D/f'{key}-score.json')
        m1[key]=dict(rho=s['rho_H1'],r=s['r_pp']['mAP12']['point'][0],all_B_descriptive=s['M1_descriptive_B700'])
    result=dict(source=os.environ['SRC'],H1_only=True,arms=arms,passed=passed,S1a=describe(diff),S1b=describe(seed),S1c=describe(dep),
                M1=m1,verdict='stage2_review_only' if all(passed) else 'stop',next_executed=False)
    write_result('result.json',result)
    print('stage1 complete',passed,result['verdict'])
if __name__=='__main__':
    which=sys.argv[1]
    if which=='ref':preflight()
    else:
        assert which in arms
        arm(which)
        if which=='realA':finish()
