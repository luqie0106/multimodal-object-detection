"""One frozen diagnostic; predictions/test views never receive the held-out GT class."""
from pathlib import Path
import json,os,hashlib,time,sys
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize,linear_sum_assignment
D=Path.home()/'.local/share/mmd-q-ssd-20261221/dot-region-semantics-1222'
N=int(sys.argv[1]) if len(sys.argv)>1 else 96
assert N in (48,96)
OUT=D/f'eval-{N}';OUT.mkdir(exist_ok=True)
plan=json.loads((D/'plan.json').read_text())['images']
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
# Report-only recovery: an identical verified partial assessment need not run a second time.
finished=OUT/'summary.json'
if finished.exists():
    x=json.loads(finished.read_text())
    assert x['assess_sha256']==digest(Path(__file__))
    assert all(digest(OUT/(k+'.npz'))==v for k,v in x['output_sha256'].items())
    print(f'REUSED previous sealed assessment {N}: {digest(finished)}',flush=True);sys.exit(0)
def dumps(p,v):
    raw=json.dumps(v,allow_nan=False,indent=1).encode()
    if p.exists():
        assert p.read_bytes()==raw;return
    q=p.with_suffix('.pending');q.write_bytes(raw);os.replace(q,p)
def unit(v):
    v=np.asarray(v,np.float64)
    return v/np.maximum(1e-8,np.linalg.norm(v,axis=1,keepdims=True))
def fit(X,y):
    # No validation tuning. Mean multinomial NLL, L2 .001 on weights, .0001 on the intercept for train-absent classes.
    n,k=X.shape;z=np.zeros((k+1,12),np.float64)
    def objective(v):
        W=v.reshape(k+1,12);logits=X@W[:-1]+W[-1];logp=logits-logsumexp(logits,axis=1,keepdims=True)
        val=-np.mean(logp[np.arange(n),y])+0.0005*np.sum(W[:-1]**2)+0.00005*np.sum(W[-1]**2)
        d=np.exp(logp);d[np.arange(n),y]-=1;d/=n
        grad=np.concatenate([X.T@d+.001*W[:-1],d.sum(0,keepdims=True)+.0001*W[-1:]])
        return float(val),grad.ravel()
    # Smooth prior prevents a rare/absent class from drifting indefinitely through the weakly regularized intercept.
    # All reported heldout scores restrict to train-supported classes in the additional sensitivity panel.
    r=minimize(objective,z.ravel(),jac=True,method='L-BFGS-B',options={'maxiter':500,'ftol':1e-10,'gtol':1e-7,'maxcor':8})
    if not r.success:raise RuntimeError(str(r.message))
    return r.x.reshape(k+1,12),{'nit':int(r.nit),'objective':float(r.fun),'max_abs_grad':float(np.max(np.abs(r.jac)))}
src={};sc=[];fold=[];ident=[];disjoint=[]
for i,(scene,im) in enumerate(plan[:N]):
    p=D/'rows'/f'{i:03d}.npz';hh=digest(p);assert hh==p.with_suffix('.sha256').read_text().strip();ident.append(hh)
    with np.load(p,allow_pickle=False) as x:
        assert str(x['scene'])==scene
        n=int(x['n']);sc.extend([scene]*n);fold.extend([i%4]*n)
        if n:
            b=x['boxes'];lo=np.maximum(b[:,None,:2],b[None,:,:2]);hi=np.minimum(b[:,None,2:],b[None,:,2:])
            clip=np.maximum(hi-lo,0).prod(-1);np.fill_diagonal(clip,0)
            disjoint.extend((clip.max(1)<=1e-7).tolist())
            for k in ('student','teacher','fg','bg','shift','category','aid','area','subtoken','tiou','siou','tany','sany','semantic_ok','has_shift'):
                src.setdefault(k,[]).append(x[k])
assert len({s for s,_ in plan[:N]})==N
raw={k:np.concatenate(v,axis=0) for k,v in src.items()}
sc=np.array(sc);fold=np.array(fold);y=raw['category'].astype(int);clean=np.asarray(disjoint,bool);valid=raw['semantic_ok']&raw['has_shift']&clean
assert len(set(raw['aid'].tolist()))==len(y) and np.isfinite(raw['student']).all() and np.isfinite(raw['teacher']).all()
X={k:unit(raw[k]) for k in ('student','teacher','fg','bg','shift')}
mode=['student','ST','SS','foreground','background','misplaced','teacher_only']
loss={k:np.full(len(y),np.nan) for k in mode}; correct={k:np.zeros(len(y),bool) for k in mode}
pred={k:np.full(len(y),-1) for k in mode};support=np.zeros(len(y),bool);fitreceipts=[]
Wdict={}
for f in range(4):
    train=np.where((fold!=f)&valid)[0];test=np.where((fold==f)&valid)[0]
    from_i=[];to_i=[]
    for c in range(12):
        ix=train[y[train]==c]
        if len(ix)<2:continue
        dist=np.abs(np.log(raw['area'][ix])[:,None]-np.log(raw['area'][ix])[None,:]);diff=sc[ix,None]!=sc[ix][None,:]
        a,b=linear_sum_assignment(dist+1e5*(~diff));keep=diff[a,b];from_i.extend(ix[a[keep]]);to_i.extend(ix[b[keep]])
    o=np.argsort(from_i);tr=np.asarray(from_i)[o];to=np.asarray(to_i)[o]
    assert np.array_equal(y[tr],y[to]) and np.all(sc[tr]!=sc[to]) and len(np.unique(to))==len(to) and not (set(sc[tr])&set(sc[test]))
    support[test]=np.isin(y[test],np.unique(y[tr]))
    rec={'fold':f,'train_scenes':len(set(sc[tr])),'held_scenes':len(set(sc[test])),'train_eligible':len(train),'matched':len(tr),
         'held':len(test),'same_scale_logabs_median':float(np.median(np.abs(np.log(raw['area'][tr]/raw['area'][to])))) if len(tr) else None,'heads':{}}
    for m in mode:
        if m in ('ST','SS'):
            def concatenated(i,j):return np.concatenate((X['student'][i],X['teacher'][j]),1)/np.sqrt(2)
            a=concatenated(tr,to if m=='SS' else tr);b=concatenated(test,test)
        else:
            name={'student':'student','teacher_only':'teacher','foreground':'fg','background':'bg','misplaced':'shift'}[m]
            a=X[name][tr];b=X[name][test]
        w,res=fit(a,y[tr]);logits=b@w[:-1]+w[-1];lp=logits-logsumexp(logits,axis=1,keepdims=True)
        loss[m][test]=-lp[np.arange(len(test)),y[test]];pred[m][test]=np.argmax(lp,axis=1);correct[m][test]=pred[m][test]==y[test]
        Wdict[f'{f}_{m}']=w;rec['heads'][m]=res
    fitreceipts.append(rec)
def mean(x):return float(np.mean(x)) if len(x) else None
def summ(mask):
    g=valid&mask;keys=sorted(set(sc[g]))
    if not any(g):return {'gt':0,'scenes':0}
    losses={m:mean(loss[m][g]) for m in mode};acc={m:mean(correct[m][g]) for m in mode}
    diff=loss['SS']-loss['ST'];di=np.array([diff[g&(sc==k)].sum() for k in keys]);ns=np.array([(g&(sc==k)).sum() for k in keys])
    rs=np.random.default_rng(46);draw=rs.integers(0,len(keys),size=(2000,len(keys)))
    q=np.percentile(di[draw].sum(1)/ns[draw].sum(1),[2.5,97.5])
    return dict(gt=int(g.sum()),scenes=len(keys),counts_by_class=np.bincount(y[g],minlength=12).tolist(),nll=losses,accuracy=acc,
                S_minus_T_NLL=float(losses['SS']-losses['ST']),student_minus_T_NLL=float(losses['student']-losses['ST']),
                scene_equal_S_minus_T=mean(di/ns),paired_scene_resampling_95=q.tolist(),scene_win_tie_loss=[int((di>1e-9).sum()),int((abs(di)<=1e-9).sum()),int((di< -1e-9).sum())],
                corrected_vs_student=int((g&correct['ST']&~correct['student']).sum()),damaged_vs_student=int((g&~correct['ST']&correct['student']).sum()),
                corrected_vs_perm=int((g&correct['ST']&~correct['SS']).sum()),damaged_vs_perm=int((g&~correct['ST']&correct['SS']).sum()))
subsets=dict(all=np.ones(len(y),bool),supported=support,teacher_not_better=raw['tiou']<=raw['siou'],old_geometry_gate_closed=raw['tiou']<=raw['siou']+.02,teacher_no_match50=raw['tiou']<.5,
             any_class_teacher_not_better=raw['tany']<=raw['sany'],subtoken=raw['subtoken'],nonsubtoken=~raw['subtoken'])
agg={'conditions':{k:summ(v) for k,v in subsets.items()},'held_folds':{str(k):summ(fold==k) for k in range(4)},
     'class_notbetter':{str(k):summ((y==k)&subsets['teacher_not_better']) for k in range(12)},
     'class_all':{str(k):summ(y==k) for k in range(12)},'n_scenes_preselected':N,'gt_total':len(y),'disjoint_usable':int(valid.sum()),
     'gt_box_overlaps_other_annotation':int((~clean).sum()),'no_ring_support':int((~raw['semantic_ok']).sum()),'no_clean_shift':int((~raw['has_shift']).sum()),'shard_digest':hashlib.sha256(''.join(ident).encode()).hexdigest(),
     'native_geometry':'Class-aware retained OWL decode(n<=300) and ECDet NMS70 top100; best same-class IoU on GT; all-class sensitivity separate.',
     'readout':'4-fold grouped, softmax ridge fixed weight lambda=.001/intercept lambda=.0001, per-instance L2; fit only cross-scene one-to-one same-class eligible targets, both arms exactly same students and true heldout inputs; <= one trained shared-parent diagnostic, not AP.'}
for name,arr in [('probe-state',Wdict),('held-target-evidence',dict(scene=sc,fold=fold,aid=raw['aid'],y=y,valid=valid,support=support,tiou=raw['tiou'],siou=raw['siou'],**{'loss_'+k:v for k,v in loss.items()},**{'pred_'+k:v for k,v in pred.items()}))]:
    p=OUT/(name+'.npz');q=p.with_suffix('.part')
    with q.open('wb') as h:np.savez_compressed(h,**arr);h.flush();os.fsync(h.fileno())
    with np.load(q,allow_pickle=False) as rd:
        for k,v in arr.items():
            assert np.all(rd[k]==v) if v.dtype.kind not in 'fc' else np.array_equal(rd[k],v,equal_nan=True)
    os.replace(q,p)
agg['assess_sha256']=digest(Path(__file__))
agg['output_sha256']={k:digest(OUT/(k+'.npz')) for k in ['held-target-evidence','probe-state']}
dumps(OUT/'fit-receipts.json',fitreceipts);dumps(OUT/'summary.json',agg)
print(json.dumps({'all':agg['conditions']['all'],'teacher_not_better':agg['conditions']['teacher_not_better'],'shard_digest':agg['shard_digest']}),flush=True)
