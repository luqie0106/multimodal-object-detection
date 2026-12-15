"""B1-T: B-only fitted credit; unlabelled H seats and locked scores before scoring."""
from pathlib import Path
from dataclasses import replace
from collections import defaultdict
import json, os, pickle, sys
import joblib
import numpy as np

ROOT = Path.cwd()
OUT = Path(__file__).resolve().parent
RUN = ROOT/'runs/research'
PROTOCOL = 'd952da4c0e42a104e7d2b5d8f9c282369da31281'
ROWS = 59968
FA = RUN/'c3r-20261214a'
FA_CHECKPOINT_SHA = '4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748'
REF = ROOT/'runs/ops/ecdet-closeout-fusion-20261210/results/V38-dual44-control-ECDet2/predictions.json.gz'
REF_SHA = 'fc88e8a49c6ce3b41ea725a8a453f8d423f84f816babfd763a6b53c12d7986b1'
H_PATHS = [
    (FA/'fa/final_export/final_ema_h600_raw_top300.json', '2e76ec8d3921dbb2cc74e712e51bd972d8898f2de7ff2db27113c52bd7e10db8'),
    (RUN/'r20-lgf-20261215a/R/H.json.gz', 'e5393a451501aaacf4acf4ce30b30754190a8c8c2c09f607d45ac4356b4f37e8'),
    (RUN/'r20-lgf-20261215a/D/H.json.gz', 'ca7418ee8d1c2e59c4a8dfb9e50c19525ac8f9ce0b1c7702b7364ce8445f76df'),
]
SEATS = OUT/'h_parents.npz'
HEADS = OUT/'heads.joblib'
REQUESTS = OUT/'h_requests.npz'
ARMS = ('REF','M','N','D','V-only')
CFG = dict(max_leaf_nodes=15,min_samples_leaf=100,l2_regularization=1,
           learning_rate=.08,early_stopping=False,random_state=31)
COLS = [f'{member}.{t:.2f}.{kind}' for member in ('F','R','D')
        for t in (.50,.75,.90,.95) for kind in ('max','remaining')]
COLS += [f'class{i}' for i in range(12)]
COLS += [f'{s}.{a}' for s in ('p','q','q-p') for a in ('cx','cy','w','h')]

def read(p):
    return json.loads(p.read_bytes())

def sha(p):
    import hashlib
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()

def save(p,v):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,separators=(',',':'),allow_nan=False,default=lambda a:a.tolist())+'\n')
    tmp.replace(p)

def fit():
    from sklearn.ensemble import HistGradientBoostingClassifier as Classifier, HistGradientBoostingRegressor as Regressor
    from time import process_time
    b0=RUN/'r25-a-20261215'
    qb=RUN/'r24-a-20261215'
    b0input=b0/'B0_oof.npz'
    p0,h0=qb/'parents.npz',qb/'requests.npz'
    expected=['37837121787edcaf13646ec46f9bb72156380fe2f682ed8facc5a2f292da4be3',
              'fb3666d928812f9f0ad4d05b6855e2f3d830dd3fe5847c1c884e032af231302a',
              'd94642375116d59b54a6877a9196e2d1f72d47b8e17555f586ce6ac991d8a347']
    paths=[b0input,p0,h0]
    digests=[sha(p) for p in paths]
    assert expected==digests
    assert read(qb/'capture.json')['parent_sha']==digests[1]
    plans={
        'M_E':('Th','E',40,'log_loss'), 'N_E':('T','E',40,'log_loss'),
        'Q':('T','Y_E1',40,'squared_error'), 'D':('Th','Y',80,'squared_error'),
        'V-only':('V','Y',80,'squared_error'),
    }
    assert read(ROOT/'r31_astra_config.json')['head']==dict(CFG,max_iter=80)
    with np.load(b0input) as z, np.load(p0) as p, np.load(h0) as h:
        assert list(z['stems'])==list(p['stems'])==list(h['stems']) and p['dims'].shape==(700,2)
        x,e,y=z['X'],z['E'],z['Y']
        pp=p['boxes']; qq=h['raw_cxcywh'].reshape(-1,4)
        hidden=h['hidden']
        assert x.shape==(70000,73) and hidden.shape==(700,100,256) and hidden.dtype==np.float32
        assert np.array_equal(x[:,49:61].argmax(1),p['cls'])
        assert np.array_equal(x[:,61:65],pp.astype('f')) and np.array_equal(x[:,65:69],qq)
        assert np.array_equal(x[:,69:73],(qq-pp).astype('f')) and np.all(p['dims']>0)
        assert e.dtype==bool and int(e.sum())==9630 and not y[~e].any()
        t=x[:,25:73]
        v=x[:,25:49]
        feats={'T':t, 'V':v, 'Th':np.column_stack((t,hidden.reshape(-1,256)))}
    assert np.isfinite(feats['Th']).all()
    done={}
    clock={}
    assert not HEADS.exists() and not (OUT/'heads.json').exists()
    # A failed partial run is not allowed to restart completed fits silently.
    (OUT/'fit.started').open('x').close()
    for k,(shape,objective,n,loss) in plans.items():
        tm=process_time()
        f=feats[shape]
        if objective=='E':
            model=Classifier(**CFG,max_iter=n,loss=loss).fit(f,e)
        else:
            model=Regressor(**CFG,max_iter=n,loss=loss).fit(f[e] if objective=='Y_E1' else f,
                                                          y[e] if objective=='Y_E1' else y)
        assert model.n_iter_==n
        done[k]=model
        clock[k]=process_time()-tm
    joblib.dump(done,HEADS)
    grid=[0,.01,.5,.99,1]
    save(OUT/'heads.json',dict(protocol=PROTOCOL,source=os.environ['SRC'],config=CFG,plans=plans,
         columns=COLS,hidden=[f'h{i}' for i in range(256)],inputs=dict(zip(map(str,paths),digests)),
         E_positive=int(e.sum()),rows=len(e),cpu_fit_s=clock,model_sha=sha(HEADS),
         quantiles_grid=grid,feature_quantiles=np.quantile(t,grid,axis=0),
         hidden_quantiles=np.quantile(hidden.reshape(-1,256),grid,axis=0)))
    print('B-only heads frozen',sha(HEADS),clock,flush=True)

def locked_heads():
    lock=read(OUT/'heads.json')
    assert lock['protocol']==PROTOCOL and sha(HEADS)==lock['model_sha']
    assert lock['config']==CFG and lock['columns']==COLS
    return joblib.load(HEADS),lock

def shared():
    sys.path.insert(0,str(RUN/'r22-kiro-20261215'))
    import r22 as R
    return R

def parents():
    from e05_competition_eval import valid_box
    from r38_r39_evaluate import unpack
    from r15_score import read as load
    _, lock=locked_heads()  # deserialize B-only heads before opening H inputs
    cohort=[]
    for p,expected in [(REF,REF_SHA),*H_PATHS]:
        h=sha(p)
        assert h==expected,(p,h)
        cohort.append(h)
    R=shared()
    E=R.C.E
    spec=read(ROOT/'mmd_r38_r39_v16.json')
    images=E.validation_images(E.checked(ROOT,spec['manifest']),ROOT)
    stems=[p.stem for p in images]
    assert len(stems)==len(set(stems))==600
    dims=read(E.checked(ROOT,spec['dimensions']))
    ref=unpack(load(REF))
    assert set(ref)==set(stems)
    tracepath=RUN/'r24-b-k1-20261215/traces.pkl'
    assert read(tracepath.parent/'b_ref.json')['refsha']==REF_SHA
    with tracepath.open('rb') as f: tr=pickle.load(f)
    assert set(tr)==set(stems)
    offsets=np.r_[0,np.cumsum([len(ref[s]) for s in stems])]
    assert offsets[-1]==ROWS and 0<np.diff(offsets).min()<=np.diff(offsets).max()<=100
    b=[];raw=[]
    for s in stems:
        a=tr[s][0][:100]
        assert [p for p,_ in a]==ref[s]
        assert all(valid_box(p) for p in ref[s])
        b.extend(ref[s]);raw.extend(q for _,q in a)
    sr=np.asarray(raw,float);rc=np.asarray([p.confidence for p in b],float)
    assert np.isfinite(sr).all() and np.all((sr>0)&(sr<=1))
    c=rc**2/sr
    assert np.isfinite(c).all() and np.all((c>=.001-1e-10)&(c<=1.+1e-10))
    del tr
    # F/R/D are the H1 original raw exports, not shadow identity or mature substitutes.
    from rank import support
    vv=[]
    for p,_ in H_PATHS:
        native=R.C.candidates(p,stems)
        vv.append(np.vstack([support(ref[s],native[s]) for s in stems]))
        del native
    v=np.column_stack(vv).astype(np.float32)
    assert v.shape==(ROWS,24) and np.isfinite(v).all()
    np.savez(SEATS,stems=stems,images=[str(p) for p in images],dims=[dims[s] for s in stems],
             offsets=offsets,p=np.asarray([p.xywh for p in b]),cls=[p.category for p in b],
             old=rc,raw=sr,credit=c,v=v)
    save(OUT/'h_parents.json',dict(rows=ROWS,n=len(stems),B_lock=lock['model_sha'],bank_sha=sha(SEATS),
         REF_sha=cohort[0],native=dict(zip(('F','R','D'),cohort[1:])),trace_sha=sha(tracepath),
         raw_minmax=[sr.min(),sr.max()],credit_minmax=[c.min(),c.max()],native_coverage=(v[:,::8]>0).sum(0)))
    print('H unlabeled 59,968 identities, scores and F/R/D support frozen',sha(SEATS),flush=True)

def scores():
    heads,lock=locked_heads()
    rec=read(OUT/'capture.json')
    assert rec['bank_sha']==sha(SEATS) and rec['requests_sha']==sha(REQUESTS)
    assert rec['head_sha']==lock['model_sha'] and rec['checkpoint']==FA_CHECKPOINT_SHA
    with np.load(SEATS) as p, np.load(REQUESTS) as qr:
        offsets=p['offsets']
        assert np.array_equal(qr['stems'],p['stems']) and np.array_equal(qr['offsets'],offsets)
        assert str(qr['parent_sha'])==rec['bank_sha']
        q=qr['q']; h=qr['hidden']; v=p['v']
        t=np.column_stack((v,np.eye(12)[p['cls']],p['p'],q,q-p['p'])).astype('f')
        th=np.column_stack((t,h))
        assert th.shape==(ROWS,304) and h.dtype==np.float32 and np.isfinite(th).all()
        qq=heads['Q'].predict(t)
        utility=np.column_stack((heads['M_E'].predict_proba(th)[:,1]*qq,heads['N_E'].predict_proba(t)[:,1]*qq,
                                 heads['D'].predict(th),heads['V-only'].predict(v)))
        new=np.column_stack((p['old'],np.sqrt(p['raw'][:,None]*(p['credit'][:,None]+np.clip(utility,.001,1))/2)))
        assert np.isfinite(new).all() and np.all((new>=0)&(new<=1))
        np.savez(OUT/'scores_locked.npz',stems=p['stems'],offsets=offsets,arms=ARMS,
                 class_ids=p['cls'],xywh=p['p'],raw=p['raw'],score=new,utility=utility)
        g=lock['quantiles_grid']
        quant=dict(grid=g,B=lock['feature_quantiles'],H=np.quantile(t,g,axis=0),
                   B_hidden=lock['hidden_quantiles'],H_hidden=np.quantile(h,g,axis=0))
        save(OUT/'scores_locked.json',dict(arms=ARMS,pred_sha=sha(OUT/'scores_locked.npz'),heads_sha=lock['model_sha'],
             parent_sha=rec['bank_sha'],queries_sha=rec['requests_sha'],rows=ROWS,feature_quantiles=quant))
    print('prediction cache locked before H labels',flush=True)

def score():
    from e05_competition_eval import Box, score_competition
    cap=read(OUT/'scores_locked.json')
    assert cap['pred_sha']==sha(OUT/'scores_locked.npz')
    assert not (OUT/'result.json').exists()
    R=shared()
    E=R.C.E
    spec=read(ROOT/'mmd_r38_r39_v16.json')
    with np.load(OUT/'scores_locked.npz') as b, np.load(SEATS) as parents:
        stems=list(b['stems']); off=b['offsets']
        expected=list(ARMS)==list(b['arms'])
        assert expected and np.array_equal(parents['stems'],stems) and np.array_equal(parents['offsets'],off)
        yy,labels,xy=b['score'],b['class_ids'],b['xywh']
        no_f=parents['v'][:,0]==0
    # First and only authoritative H annotation payload read; no model/feature code below.
    (OUT/'score.started').open('x').close()
    gt,_=E.truth_inputs(ROOT,spec,stems)
    _,scene,draws,masks=R.C.partition(stems,gt,'H')
    W=np.vstack([np.ones(600,int),draws,*[masks[k] for k in ('fold0','fold1','fold2','fold3','fold4','A','B','new')]])
    im=np.repeat(np.arange(600),np.diff(off))
    top10=(np.arange(ROWS)-off[im])<10
    match_groups=[]
    for i,s in enumerate(stems):
        rows=defaultdict(list)
        for j in range(off[i],off[i+1]):rows[labels[j]].append(j)
        truths=defaultdict(list)
        for j,g in enumerate(gt[s]):truths[g.category].append((j,g.xyxy))
        for c,idx in rows.items():
            same=truths[c]
            if not same:continue
            tab=[]
            for j in idx:
                box=Box(int(c),tuple(xy[j]))
                tab.append(sorted([(a,R.iou(box.xyxy,z)) for a,z in same],key=lambda a:-a[1]))
            match_groups.append((i,np.array(idx),tab))
    nc=np.asarray([np.bincount([g.category for g in gt[s]],minlength=12) for s in stems])
    keep=[i for i,c in enumerate(R.CLASSES) if c not in ('ball','tricycle')]
    metrics=['mAP12',*[f'AP{round(t*100)}' for t in R.T],'mAP10']
    def met(x):
        m=x.mean(0)
        return np.c_[m.mean(1),m,x[keep].mean((0,2))]
    ap={}; summaries={}; ref_match=None
    for arm,z in zip(ARMS,yy.T):
        hit=np.full((10,ROWS),-1,np.int16)
        for i,idx,tbl in match_groups:
            loc=np.argsort(-z[idx],kind='stable')
            ordered=[tbl[j] for j in loc]
            for k,t in enumerate(R.T):
                hit[k,idx[loc]]=R.A.assign(ordered,t,len(gt[stems[i]]))
        by=np.zeros((12,len(W),10))
        for c in range(12):
            ids=np.flatnonzero(labels==c)
            ids=ids[np.argsort(-z[ids],kind='stable')]
            flags=hit[:,ids]>=0
            by[c]=R.paired(W,W@nc[:,c],im[ids],np.nonzero(flags)[1],np.r_[0,flags.sum(1).cumsum()])
        pred={s:[Box(int(labels[j]),tuple(xy[j]),float(z[j])) for j in range(off[i],off[i+1])]
              for i,s in enumerate(stems)}
        official=score_competition(gt,pred)
        gold=np.array([list(official['per_class'][c]['by_iou'].values()) for c in R.CLASSES])*100
        assert np.max(abs(by[:,0]-gold))<1e-8
        m=met(by)
        if ref_match is None:
            ref_match=hit
            assert abs(m[0,0]-60.360189)<1e-6 and abs(m[0,-1]-60.649484)<1e-6,m[0]
        gain=np.zeros(10,int);loss=np.zeros(10,int)
        for i in range(600):
            for k in range(10):
                sl=slice(off[i],off[i+1])
                a,d=set(ref_match[k,sl]),set(hit[k,sl])
                a.discard(-1);d.discard(-1)
                gain[k]+=len(d-a);loss[k]+=len(a-d)
        def coverage(mask):
            dz=z[mask]-yy[mask,0]
            return dict(rows=int(mask.sum()),changed=int((dz!=0).sum()),raised=int((dz>0).sum()),
                lowered=int((dz<0).sum()),score_delta_quantile=np.quantile(dz,[0,.01,.5,.99,1]) if dz.size else [])
        num=hit>=0; prev=ref_match>=0
        summaries[arm]=dict(AP=m[0],per_class=by[:,0],folds=m[601:606],
            strata=dict(zip(('A','B','new'),m[606:609])),GT_gained=gain,GT_lost=loss,matched=num.sum(1),
            row_TP_activated=(num&~prev).sum(1),row_TP_deactivated=(prev&~num).sum(1),
            row_TP_GT_changed=(num&prev&(hit!=ref_match)).sum(1),
            coverage={k:coverage(v) for k,v in [('all',np.ones(len(z),bool)),('top10',top10),('noF',no_f)]})
        ap[arm]=by
        print(arm,m[0],flush=True)
    contrasts={}
    for target in ARMS:
        if target=='M':continue
        by=ap['M']-ap[target]; m=met(by)
        largest=np.argsort(-by[:,0,:].mean(1),kind='stable')[:2]
        rest=by[np.setdiff1d(np.arange(12),largest)].mean((0,2))
        contrasts[target]=dict(point=m[0],ci95=np.quantile(m[1:601],[.025,.975],axis=0).T,
            ci975=np.quantile(m[1:601],[.0125,.9875],axis=0).T,folds=m[601:606],
            strata=dict(zip(('A','B','new'),m[606:609])),per_class=by[:,0],
            drop_largest=dict(classes=[R.CLASSES[j] for j in largest],point=rest[0],
                ci95=np.quantile(rest[1:601],[.025,.975])))
    x=contrasts['REF']
    gate=dict(map12_ge_point10=bool(x['point'][0]>=.10),ci975_low_positive=bool(x['ci975'][0,0]>0),
              map10_positive=bool(x['point'][-1]>0),ap50_nonnegative=bool(x['point'][1]>=0),
              **{f'map12_over_{k}':bool(contrasts[k]['point'][0]>0) for k in ('N','D','V-only')})
    eligible=all(gate.values())
    undecided=all(v for k,v in gate.items() if k!='ci975_low_positive')
    save(OUT/'result.json',dict(protocol=PROTOCOL,source=os.environ['SRC'],frozen=cap,
        cohort=dict(images=len(stems),rows=ROWS,scenes=len(set(scene.values())),gt=nc.sum(0),
                    strata={k:int(masks[k].sum()) for k in ('A','B','new')}),
        resampling=dict(seed=20261207,n=600),classes=R.CLASSES,metrics=metrics,arms=summaries,
        M_minus=contrasts,gate=gate,verdict='candidate' if eligible else 'inconclusive' if undecided else 'not_pass',
        mechanisms={k:bool(contrasts[k]['ci975'][0,0]>0) for k in ('N','D')}))
    print('B1-T frozen gates',gate,flush=True)

if __name__=='__main__':
    {'fit':fit,'parents':parents,'predict':scores,'score':score}[sys.argv[1]]()
