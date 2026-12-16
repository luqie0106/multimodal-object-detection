"""R26-B §5, H600 attribution only. No new score arm, no fitting, no raw AP."""
from ledger import *
import ledger as L
from rank import support, arr, iou_matrix
from scipy.stats import kendalltau, spearmanr

TOP=J/'r25-a-b1t-20261215'
ENDS=[J/'r22-r-h1-20261215',J/'r22-r-h2-20261215']
B2=J/'r26-b-s2-20261216-1040a'
NATIVE=[R.C.FA['H'],R.A.R20/'R/H.json.gz',R.A.R20/'D/H.json.gz']
HFILE={
 TOP/'h_parents.npz':'eac89ec7663a22f52165b705cecfb51dea4e5680aa610a586e42b0839b0fa7d0',
 TOP/'scores_locked.npz':'42de9f0a82abeb7cd556b34b18fd6299d7a3ccd96ff4bdc7f434774a5ddd1410',
 TOP/'result.json':'cb1b3314151af05e880db0cab8b8f553a22ec9c2a6c937d025ad63c0f942a9d8',
 ENDS[0]/'scores.npz':'25eaef4cf48e2e689810a4922312905dbd8aa1a62bb7dd9bb7dea6da03ca34c9',
 ENDS[0]/'result.json':'a1d71a6bcccbfaf089152a13b7a8b76e3d0690433578c287c5d8da06d4af38be',
 ENDS[1]/'scores.npz':'67fed542aa220ef7ee0524a3f39e70f55be4268a9b07d408d1eadd1efa906bd2',
 ENDS[1]/'result.json':'ddad7d916450472341883f21a59957d47496ac23ebe2b6b7d9028dfab892c543',
 R.C.C3/'hgroups.json':'33f02e7fda123f0ea4df6e5d5cf1ca839429de9e3d516c85262a37b1613db36a',
 B2/'result.json':'32273a7147e9120e6d99d54d10cbf8bfb6b1c7720caf50035e376c1eb074bb65',
 B2/'locked.npz':'d7e8540629efccb0f2ddc06d92d38c9004b8130252f22f58a1362c7659a18058',
 B2/'ledger.npz':'cc297fcd08d7ff491c1f9734d7f103615f1e3b7a90d4a879da907dc8b7a0e878',
 **dict(zip(NATIVE,('2e76ec8d3921dbb2cc74e712e51bd972d8898f2de7ff2db27113c52bd7e10db8',
 'e5393a451501aaacf4acf4ce30b30754190a8c8c2c09f607d45ac4356b4f37e8',
 'ca7418ee8d1c2e59c4a8dfb9e50c19525ac8f9ce0b1c7702b7364ce8445f76df'))),
}
TH=(.50,.75,.90,.95)
SPECPATH=R.ROOT/'mmd_r38_r39_v16.json'
COLS=[f'{m}.{t:.2f}' for m in ('F','R','D') for t in TH]
METRICS=['mAP12',*[f'AP{round(t*100)}' for t in T],'mAP10']

def bank(cohort,off,box,cls,score):
    a=NS(**vars(cohort))
    a.off,a.box,a.cls=off,box,cls
    a.im=np.repeat(np.arange(len(a.stems)),np.diff(off))
    a.slot=np.arange(len(cls))-off[a.im]
    a.sid=a.imgsid[a.im]
    a.fold=a.imgfold[a.im]
    assert np.isfinite(box).all() and np.isfinite(score).all()
    a.index={s:i for i,s in enumerate(a.stems)}
    a.ref={s:[Box(int(cls[j]),tuple(map(float,box[j])),float(score[j])) for j in range(off[i],off[i+1])]
             for i,s in enumerate(a.stems)}
    a.multi=[]
    a.tables=R.A.group_data(a)[0]
    best=np.zeros(len(cls))
    for g in a.tables:
        g.ix=off[a.index[g.stem]]+np.array([r[0] for r in g.rows])
        best[g.ix]=[x[0][1] if x else 0 for x in g.table]
    a.e=best>=.30
    a.z=(best[:,None]>=np.array(T)).mean(1)
    return a

def build(a,s,ref_match=None,score=True):
    hit=np.full((10,len(s)),-1,np.int16) if ref_match is None else ref_match.copy()
    local=np.empty(len(s),int)
    for g in a.tables:
        pos=np.argsort(-s[g.ix],kind='stable')
        ids=g.ix[pos]
        local[ids]=np.arange(len(ids))
        if np.array_equal(ids,g.ix):
            if ref_match is None:hit[:,ids]=g.base
        elif g.truth:
            tbl=[g.table[j] for j in pos]
            for t,v in enumerate(T):hit[t,ids]=R.A.assign(tbl,v,len(g.truth))
    b=NS(hit=hit,local=local,s=s)
    if not score: return b  # raw is a label/consumption counterfactual, never a new AP arm
    b.ids=order(a,s)
    b.rank=np.empty(len(s),int)
    for ix in b.ids:b.rank[ix]=np.arange(len(ix))
    b.ap=calc(a,b.ids,hit)
    pred={stem:[Box(int(a.cls[j]),tuple(a.box[j]),float(s[j])) for j in range(a.off[i],a.off[i+1])]
          for i,stem in enumerate(a.stems)}
    official=score_competition(a.gt,pred)
    gold=np.array([list(official['per_class'][c]['by_iou'].values()) for c in R.CLASSES])*100
    b.err=abs(b.ap[:,0]-gold).max()
    assert b.err<1e-8
    return b

def ds():
    for p,v in HFILE.items():
        assert R.sha(p)==v,('asset identity',str(p))
    for p in (R.C.SCENES,B0/'B0_oof.npz',P/'parents.npz'):assert R.sha(p)==L.H[p],p
    e=R.C.E
    spec=R.read(SPECPATH)
    with np.load(TOP/'h_parents.npz') as p,np.load(TOP/'scores_locked.npz') as q:
        stems=p['stems'].tolist()
        off,box,cls,raw,c,v,old=[p[k] for k in ('offsets','p','cls','raw','credit','v','old')]
        for k,val in [('stems',stems),('offsets',off),('class_ids',cls),('xywh',box),('raw',raw)]:
            assert np.array_equal(q[k],val),k
        assert q['arms'].tolist()==['REF','M','N','D','V-only']
        assert np.array_equal(q['score'][:,0],old)
        main,u=q['score'][:,1],clip(q['utility'][:,0])
        assert np.array_equal(c,old**2/raw) and np.array_equal(main,np.sqrt(raw*(c+u)/2))
        dim=p['dims']
    assert len(set(stems))==600 and off[-1]==59968 and v.shape==(59968,24)
    src=[]
    for dr in ENDS:
        with np.load(dr/'scores.npz') as r:
            assert r['image'].tolist()==np.repeat(stems,100).tolist()
            src.append(tuple(r[k] for k in ('box','category','W0','R22-R')))
    assert stems==[p.stem for p in e.validation_images(e.checked(R.ROOT,spec['manifest']),R.ROOT)]
    gt,dims=e.truth_inputs(R.ROOT,spec,stems)
    assert np.array_equal(dim,[dims[s] for s in stems]) and sum(map(len,gt.values()))==4028
    fold,groups,draws,masks=R.C.partition(stems,gt,'H')
    assert [int(masks[k].sum()) for k in ('A','B','new')]==[229,226,145]
    scene,sid=np.unique([groups[s] for s in stems],return_inverse=True)
    w=np.vstack([np.ones(600,int),draws,*[masks[f'fold{i}'] for i in range(5)],*[sid!=i for i in range(len(scene))]])
    nc=np.array([np.bincount([b.category for b in gt[s]],minlength=12) for s in stems])
    gs=w@nc
    assert w.shape==(970,600) and gs[601:606].sum(1).tolist()==[892,833,823,749,731]
    cohort=NS(stems=stems,gt=gt,w=w,gt_n=gs,scene=scene,imgsid=sid,imgfold=np.array([fold[s] for s in stems]))
    return cohort,src,(off,box,cls,raw,c,v,old,main,u)

def atten(co,src):
    stats=[]; diffs=[]
    for (box,cls,s,r),dr in zip(src,ENDS):
        h=R.read(dr/'result.json')
        a=bank(co,np.arange(601)*100,box,cls,s)
        aa=build(a,s)
        rr=build(a,r,aa.hit)
        z=rr.ap-aa.ap
        for k,v in [('W0',aa),('R22-R',rr)]:
            assert abs(v.ap[:,0]-h['arms'][k]['overall']['per_class_ap_pct']).max()<1e-8
        m=metrics(z)
        hist=h['arms']['R22-R']['overall']
        assert abs(m[0,:11]-hist['delta_pp']).max()<1e-8
        assert abs(np.quantile(m[1:601,:11],[.025,.975],axis=0).T-hist['ci95_pp']).max()<1e-8
        stats.append(dict(delta=effect(z),abs_rank_exceed=h['diagnostics']['abs_rank_exceed_by_class'],
                          member_patterns=h['diagnostics']['member_patterns'],raw_quantiles=L.quant(s),
                          clip_rate=h['diagnostics']['clip_rate'],matched_points=((rr.hit>=0)&(aa.hit>=0)).sum(1),
                          formal_match_events=count_events(a,aa,rr)))
        diffs.append(z)
        R.info('endpoint paired parity',dr.name,m[0,0])
    return dict(H1=stats[0],H2=stats[1],H2_minus_H1=effect(diffs[1]-diffs[0]))

def by_ratio(W,im,mask,v,names):
    n=W[0:601]@np.bincount(im[mask],minlength=W.shape[1])
    ret=dict(n=int(n[0]),valid_draws=int((n[1:]>0).sum()),means=None,ci95=None)
    if n[0]:
        sums=np.stack([W[:601]@np.bincount(im[mask],weights=col[mask],minlength=W.shape[1]) for col in v],axis=1)
        x=sums[n>0]/n[n>0,None]
        ret.update(means=dict(zip(names,x[0])),ci95=None if len(x)==1 else dict(zip(names,np.quantile(x[1:],[.025,.975],axis=0).T)))
    return ret

def conditions(a,raw,c,u,ref,new):
    y=(ref.hit>=0).mean(0)
    f=(y-c)*(u-c);sq=(u-c)**2
    naive=(y-c)**2-(y-(c+u)/2)**2
    assert abs(naive-f+sq/4).max()<1e-14
    v=[f,sq,naive,(y-c)**2,(y-u)**2,(y-(c+u)/2)**2,y]
    labels=['direction','step_l2','equal_saved','old_mse','new_mse','blend_mse','Y']
    allr=by_ratio(a.w,a.im,np.ones(len(y),bool),v,labels)
    def bins(x):
        idx=np.clip(np.searchsorted(np.linspace(0,1,11),x,side='right')-1,0,9)
        return [by_ratio(a.w,a.im,idx==i,v,labels) for i in range(10)]
    def corr(x,z):
        if min(len(np.unique(x)),len(np.unique(z)))<=1:return None
        return dict(spearman=spearmanr(x,z).statistic,kendall_tau_b=kendalltau(x,z,variant='b').statistic)
    corr_rows={}
    for i,name in enumerate(R.CLASSES):
        m=a.cls==i
        corr_rows[name]={'rows':int(m.sum()),'raw_REF':corr(raw[m],ref.s[m]),
          'REF_M':corr(ref.s[m],new.s[m]),'old_new_credit':corr(c[m],u[m]),
          'old_credit_Y':corr(c[m],y[m]),'new_credit_Y':corr(u[m],y[m])}
    return dict(all=allr,raw_bins=bins(raw),credit_bins=bins(c),ranks=corr_rows)

def shifts(a,v,u,b_raw,y):
    with np.load(B0/'B0_oof.npz') as p,np.load(P/'parents.npz') as p0,np.load(B2/'locked.npz') as l,np.load(B2/'ledger.npz') as s:
        assert np.array_equal(p['fold'],l['fold']) and np.array_equal(p['fold'],s['fold'])
        assert np.array_equal(p['stems'],l['stems']) and np.array_equal(p['stems'],p0['stems']) and np.array_equal(p['stems'],s['stems'])
        assert np.array_equal(p0['cls'],s['cls']) and l['arms'].tolist()==list(RED)
        bv=p['X'][:,25:49]
        bb=p0['boxes']
        bc=p0['cls']
        by=p['Y'];be=p['E'];bu=l['utility'][:,0];bz=s['Z']
        assert np.array_equal(l['scores'][:,0],np.sqrt(p0['confidence']*clip(bu)))
        scenes=R.read(R.C.SCENES)['scene_groups']
        _,b_sid=np.unique([scenes[s] for s in p['stems']],return_inverse=True)
        bw=np.vstack([np.ones(700,int),np.random.default_rng(20261207).multinomial(290,np.ones(290)/290,600)[:,b_sid]])
    names=['E','Z','Y','Z_minus_Y','M_MSE_raw','M_MSE_clip']
    Hm=[a.e,a.z,y,a.z-y,(b_raw-y)**2,(u-y)**2]
    Bm=[be,bz,by,bz-by,(bu-by)**2,(clip(bu)-by)**2]
    def describe(m,v,b):
        x=v[m,::2];z=v[m,1::2];d=x-z
        return dict(rows=len(x),max_positive=(x>0).mean(0),remaining_positive=(z>0).mean(0),
        max_quantiles=np.quantile(x,[0,.01,.1,.5,.9,.99,1],axis=0),remaining_quantiles=np.quantile(z,[0,.01,.1,.5,.9,.99,1],axis=0),
        gap_quantiles=np.quantile(d,[0,.01,.1,.5,.9,.99,1],axis=0),gap_rate=(d>0).mean(0),
        gap_pairs=(d>0).astype(int).T@(d>0).astype(int),gap_total=np.bincount((d>0).sum(1),minlength=13),
        norm_boxes=np.quantile(b[m],[0,.01,.1,.5,.9,.99,1],axis=0),norm_area=L.quant(b[m,2]*b[m,3]))
    B=[];HH=[];grid=[];unB=unH=0
    G0=np.arange(len(bc))//100
    ar0=bb[:,2]*bb[:,3];ar1=a.box[:,2]*a.box[:,3]
    for i in range(12):
        q0=bc==i;q1=a.cls==i
        B.append(describe(q0,bv,bb));HH.append(describe(q1,v,a.box))
        area=np.median(ar0[q0])
        qpos=q0&(bv[:,0]>0);fmax=np.median(bv[qpos,0]) if qpos.any() else None
        def bis(x):
            return np.where(x==0,0,1+(x>fmax)) if fmax is not None else np.where(x==0,0,1)
        x0=bis(bv[:,0]);x1=bis(v[:,0]);u0=(ar0>area);u1=(ar1>area)
        tab=[]
        for j in (0,1):
            for k in (0,1,2):
                h=q1&(u1==j)&(x1==k);b=q0&(u0==j)&(x0==k)
                n0=int(b.sum());n1=int(h.sum())
                if n1==0:unB+=n0
                if n0==0:unH+=n1
                tab.append(dict(area_high=j,F_level=k,common=bool(n0 and n1),
                    B=by_ratio(bw,G0,b,Bm,names),H=by_ratio(a.w,a.im,h,Hm,names)))
        grid.append(dict(category=i,median_area_B=area,median_positive_F50_B=fmax,cells=tab))
    return dict(cols=COLS,B=describe(np.ones(len(bc),bool),bv,bb),H=describe(np.ones(len(v),bool),v,a.box),
                by_class_B=B,by_class_H=HH,grid=grid,unshared=dict(B_rows=unB,H_rows=unH,
                B_fraction=unB/len(bc),H_fraction=unH/len(v)))

def witness(a,raw,v,ref):
    raw_labels=build(a,raw,ref.hit,score=False)
    vv=v.copy()
    shared=np.zeros_like(v[:,::2],bool)
    shared_witnesses=np.zeros((3,4),int)
    changed_groups=[]
    for g in a.tables:
        # REF is original post-credit order; same-class only, ties preserve identity.
        p=np.argsort(-raw[g.ix],kind='stable')
        if not np.array_equal(p,np.arange(len(p))):changed_groups.append((g,p))
    changed_rows=np.zeros(len(raw),bool)
    for g,_ in changed_groups:changed_rows[g.ix]=True
    for aidx,pth in enumerate(NATIVE):
        db=R.C.candidates(pth,a.stems)
        by={s:{} for s in a.stems}
        for s,rows in db.items():
            for r in rows:by[s].setdefault(r.category,[]).append(r)
        del db
        sl=slice(aidx*8,aidx*8+8)
        for g,j in changed_groups:
            nat=by[g.stem].get(g.cat,[])
            prev=[b for _,b in g.rows]
            q=support(prev,nat).astype('f')
            assert np.array_equal(q,v[g.ix,sl]),('REF witness identity',g.stem,g.cat,aidx,float(np.max(abs(q-v[g.ix,sl]))))
            new=support([prev[k] for k in j],nat).astype('f')
            vv[g.ix[j],sl]=new
            if len(nat):
                _,x,_=arr(prev);_,z,p=arr(nat)
                sim=iou_matrix(x,z)
                for i,t in enumerate(TH):
                    ok=(sim>=t)&(p[None,:]>0)
                    both=ok.sum(0)>1
                    shared_witnesses[aidx,i]+=both.sum()
                    shared[g.ix,aidx*4+i]=ok[:,both].any(1)
        del by
        R.info('raw witness',pth.name,len(changed_groups))
    assert np.array_equal(vv[:,::2],v[:,::2])
    z=vv[:,1::2]-v[:,1::2]
    assert not np.any((z!=0)&~shared)
    hit0,hit1=ref.hit>=0,raw_labels.hit>=0
    y0,y1=hit0.mean(0),hit1.mean(0)
    chv=(z!=0).any(1);chy=y0!=y1
    cy=raw_labels.hit!=ref.hit
    dlt=count_events(a,ref,raw_labels)
    def cross(x,y,sel=None):
        c=2*x.astype(int)+y.astype(int)
        return np.bincount(c if sel is None else c[sel],minlength=4).reshape(2,2)
    out=dict(affected_groups=len(changed_groups),affected_rows=int(changed_rows.sum()),
             affected_images=len({g.stem for g,_ in changed_groups}),
             max_changed=0,remaining_up=(z>0).sum(0),remaining_down=(z<0).sum(0),
             remaining_abs_nonzero=[L.quant(abs(t[t!=0])) for t in z.T],shared_rows=shared.sum(0),
             shared_witnesses=shared_witnesses,any_remaining_rows=int(chv.sum()),any_matched_row_changed=cy.any(0).sum(),
             label_counts=dlt,Y_up=(y1>y0).sum(),Y_down=(y1<y0).sum(),
             unmatched_with_eligible_REF=((~hit0)&(a.z[None,:]>=(np.arange(1,11)[:,None]/10))).sum(1),
             unmatched_with_eligible_raw=((~hit1)&(a.z[None,:]>=(np.arange(1,11)[:,None]/10))).sum(1),
             cross=cross(chv,chy),changed_groups_cross=cross(chv,chy,changed_rows),
             cross_by_T=[cross(chv,cy[i]) for i in range(10)])
    return out,raw_labels.hit,vv

def main():
    assert sys.argv[1:]==['S3'] and os.environ['CUDA_VISIBLE_DEVICES']==''
    co,src,real=ds()
    ep=atten(co,src)
    estimate(25,'remaining exact B1-T ledger and witness replay')
    off,box,cls,raw,c,v,s,m,u=real
    a=bank(co,off,box,cls,s)
    a.bins=np.asarray([a.slot<10,v[:,0]==0,(v[:,1::2]<v[:,::2]).any(1)],int)
    ref,new=build(a,s),None
    new=build(a,m,ref.hit)
    assert np.array_equal(ref.hit[9],new.hit[9]) and (ref.hit[9]>=0).sum()==469
    prev=R.read(TOP/'result.json')
    for k,x in [('REF',ref),('M',new)]:
        old=prev['arms'][k]
        assert abs(x.ap[:,0]-old['per_class']).max()<1e-8
        assert abs(metrics(x.ap)[601:606]-old['folds']).max()<1e-8
        assert np.array_equal((x.hit>=0).sum(1),old['matched'])
        x.env=anchors(a,x)
    cmp=compare(a,ref,new,boot=True,strict_only=True)
    for k in ('point','ci95'):
        assert abs(np.asarray(cmp['delta'][k])-prev['M_minus']['REF'][k]).max()<1e-8
    R.info('B1-T parity',cmp['delta']['point'][0],cmp['delta']['point'][-2])
    with np.load(TOP/'scores_locked.npz') as p: ur=p['utility'][:,0]
    sh=shifts(a,v,u,ur,(ref.hit>=0).mean(0))
    cr=conditions(a,raw,c,u,ref,new)
    ww,hit_raw,vv=witness(a,raw,v,ref)
    np.savez_compressed(OUT/'ledger.npz',stems=a.stems,offsets=off,cls=cls,parent=a.slot,fold=a.fold,scene=a.scene,sid=a.sid,
        Z=a.z,REF_s=s,M_s=m,raw=raw,c=c,u=u,REF_hit=ref.hit,M_hit=new.hit,raw_hit=hit_raw,
        REF_rank=ref.rank,M_rank=new.rank,REF_local=ref.local,M_local=new.local,
        REF_env=ref.env,M_env=new.env,REF_ap=ref.ap,M_ap=new.ap,REF_v=v,raw_v=vv)
    R.compact(OUT/'result.json',dict(stage='S3',domain='H600-only + B locked diagnostic reference',
              protocol='d92aa4a9c9ba708efa704299df4e69b1cf8ed2a6',prior='834af0cc35fe0d0c6b90dcc12180c2f065734fe3',
              source=os.environ['SRC'],versions=[platform.python_version(),np.__version__,sklearn_version],
              rows=len(cls),gt=a.gt_n[0],scenes=len(a.scene),thresholds=T,metrics=METRICS,classes=R.CLASSES,
              cohort={'images':len(a.stems),'fold_GT':a.gt_n[601:606].sum(1),'missing_vs_full100':60000-len(cls)},
              inputs={str(k):h for k,h in (HFILE|{p:L.H[p] for p in (R.C.SCENES,B0/'B0_oof.npz',P/'parents.npz')}).items()},
              v16={k:R.read(SPECPATH)[k] for k in ('manifest','truth','dimensions','folds')},
              paired='600 draws over 364 fixed scenes, seed 20261207; no fit; 95% descriptive',
              endpoints=ep,REF_AP=summary(metrics(ref.ap)),M_AP=summary(metrics(new.ap)),REF_to_M=cmp,
              shift=sh,conditional=cr,witness=ww,ledger=R.sha(OUT/'ledger.npz'),cpu_s=time.process_time(),
              maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    R.info('complete S3, STOP')

if __name__=='__main__':main()

