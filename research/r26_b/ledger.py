"""R26-B, frozen B-only matched-seat ledger. Input identity and limits: PROTOCOL.md §§2–4,7."""
import os, sys, time, json, resource, platform
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from numba import njit
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import HistGradientBoostingClassifier as HGC, HistGradientBoostingRegressor as HGR
from e05_competition_eval import score_competition, Box

OUT=Path(__file__).resolve().parent
J=OUT.parent
sys.path.insert(0,str(J/'r22-kiro-20261215'))
import r22 as R
P=J/'r24-a-20261215'
B0=J/'r25-a-20261215'
B1=J/'r25-a-b1-20261215'
FULL=('W0','M','N','D','R')
RED=('m','n','d','v','P')
HIST=('W0','split-h','split-no-h','direct-h','R22-R')
KEEP=np.array([i for i in range(12) if i not in (7,11)])
BLOCK=('top10','noF','gap')
G=np.arange(70000)
IM=G//100
T=R.T
H={R.C.B:'3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a',
   R.C.SCENES:'2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2',
   P/'parents.npz':'fb3666d928812f9f0ad4d05b6855e2f3d830dd3fe5847c1c884e032af231302a',
   P/'requests.npz':'d94642375116d59b54a6877a9196e2d1f72d47b8e17555f586ce6ac991d8a347',
   B0/'B0_oof.npz':'37837121787edcaf13646ec46f9bb72156380fe2f682ed8facc5a2f292da4be3',
   B1/'B1_oof.npz':'46d8f1f67705a364913e754efadc761948c7f705b4730233f61705e39068ad64',
   B0/'B0.json':'907bc98619f0b6a4813c050bdb3f97a71ce706450954a8be2866e0c2214377bf',
   B1/'B1.json':'d7cf1a9b1ba1de4538deb643d23b482afc80ac93de491c772a1a9ff81d36c853'}

def verify():
    for p,v in H.items():
        if R.sha(p)!=v: raise RuntimeError('identity failure: '+str(p))

def estimate(remaining,label):
    spent=time.process_time()
    wall=time.monotonic()-R.START
    R.info('projected remaining sec',label,round(remaining,2))
    if (spent+remaining>float(os.environ['CPU_LEFT']) or wall+remaining>float(os.environ['WALL_LEFT'])):
        raise RuntimeError('insufficient remaining budget: '+label)

def quant(x):
    return np.quantile(x,[0,.01,.1,.25,.5,.75,.9,.99,1]) if len(x) else None

def fit(a):
    # Only B0 training-fold truth is used. No evaluation matching occurs here.
    x=a.x[:,25:73]
    with np.load(P/'requests.npz') as src:
        h=src['hidden']
        assert h.shape==(700,100,256) and h.dtype==np.float32
    xh=np.column_stack((x,h.reshape(-1,256)))
    del h
    cfg=a.hist['fit_config']
    assert cfg==dict(learning_rate=.08,max_leaf_nodes=15,min_samples_leaf=100,l2_regularization=1,
                     random_state=31,early_stopping=False,max_iter=80)
    uv=np.empty((len(G),5))
    timings=[]
    for f in range(5):
        test=a.fold==f
        train=~test
        assert not set(a.sid[test])&set(a.sid[train])
        rt=[]
        for j,(feat,mask) in enumerate(((x,train),(xh,train),(x,train&a.e),(xh,train),(x[:,:24],train))):
            tic=time.process_time()
            n=40 if j<3 else 80
            model=(HGC if j<2 else HGR)(**(cfg|dict(max_iter=n,loss='log_loss' if j<2 else 'squared_error')))
            y=a.e if j<2 else a.y
            model.fit(feat[mask],y[mask])
            assert model.n_iter_==n
            uv[test,j]=model.predict_proba(feat[test])[:,1] if j<2 else model.predict(feat[test])
            rt.append([int(mask.sum()),int(test.sum()),n,time.process_time()-tic])
            del model
        timings.append(rt)
        R.info('held-out',f,rt)
        if not f: estimate(4*sum(k[-1] for k in rt)*1.2+85,'25 heads and scoring')
    assert np.isfinite(uv).all()
    pn,ph,q,d,v=uv.T
    a.eprob.update(m=ph,n=pn)
    a.u.update(m=ph*q,n=pn*q,d=d,v=v)
    a.u['P']=(clip(a.u['M'])+clip(a.u['R']))/2
    for k in RED:
        a.s[k]=np.sqrt(a.s['W0']*clip(a.u[k]))
    np.savez(OUT/'locked.npz',stems=a.stems,fold=a.fold,columns=['pT','pTh','Q','direct','witness'],
             heads=uv,arms=RED,utility=np.column_stack([a.u[k] for k in RED]),scores=np.column_stack([a.s[k] for k in RED]))
    a.out.update(fits=timings,fit_config=cfg,locked=R.sha(OUT/'locked.npz'))
    R.info('OOF frozen',a.out['locked'])

def clip(u):return np.clip(u,.001,1)

def inputs(stage):
    verify()
    a=NS(hist=R.read(B1/'B1.json'),out={'stage':stage,'source':os.environ['SRC'],'protocol':'d92aa4a9c9ba708efa704299df4e69b1cf8ed2a6',
       'inputs':{str(k):v for k,v in H.items()},'versions':[platform.python_version(),np.__version__,sklearn_version],
       'classes':R.CLASSES,'metrics':['mAP12',*[f'AP{round(t*100)}' for t in T],'mAP10']})
    with np.load(P/'parents.npz') as p,np.load(P/'requests.npz') as req,np.load(B0/'B0_oof.npz') as z,np.load(B1/'B1_oof.npz') as b:
        a.stems=p['stems'].tolist()
        assert a.stems==list(z['stems'])==list(b['stems'])==list(req['stems']) and len(set(a.stems))==700
        assert list(b['arms'])==list(HIST) and list(z['arms'])==['X','Xh']
        a.fold,a.x,a.e,a.y,a.nof=[z[k] for k in ('fold','X','E','Y','noF')]
        a.cls,a.box,a.dim=[p[k] for k in ('cls','boxes','dims')]
        assert np.array_equal(b['fold'],a.fold) and a.x.shape==(70000,73)
        ep=z['pred']
        a.eprob=dict(N=ep[:,0],M=ep[:,1])
        a.u=dict(zip(FULL[1:],b['utility'].T))
        a.s=dict(zip(FULL,b['scores'].T))
        a.rank0=b['within_class_rank']
        assert np.array_equal(p['confidence'],a.s['W0']) and np.array_equal(a.x[:,22],a.s['W0'].astype('f'))
        q=req['raw_cxcywh'].reshape(-1,4)
        assert np.array_equal(a.x[:,49:],np.c_[np.eye(12)[a.cls],a.box,q,q-a.box].astype('f'))
        assert np.array_equal(a.nof,a.x[:,25]==0) and np.array_equal(a.x[:,13],a.rank0[:,0])
        assert np.array_equal(b['scores'][:,1:],np.sqrt(a.s['W0'][:,None]*clip(b['utility'])))
        for k in ('N','M'):assert np.array_equal(a.u[k],a.eprob[k]*b['Q'])
    a.bins=np.array([G%100<10,a.nof,(a.x[:,26:49:2]<a.x[:,25:49:2]).any(1)],int)
    sg=R.read(R.C.SCENES)['scene_groups']
    a.scene,ids=np.unique([sg[s] for s in a.stems],return_inverse=True)
    a.im=IM
    a.sid=ids[IM]
    assert len(a.scene)==290 and all(len(np.unique(a.fold[a.sid==j]))==1 for j in range(290))
    if stage=='S2':fit(a)
    names,a.gt,dims=R.C.annotation('B')
    assert names==a.stems and np.array_equal(a.dim,[dims[s] for s in names])
    folds,_,draws,masks=R.C.partition(names,a.gt,'B')
    assert np.array_equal(a.fold,np.repeat([folds[s] for s in names],100))
    a.w=np.vstack([np.ones(700,int),draws,*masks.values(),*[ids!=j for j in range(290)]])
    a.counts=np.array([np.bincount([r.category for r in a.gt[s]],minlength=12) for s in names])
    a.gt_n=(a.w@a.counts)
    assert list(a.gt_n[601:606].sum(1))==[1060,1059,1059,1059,1059]
    a.ref={s:[Box(int(a.cls[j]),tuple(map(float,a.box[j])),float(a.s['W0'][j])) for j in range(100*i,100*i+100)] for i,s in enumerate(names)}
    a.multi=[]
    a.tables=R.A.group_data(a)[0]
    a.index={s:i for i,s in enumerate(names)}
    best=np.zeros(len(G))
    for g in a.tables:
        g.ix=100*a.index[g.stem]+np.array([r[0] for r in g.rows])
        best[g.ix]=[x[0][1] if x else 0 for x in g.table]
    assert np.array_equal(a.e,best>=.30)
    a.z=(best[:,None]>=np.array(T)).mean(1)
    a.out.update(groups=dict(zip(BLOCK,a.bins.sum(1))),gt_n=a.gt_n[0],E=int(a.e.sum()),
                 Y0=a.y.mean(),Z=a.z.mean(),competition_penalty=(a.z-a.y).mean(),E1Y0=int((a.e&(a.y==0)).sum()))
    return a

def summary(x):
    return dict(point=x[0],ci95=np.quantile(x[1:601],[.025,.975],axis=0).T,fold=x[601:606],
                delete1=[x[606:].min(axis=0),x[606:].max(axis=0)])

def metrics(x):
    by=x.mean(0)
    return np.c_[by.mean(1),by,x[KEEP].mean((0,2))]

def effect(x):
    gains=x[:,0].mean(1)
    best=np.argsort(-gains,kind='stable')[:2]
    return dict(delta=summary(metrics(x)),class_threshold=x[:,0],class_pp=gains/12,
                drop2=[R.CLASSES[c] for c in best],without2=summary(np.delete(x,best,axis=0).mean((0,2))))

def order(a,s):
    return [ii[np.argsort(-s[ii],kind='stable')] for c in range(12) for ii in [np.flatnonzero(a.cls==c)]]

def calc(a,ids,hit):
    ret=np.empty((12,len(a.w),10))
    for c,ix in enumerate(ids):
        ok=hit[:,ix]>=0
        ret[c]=R.paired(a.w,a.gt_n[:,c],a.im[ix],np.nonzero(ok)[1],np.r_[0,ok.sum(1).cumsum()])
    return ret

def evaluate(a,k):
    s=a.s[k]
    ids=order(a,s)
    rank=np.empty(len(G),int)
    for ix in ids:rank[ix]=np.arange(len(ix))
    hit=np.full((10,len(G)),-1,np.int16)
    local=np.empty(len(G),int)
    for g in a.tables:
        pos=np.argsort(-s[g.ix],kind='stable')
        ix=g.ix[pos]
        local[ix]=np.arange(len(ix))
        if np.array_equal(ix,g.ix):hit[:,ix]=g.base
        elif g.truth:
            tbl=[g.table[j] for j in pos]
            for t,v in enumerate(T):hit[t,ix]=R.A.assign(tbl,v,len(g.truth))
    if k=='W0':assert np.array_equal((hit>=0).mean(0),a.y)
    ap=calc(a,ids,hit)
    if k in FULL:
        h=a.hist['arms'][HIST[FULL.index(k)]]
        assert np.array_equal(rank,a.rank0[:,FULL.index(k)]) and np.array_equal((hit>=0).sum(1),h['events']['TP'])
        err=max(abs(ap[:,0]-h['per_class_AP']).max(),abs(metrics(ap)[601:606]-h['fold_AP']).max())
    else:
        off=score_competition(a.gt,R.rescore(a,s))
        check=np.array([list(off['per_class'][c]['by_iou'].values()) for c in R.CLASSES])*100
        err=abs(ap[:,0]-check).max()
    assert err<1e-8,(k,err)
    R.info('checked',k,metrics(ap)[0,0],err)
    return NS(ids=ids,hit=hit,rank=rank,local=local,ap=ap,err=err,s=s)

# All strict inversions refer to the deterministic total order including the stable tie key.
# Types 0,1 = stable FP,TP. Type 2 = activation/deactivation (not in C,D).
# Channels = C,D,O-,O+,FP-FP inv,TP-TP inv,rematch-related inv.
@njit
def scan(idx,new,types,weights,image):
    n=len(idx)
    tree=np.zeros((3,n+1),np.int64)
    sums=np.zeros(3,np.int64)
    out=np.zeros(7,np.int64)
    byrow=np.zeros((n,2),np.int64)
    for j in range(n):
        row=idx[j]; q=types[row];w=weights[image[row]]
        if w==0:continue
        for r in range(3):
            p=new[row]+1
            rev=sums[r]
            while p>0:
                rev-=tree[r,p]
                p-=p&-p
            if q==2 or r==2:
                out[6]+=w*rev
            elif r==q:
                out[4+r]+=w*rev
            else:
                out[r]+=w*rev
                out[2+r]+=w*sums[r]
                byrow[j,0]=rev
                byrow[j,1]=sums[r]
        p=new[row]+1
        while p<=n:
            tree[q,p]+=w
            p+=p&-p
        sums[q]+=w
    return out,byrow

@njit
def bootstrap(idx,new,types,W,image):
    # Same counts with scene multiplicity products. No pair of copies of one row.
    out=np.zeros((len(W),7),np.int64)
    for j in range(len(W)):
        out[j]=scan(idx,new,types,W[j],image)[0]
    return out

@njit
def stratum(idx,rank,types,tag,nset):
    # One Fenwick tree per level for original-earlier vs original-later group.
    n=len(idx)
    tree=np.zeros((nset,2,n+1),np.int32)
    sums=np.zeros((nset,2),np.int64)
    out=np.zeros((nset,nset,4),np.int64)
    for row in idx:
        q=types[row]
        if q==2:continue
        u=tag[row]; r=1-q
        for v in range(nset):
            p=rank[row]+1
            rev=sums[v,r]
            while p>0:
                rev-=tree[v,r,p]
                p-=p&-p
            out[v,u,r]+=rev
            out[v,u,r+2]+=sums[v,r]
        p=rank[row]+1
        while p<=n:
            tree[u,q,p]+=1
            p+=p&-p
        sums[u,q]+=1
    return out

@njit
def within_image(idx,local,types,image,n_image):
    tree=np.zeros((n_image,2,101),np.int32)
    sums=np.zeros((700,2),np.int64)
    out=np.zeros(4,np.int64)
    for row in idx:
        q=types[row]
        if q==2:continue
        u=image[row];r=1-q;p=local[row]+1
        rev=sums[u,r]
        while p>0:
            rev-=tree[u,r,p];p-=p&-p
        out[r]+=rev
        out[r+2]+=sums[u,r]
        p=local[row]+1
        while p<=100:
            tree[u,q,p]+=1;p+=p&-p
        sums[u,q]+=1
    return out

@njit
def ties(idx,score,other,types,old):
    out=np.zeros(4,np.int64)
    for i in range(len(idx)):
        a=idx[i]
        for j in range(i+1,len(idx)):
            b=idx[j]
            if score[a]!=score[b]:break
            if other[b]<other[a]:
                q=types[a] if old else types[b]
                r=types[b] if old else types[a]
                out[3 if q==2 or r==2 else 2 if r==q else q]+=1
    return out

@njit
def symmetry(idx,new,types,forward):
    # Verify stable per-TP (and FP) opposition prefix identities and their aggregate.
    n=len(idx)
    bit=np.zeros((2,n+1),np.int64)
    before=np.zeros((2,n),np.int64)
    seen=np.zeros(2,np.int64)
    for row in idx:
        if types[row]!=2:before[types[row],new[row]]=1
    for r in range(2):
        z=0
        for j in range(n):
            k=before[r,j];before[r,j]=z;z+=k
    out=np.zeros(2,np.int64)
    for j in range(n-1,-1,-1):
        row=idx[j];q=types[row]
        if q==2:continue
        r=1-q;p=new[row]+1;rev=0
        while p:
            rev+=bit[r,p];p-=p&-p
        assert forward[j,0]-rev==forward[j,1]-before[r,new[row]]
        out[q]+=forward[j,0]-rev
        p=new[row]+1
        while p<=n:bit[q,p]+=1;p+=p&-p
    return out

def paired_count(x):
    cp=x[:,0]-x[:,1]
    y=np.c_[x,cp,x[:,:2]/x[:,2:4]]
    return dict(order=['C','D','O-','O+','FPFP','TPTP','rematch','net','repair','damage'],
                point=y[0],ci95=np.quantile(y[1:],[.025,.975],axis=0).T)

def movement(a,mask,delta):
    out={}
    for name,q in [('up',delta>0),('down',delta<0),('same',delta==0)]:
        b=mask&q
        out[name]=dict(rows=b.sum(),sum=delta[b].sum(),quantiles=quant(delta[b]),images=len(set(a.im[b])),scenes=len(set(a.sid[b])))
    return out

def reversals(a,old,new,bootstrap95=False,strict_only=False):
    sums=np.zeros((10,7),np.int64)
    by=np.zeros((12,10,7),np.int64)
    im=np.zeros((10,4),np.int64)
    fold=np.zeros_like(im)
    tieb=np.zeros((10,2,4),np.int64)
    grp=np.zeros((10,3,2,2,4),np.int64)
    for outi,t in enumerate([9] if strict_only else range(10)):
        stable=(old.hit[t]>=0)==(new.hit[t]>=0)
        ty=np.where(stable,(old.hit[t]>=0).astype(int),2)
        for c,ix in enumerate(old.ids):
            x,byrow=scan(ix,new.rank,ty,a.w[0],a.im)
            by[c,t]=x
            sums[t]+=x
            checks=symmetry(ix,new.rank,ty,byrow)
            assert checks[1]==x[0]-x[1] and checks.sum()==0
            im[t]+=within_image(ix,new.local,ty,a.im,len(a.stems))
            fc=stratum(ix,new.rank,ty,a.fold,5)
            fold[t]+=np.trace(fc,axis1=0,axis2=1)
            tieb[t,0]+=ties(ix,old.s,new.rank,ty,True)
            tieb[t,1]+=ties(new.ids[c],new.s,old.rank,ty,False)
            for k,tag in enumerate(a.bins):
                table=stratum(ix,new.rank,ty,tag,2)
                assert np.array_equal(table.sum((0,1)),x[:4])
                grp[t,k]+=table
    if strict_only:
        sums,by,im,fold,tieb,grp=sums[-1:],by[:,-1:],im[-1:],fold[-1:],tieb[-1:],grp[-1:]
    rates=np.divide(sums[:,:2],sums[:,2:4])
    delta=old.rank-new.rank
    res=dict(counts=sums,rates=rates,net=sums[:,0]-sums[:,1],by_class=by,
             same_image=im,cross_image=sums[:,:4]-im,same_fold=fold,cross_fold=sums[:,:4]-fold,
             ordered_subgroups=grp,tie_reversals=tieb,rank95={k:movement(a,ty==j,delta) for j,k in enumerate(['fp','tp'])})
    if bootstrap95:
        allc=np.zeros((601,7),np.int64)
        for ix in old.ids:allc+=bootstrap(ix,new.rank,ty,a.w[:601],a.im)
        assert np.array_equal(allc[0],sums[-1])
        res['paired95']=paired_count(allc)
    return res

def anchors(a,b):
    # Fields: e, first eligible maximizing index k, flat row, rank, FP ahead, tied maximum.
    out=np.zeros((12,10,101,6))
    out[:,:,:,2]=-1
    for c,idx in enumerate(b.ids):
        g=a.gt_n[0,c]
        if g==0: continue
        sel=np.arange(101)*g//100
        for t in range(10):
            r=np.flatnonzero(b.hit[t,idx]>=0)+1
            n=len(r)
            if n==0:continue
            p=np.arange(1,n+1)/r
            pick=np.empty(n,int)
            tie=np.zeros(n,int)
            for j in range(n-1,-1,-1):
                if j==n-1 or p[j]>=p[pick[j+1]]:
                    pick[j]=j
                    tie[j]=int(j<n-1 and p[j]==p[pick[j+1]])
                else:
                    pick[j]=pick[j+1];tie[j]=tie[j+1]
            k=pick[sel[sel<n]]
            out[c,t,:len(k)]=np.c_[p[k],k+1,idx[r[k]-1],r[k],r[k]-k-1,tie[sel[sel<n]]]
    assert abs(out[:,:,:,0].mean(2)*100-b.ap[:,0]).max()<1e-8
    return out

def envelope(a,old,new):
    v=new.env[...,0]-old.env[...,0]
    p=old.env[...,2].astype(int)
    q=new.env[...,2].astype(int)
    # literal endpoint difference; no sum of pair-wise causal effects
    cells=np.stack([v>0,v<0,v==0,p!=q],axis=-1)
    masses=np.stack([v.clip(0),np.minimum(v,0),v],axis=-1)
    transitions={}
    for name,b in zip(BLOCK,a.bins):
        lab=np.r_[b,2]
        w=3*lab[p]+lab[q]
        transitions[name]=np.array([np.stack([np.bincount(w[:,t].ravel(),weights=z[:,t].ravel(),minlength=9)
            for z in (np.ones_like(v),masses[...,0],masses[...,1],masses[...,2])]).reshape(4,3,3) for t in range(10)])
    return dict(cells=cells.sum((0,2)),class_cells=cells.sum(2),class_sum=masses.sum(2),
               pp=masses.mean((0,2))*100,mean_pp=masses.mean((0,1,2))*100,transitions=transitions)

def count_events(a,o,n):
    ok=o.hit>=0; nk=n.hit>=0
    out=[]
    for t in range(10):
        def claims(b):
            r=np.flatnonzero(b.hit[t]>=0)
            key=(a.im[r]*12+a.cls[r])*10000+b.hit[t,r].astype(int)
            assert len(set(key))==len(r)
            return dict(zip(key,r))
        x,y=claims(o),claims(n)
        out.append([len(y.keys()-x.keys()),len(x.keys()-y.keys()),sum(x[z]!=y[z] for z in x.keys()&y.keys()),
                    (ok[t]&nk[t]&(o.hit[t]!=n.hit[t])).sum(),(nk[t]&~ok[t]).sum(),(ok[t]&~nk[t]).sum()])
    yo,yn=ok.mean(0),nk.mean(0)
    return dict(events=out,Y_old=yo.mean(),Y_new=yn.mean(),abs_Y=np.abs(yo-yn).mean(),Z=a.z.mean(),
                abs_Z_Yold=np.abs(a.z-yo).mean(),abs_Z_Ynew=np.abs(a.z-yn).mean())

def compare(a,old,new,pair=True,boot=False,strict_only=False):
    out=effect(new.ap-old.ap)
    out['events']=count_events(a,old,new)
    out['envelope']=envelope(a,old,new)
    if pair:
        forward=calc(a,new.ids,old.hit)
        backward=calc(a,old.ids,new.hit)
        out.update(sort=summary(metrics(forward-old.ap)),rematch=summary(metrics(new.ap-forward)),
                   reverse_sort=summary(metrics(new.ap-backward)),reverse_rematch=summary(metrics(backward-old.ap)),
                   interaction=summary(metrics(forward-old.ap-new.ap+backward)),pairs=reversals(a,old,new,boot,strict_only))
    return out

def loss(a,stage):
    # All denominators are resampled as image totals. Top10/rest split old W0 row positions.
    d={}
    for k,p in a.eprob.items():
        eps=np.finfo(p.dtype).eps
        d['E_LL_'+k]=-np.log(np.clip(np.where(a.e,p,1-p),eps,1-eps))
        d['E_Brier_'+k]=(p-a.e)**2
    for k,u in a.u.items():
        d['Y_MSE_'+k]=(u-a.y)**2
        d['Y_clipped_MSE_'+k]=(clip(u)-a.y)**2
    pairs=[('N','M')] if stage=='S1' else [('n','m'),('m','M'),('n','N')]
    extra=[('D','M'),('R','M')] if stage=='S1' else [('d','D'),('v','R'),('d','m'),('R','P'),('M','P')]
    for u,v in pairs+extra:
        for stem in ['E_LL_','E_Brier_','Y_MSE_','Y_clipped_MSE_']:
            if stem+u in d and stem+v in d:
                d[stem+u+'-minus-'+v]=d[stem+u]-d[stem+v]
    out={}
    for k,mask in [('all',np.ones(len(G),bool)),('top10',G%100<10),('rest',G%100>=10),('noF',a.nof),
                   ('F',~a.nof),('gap',a.bins[2]==1),('no_gap',a.bins[2]==0)]:
        den=a.w@np.bincount(IM[mask],minlength=700)
        out[k]={'n':int(mask.sum()),'E1':a.e[mask].sum(),'Y_positive':(a.y[mask]>0).sum()}
        for name,v in d.items():
            num=a.w@np.bincount(IM[mask],weights=v[mask],minlength=700)
            assert den.min()>0
            out[k][name]=dict(sum=num[0],**summary(num/den))
    if stage=='S1':
        for g in ('all','top10','noF'):
            for k,p in [('N','X'),('M','Xh')]:
                for score in ('LL','Brier'):
                    prev=R.read(B0/'B0.json')[g][p+'_'+score]
                    assert abs(out[g]['E_'+score+'_'+k]['point']-prev['point'])<1e-9
    return out

def crossing(a,o,n):
    # Only opposite, stable labels. Endpoint crossings, never scores at alternative doses.
    v0=a.s['W0']*clip(a.u['R'])
    v1=a.s['W0']*clip(a.u['M'])
    flags=(o.hit[9]>=0)
    stable=flags==(n.hit[9]>=0)
    ans={}
    for kind,old_tp in [('repair',False),('damage',True)]:
        old_tie=new_tie=mid_tie=no_cross=same_order=0
        qs=[]
        for idx in o.ids:
            other=idx[stable[idx]&~flags[idx]]
            for row in idx[stable[idx]&flags[idx]]:
                x,y=(row,other) if old_tp else (other,row)
                inv=(o.rank[x]<o.rank[y])&(n.rank[x]>n.rank[y])
                m=(v0[x]-v0[y])[inv];d=(v1[y]-v1[x])[inv]
                if not len(m):continue
                legal=(m>0)&(d>0)
                old_tie+=(o.s[x]==o.s[y])[inv].sum()
                new_tie+=(n.s[x]==n.s[y])[inv].sum()
                mid_tie+=(m==d).sum()
                no_cross+=(~legal).sum()
                if legal.any():qs.append(np.c_[m[legal],d[legal],m[legal]/(m[legal]+d[legal])])
        mat=np.vstack(qs) if qs else np.empty((0,3))
        ans[kind]=dict(strict=len(mat),old_tie=old_tie,new_tie=new_tie,critical_half_tie=mid_tie,
                       no_strict_cross=no_cross,m=quant(mat[:,0]),d=quant(mat[:,1]),fraction=quant(mat[:,2]),
                       deciles=np.histogram(mat[:,2],bins=np.linspace(0,1,11))[0])
    c=clip(a.u['R']);u=clip(a.u['M'])
    ans.update(ratio_u_over_c=quant(u/c),clip_stats={k:dict(low=np.mean(x<.001),high=np.mean(x>1),
            raw=quant(x),clipped=quant(clip(x))) for k,x in a.u.items() if k in ('R','M')},
            same_order=bool(np.array_equal(o.rank,n.rank)))
    return ans

def persist(a,arms):
    # ids encoded by stem index * 100 + W0 position, zero-based, no production data.
    doc=dict(stems=a.stems,cls=a.cls,parent=G%100,fold=a.fold,sid=a.sid,scene=a.scene,Z=a.z)
    for k,b in arms.items():
        for name in ('hit','rank','local','ap','env','s'):
            doc[k+'_'+name]=getattr(b,name)
    np.savez_compressed(OUT/'ledger.npz',**doc)
    a.out['ledger']=R.sha(OUT/'ledger.npz')

def replay(a):
    p=Path(sys.argv[2])
    receipt=R.read(p/'result.json')
    assert receipt['stage']=='S1' and receipt['ledger']==R.sha(p/'ledger.npz')
    arms={}
    with np.load(p/'ledger.npz') as z:
        assert np.array_equal(z['stems'],a.stems) and np.array_equal(z['cls'],a.cls)
        for k in FULL:
            b=NS(**{name:z[k+'_'+name] for name in ('hit','rank','local','ap','env','s')})
            assert np.array_equal(b.s,a.s[k])
            b.ids=order(a,b.s)
            arms[k]=b
    a.out['reused_s1']=str(p)
    return arms

def run():
    stage=sys.argv[1]
    assert stage in ('S1','S2') and __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    a=inputs(stage)
    arms={} if stage=='S1' else replay(a)
    a.out['arms']={}
    for i,k in enumerate(FULL if stage=='S1' else RED):
        tic=time.process_time()
        b=arms[k]=evaluate(a,k)
        b.env=anchors(a,b)
        a.out['arms'][k]=dict(AP=summary(metrics(b.ap)),parity_max_pp=b.err,per_class=b.ap[:,0],TP=(b.hit>=0).sum(1))
        if i==0:
            estimate(4*(time.process_time()-tic)*1.2+90,'first complete AP draw batch')
    assert all((arms[k].hit[9]>=0).sum()==377 for k in ('R','M','W0'))
    if stage=='S1':
        z=summary(metrics(arms['R'].ap-arms['M'].ap))
        old=a.hist['contrasts']['R22-R minus split-h']['delta']
        assert max(abs(z[k]-old[k]).max() for k in ('point','ci95','fold'))<1e-8
    persist(a,{k:arms[k] for k in (FULL if stage=='S1' else RED)})
    a.out['loss']=loss(a,stage)
    contrasts={}
    comparisons=[('W0','R'),('W0','M'),('R','M'),('N','M'),('D','M')] if stage=='S1' else [
        ('m','M'),('n','N'),('d','D'),('v','R'),('R','P'),('M','P')]
    for o,n in comparisons:
        tic=time.process_time()
        contrasts[o+'_to_'+n]=compare(a,arms[o],arms[n],not (stage=='S1' and o in ('N','D')),o=='R' and n=='M')
        R.info('comparison',o,n,contrasts[o+'_to_'+n]['delta']['point'][0])
        if o=='W0' and n=='R':estimate(3*(time.process_time()-tic)+25,'remaining paired rows')
    a.out['compare']=contrasts
    if stage=='S2':
        a.out['crossing']=crossing(a,arms['R'],arms['M'])
        a.out['formula_R_to_M']='S1.compare.R_to_M'
        a.out['conditional']={}
        for k in ('N','D'):
            h=arms['M'].ap-arms[k].ap
            r=arms['m'].ap-arms[k.lower()].ap
            a.out['conditional'][k]=dict(full=effect(h),reduced=effect(r),full_minus_reduced=effect(h-r))
        x=metrics(arms['M'].ap-arms['m'].ap)[:,0]
        lo,hi=np.quantile(x[1:601],[.0125,.9875])
        a.out['L']=dict(point=x[0],ci975=[lo,hi],positive=lo>0,at_least_delta=lo>=.10,
            weakens_delta=hi<.10,opposes=hi<=0,group_review=bool(lo>0 and x[0]>=.10))
    a.out.update(cpu_s=time.process_time(),maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    R.compact(OUT/'result.json',a.out)
    R.info('complete',stage)

if __name__=='__main__':run()

