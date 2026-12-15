"""Frozen Kiro R22. Domain B only. Run from project root on TX via run.sh."""
import sys, time, resource, os, json, math, gc
from pathlib import Path
from dataclasses import replace
from collections import Counter,defaultdict
import numpy as np
from numba import njit
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
ROOT=Path.cwd()
JOB=ROOT/'runs/research/r22-kiro-20261215'
M1=ROOT/'runs/research/kiro-round13-m1-20261213a/research/kiro/memory'
sys.path.insert(0,str(ROOT/'runs/research/r21-a0-20261215'))
import a0 as A
import clusters as C
from a0 import T, CLASSES, iou, read, sha, write
from e05_competition_eval import Box
GRID=[.50,.52,.55,.58,.62,.70,.80,.90,1.]
K=12
START=time.monotonic()
def info(*a):print(*a,'cpu',round(time.process_time(),2),'wall',round(time.monotonic()-START,2),flush=True)

def compact(p,obj):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False,separators=(',',':'),default=lambda a:a.tolist())+'\n')
    tmp.replace(p)

@njit
def paired(w,gt,images,positives,offset):
    # Presorted Prepared flags. A repeated row contributes the same TP bit per copy.
    out=np.zeros((len(w),10))
    ranks=np.empty(len(images),np.int32)
    prec=np.empty(int(gt.max())+1)
    for k in range(len(w)):
        n=gt[k]
        if not n:continue
        rank=0
        for i,im in enumerate(images):
            ranks[i]=rank
            rank+=w[k,im]
        for t in range(10):
            m=0
            for j in range(offset[t],offset[t+1]):
                i=positives[j]
                for z in range(w[k,images[i]]):
                    m+=1
                    prec[m-1]=m/(ranks[i]+z+1.)
            prev=0.
            for j in range(m-1,-1,-1):
                prev=max(prev,prec[j])
                prec[j]=prev
            v=0.
            for p in range(101):
                j=(p*n)//100
                if j<m:v+=prec[j]
            out[k,t]=100*v/101
    return out

def describe(v,scenes):
    # First row actual, 600 bootstraps, five folds and scene deletes in that order.
    v=np.asarray(v)
    idx=v[606:,0]
    return dict(point=v[0],ci95=np.quantile(v[1:601],[.025,.975],axis=0).T,
           fold=v[601:606],delete1=[(scenes[f(idx)],idx[f(idx)]) for f in (np.argmin,np.argmax)])

def measure(d,pred):
    prep=A.Prepared(pred,d.gt,d.stems)
    official=C.point(d.gt,pred)
    aps=np.zeros((len(d.W),10))
    hit=np.zeros((K,10),dtype=int)
    for c in range(K):
        order=np.argsort(-prep.conf[c],kind='stable')
        mask=np.asarray(prep.flag[c])[:,order]
        hit[c]=mask.sum(1)
        ids=np.nonzero(mask)[1]
        aps+=paired(d.W,d.W@prep.gt[:,c],prep.img[c][order],ids,np.r_[0,hit[c].cumsum()])/K
    ap=np.c_[aps.mean(1),aps]
    assert abs(official-ap[0]).max()<1e-8,(official,ap[0])
    return ap,hit

def hitdiff(d,hit):
    by=(hit-d.hit)*100/d.nc[:,None]
    return np.r_[by.mean(),by.mean(0)]

def initialize():
    d=A.Domain("B")
    assert (len(d.rows),len(d.train))==(70000,4328)
    d.scene=sorted(set(d.groups.values()))
    si=np.array([d.groups[s] for s in d.stems])
    d.W=np.vstack([np.ones(700,int),d.draws,*d.masks.values(),*[si!=s for s in d.scene]])
    assert d.W.shape==(896,700)
    d.nc=np.bincount([b.category for ss in d.gt.values() for b in ss],minlength=K)
    d.index={s:i for i,s in enumerate(d.stems)}
    d.im=np.array([d.index[c.stem] for c in d.rows])
    d.fo=np.array([d.fold[c.stem] for c in d.rows])
    d.cls=np.array([c.ref.category for c in d.rows])
    d.s=np.array([c.ref.confidence for c in d.rows])
    d.q=np.array([iou(c.ref.xyxy,c.gt) if c.gt is not None else 0. for c in d.rows])
    d.m=d.q>=.5
    d.wh=np.array([c.ref.xywh[2:] for c in d.rows])
    d.paths={Path(r['file_name']).stem:C.RGB/r['file_name'] for r in read(C.B)['images']}
    shape={Path(r['file_name']).stem:[r['width'],r['height']] for r in read(C.B)['images']}
    d.dim=np.array([shape[s] for s in d.stems])
    size=(d.dim[d.im]*d.wh).prod(1)
    tert=lambda x:np.searchsorted(np.quantile(x,[1/3,2/3]),x)
    d.size=tert(size)
    d.strat=(d.cls*9+d.size*3+tert(d.s))[d.m]
    d.rank=np.empty(len(d.rows),int); d.orders=[]
    for c in range(K):
        ids=np.flatnonzero(d.cls==c)
        ids=ids[np.argsort(-d.s[ids],kind='stable')]
        d.rank[ids]=np.arange(len(ids))
        d.orders.append(ids)
    d.ref_ap,d.hit=measure(d,d.ref)
    err=abs(d.ref_ap[1:601]-np.load(A.R20_REF[0])['draws']).max()
    assert err<1e-8 and d.nc.sum()==5296
    info("W0 scene bootstrap parity",err)
    return d

def granks(d,actions):
    return np.array([d.index[g.stem]*100+a.row for a in actions for g in [d.ag[a.group]]])

def sign_accuracy(x,y):
    return float(np.mean((x*y>0)+.5*(x==0)))

def summary1(v):
    return dict(estimate=v[0],ci95=np.nanquantile(v[1:601],[.025,.975]),se=np.nanstd(v[1:601],ddof=1),
           fold=v[601:606],delete1=[np.nanmin(v[606:]),np.nanmax(v[606:])])

def dose(d,groups,actions,ids,menu):
    # Frozen R21 regression. Restrict the background Fold to its held-out partition for y_test.
    from types import SimpleNamespace
    xx=np.array([a.x for a in actions])
    counts=Counter((a.group,a.row) for a in actions)
    weight=np.array([1/counts[a.group,a.row] for a in actions])
    z=np.empty(len(actions)); yy=z.copy(); nc=z.copy(); chosen={}
    for f in range(5):
        tr=A.Fold(d,groups,f)
        te=A.Fold(SimpleNamespace(stems=[s for s in d.stems if d.fold[s]==f],gt=d.gt,ref=d.ref),groups)
        fit=np.flatnonzero(d.fo[menu]!=f)
        held=np.flatnonzero(d.fo[menu]==f)
        target=A.SCALE*np.array([tr.label(groups,actions[j])[0] for j in fit]).sum(1)
        z[held]=A.predict(xx[held],A.train(xx[fit],target,weight[fit]))
        yy[held]=A.SCALE*np.array([te.label(groups,actions[j])[0] for j in held]).sum(1)
        nc[held]=[te.n[groups[actions[j].group].cat] for j in held]
        chosen.update(A.select([j for j in ids if d.fold[groups[j].stem]==f],z,ids,actions))
    actual=C.point(d.gt,A.geometry(d,groups,actions,chosen))
    assert len(chosen)==6512 and abs(actual[0]-43.26051186171083)<1e-8
    top=np.array([a[z[a].argmax()] for a in ids.values()])
    assert len(top)==7164
    def curve(k,truth):
        out=[]
        for pct in [1,2,5,10,20,50,100]:
            a=k[:math.ceil(len(k)*pct/100)]
            w=d.W[:,d.im[menu[a]]]
            obs=w@truth[a]
            means=np.divide(obs,w.sum(1),out=np.full(len(w),np.nan),where=w.sum(1)>0)
            v=summary1(means)
            v['fold']=[x if np.isfinite(x) else None for x in v['fold']]
            out.append(dict(pct=pct,n=len(a),nonzero=int((np.abs(truth[a])>1e-15).sum()),
                            mean=v,total=summary1(obs),valid=int(np.isfinite(means[1:601]).sum())))
        lo,hi=out[2]['mean']['ci95']
        verdict=dict(flat=bool(lo<=0<=hi and all(x['mean']['estimate']<=out[-1]['mean']['estimate']+x['mean']['se'] for x in out)),
                     positive_head=bool(lo>0))
        return dict(points=out,**verdict)
    def rho(ax):
        nz=ax[np.abs(yy[ax])>1e-15]
        return dict(n=len(nz),rho=float(spearmanr(z[nz],yy[nz]).statistic) if len(nz)>1 else None)
    order=top[np.argsort(-z[top],kind='stable')]
    nz=d.ug!=0
    # Macro-AP effects are proportional to 1/N_c. Remove that scale by multiplying by held N_c.
    raw=curve(order,yy)
    out=dict(raw=raw,normalized=curve(order,yy*nc),by_class={name:rho(top[d.cls[menu[top]]==c]) for c,name in enumerate(CLASSES)},
             pooled=rho(top),A0_ap=actual,edit=len(chosen),alpha=sign_accuracy(z[nz],d.ug[nz]),nz=int(nz.sum()))
    compact(JOB/'dose.json',out)
    return out

def whole(d):
    groups,multi=A.group_data(d)
    actions,ids,_,_,check=A.make_actions(d,groups,multi)
    d.ag=groups
    assert len(actions)==85258 and not any(check.values())
    d.menu=granks(d,actions)
    d.boxes=[a.box for a in actions]
    d.gid=np.array([a.group for a in actions])
    d.ug=np.array([sum(iou(a.box.xyxy,d.rows[i].gt)>=t for t in T)-sum(d.q[i]>=t for t in T) if d.m[i] else 0.
                  for a,i in zip(actions,d.menu)],float)
    d.gs=np.r_[0,np.flatnonzero(np.diff(d.gid))+1]
    d.ge=np.diff(np.r_[d.gs,len(actions)])
    d.topid=np.arange(len(actions))
    if (JOB/'dose.json').is_file(): out=read(JOB/'dose.json')
    else:out=dose(d,groups,actions,ids,d.menu)
    del d.ag
    info('E0-b done')
    return out

def prep_edges(d):
    d.ma=np.array([d.index[c.stem]*100+c.row for c in d.multi])
    lens=np.array([len(c.a) for c in d.multi])
    d.ec=np.vstack([c.a[:,4:] for c in d.multi])
    d.erow=np.repeat(np.arange(len(d.ma)),lens)
    d.es=np.r_[0,np.cumsum(lens)[:-1]]
    true=np.array([c.gt if c.gt is not None else [0]*4 for c in d.multi])
    d.ue=-np.abs(d.ec-true[d.erow])/np.tile(d.wh[d.ma[d.erow]],2)
    d.ue[~d.m[d.ma[d.erow]]]=0.
    i,j=np.triu_indices(int(lens.max()),1)
    v,k=np.where(lens[:,None]>j)
    left,right=d.es[v]+i[k],d.es[v]+j[k]
    delta=d.ue[left]-d.ue[right]
    a,b=np.nonzero(delta)
    d.pa,d.pb,d.pe=left[a],right[a],b
    d.sign=delta[a,b]

def assign_g(d,sig,threshold):
    # First maximum per group, then A0's strict positive and unique maximum test.
    best=np.maximum.reduceat(sig,d.gs)
    ok=sig==best.repeat(d.ge)
    which=np.minimum.reduceat(np.where(ok,d.topid,len(sig)),d.gs)
    active=(best>threshold)&(np.add.reduceat(ok,d.gs)==1)
    out={s:b.copy() for s,b in d.ref.items()}
    for j in which[active]:
        c=d.rows[d.menu[j]];out[c.stem][c.row]=d.boxes[j]
    return out,int(active.sum()),0

def assign_e(d,sig):
    a=sig==np.maximum.reduceat(sig,d.es,axis=0)[d.erow]
    idx=np.minimum.reduceat(np.where(a,np.arange(len(sig))[:,None],len(sig)),d.es,axis=0)
    z=d.ec[idx,np.arange(4)]
    bad=(z[:,2:]<=z[:,:2]).any(1)
    for j in np.flatnonzero(bad):z[j]=d.multi[j].ref.xyxy
    return d.predictions(z),int(len(z)-bad.sum()),int(bad.sum())

def rescore(d,score):
    return {s:[Box(r.category,r.xywh,float(v)) for r,v in zip(boxes,score[100*i:100*i+100])]
            for i,(s,boxes) in enumerate(d.ref.items())}

def assign_r(d,sig,inside,anchor):
    if inside:
        # Integer order scores realize exact slot permutations even if old scores tie.
        new=np.empty(len(d.rows))
        for order in d.orders:
            keep=order[d.m[order]]
            by=np.lexsort((-sig[keep],d.rank[keep]//20))
            changed=order.copy()
            changed[d.rank[keep]]=keep[by]
            new[changed]=np.arange(len(order),0,-1)/len(order)
    else:
        new=(sig.argsort().argsort()+1)/len(sig) if anchor else d.s*np.sqrt(np.clip(sig,.01,1))
    flips=sum(int((np.argsort(-new[order],kind='stable')!=np.arange(len(order))).sum()) for order in d.orders)
    return rescore(d,new),flips,0


def auc_pairs(d):
    d.ai={}
    y=d.q[d.m]
    for t in (.90,.95):
        pos=[];neg=[]
        for k in np.unique(d.strat):
            same=d.strat==k
            a=np.flatnonzero(same&(y>=t)); b=np.flatnonzero(same&(y<t))
            if len(a)*len(b)>0:
                pos.append(np.repeat(a,len(b)));neg.append(np.tile(b,len(a)))
        d.ai[t]=np.concatenate(pos),np.concatenate(neg)

def auc(d,p):
    v=[]
    for a,b in d.ai.values():
        delta=p[a]-p[b]
        v.append(float(np.mean((delta>0)+.5*(delta==0))))
    return v

def w_auc(d,p,t):
    # C-3R within-stratum pair weights including half-credit ties.
    W=d.W;ii=d.im[d.m];y=(d.q[d.m]>=t).astype(int)
    num=np.zeros(len(W));den=num.copy()
    for c in np.unique(d.strat):
        k=np.flatnonzero(d.strat==c)
        if y[k].min()==y[k].max():continue
        k=k[np.argsort(p[k])]
        a=np.r_[0,np.flatnonzero(np.diff(p[k]))+1]
        w=W[:,ii[k]]
        pos=np.add.reduceat(w*y[k],a,axis=1)
        neg=np.add.reduceat(w*(1-y[k]),a,axis=1)
        num+=(pos*(neg.cumsum(1)-.5*neg)).sum(1)
        den+=pos.sum(1)*neg.sum(1)
    return np.divide(num,den,out=np.full(len(W),np.nan),where=den>0)

def solve(f,goal,cap=1e4):
    # Common random numbers; comparisons have monotone crossing times.
    if goal==1:return 0.
    lo,hi=0.,cap
    for _ in range(42):
        m=(lo+hi)/2
        if f(m)>goal:lo=m
        else:hi=m
    return (lo+hi)/2

def synthetic(d,mode,noise,seed,alpha):
    rng=np.random.default_rng(seed)
    g=mode=='G'; r=mode=='R'
    u=(d.ug if g else d.q if r else d.ue).copy()
    details={}
    if r:
        donors=u[d.m];n=int((~d.m).sum());m=math.ceil(n/len(donors))
        tickets=rng.permutation(len(donors)*m)[:n]%len(donors)
        u[~d.m]=donors[tickets]
        details.update(donors=len(donors),copies=m,unused=len(donors)*m-n,assigned=n,
                       multiplicities=np.bincount(np.bincount(tickets,minlength=len(donors)),minlength=m+1))
        metric=lambda z:np.mean(auc(d,z[d.m]))
    elif g:
        mask=u!=0
        metric=lambda z:sign_accuracy(z[mask],u[mask])
    else:metric=lambda z:sign_accuracy(z[d.pa,d.pe]-z[d.pb,d.pe],d.sign)
    if noise=='Gauss':
        white=rng.standard_normal(u.shape)
        if alpha==.5:
            z=white;threshold=1.;level='inf'
        else:
            level=solve(lambda t: metric(u+t*white),alpha)
            z=u+level*white;threshold=level
    else:
        uniform=rng.random(u.shape)
        f=lambda t:np.where(uniform<t,-u,u)
        level=.5 if alpha==.5 else solve(lambda t:metric(f(t)),alpha,1.)
        z=f(level);threshold=level
    details.update(achieved=float(metric(z)),level=level,seed=seed)
    if r: details['auc90_95']=auc(d,z[d.m])
    return z,threshold,details

def curve_point(d,channel,noise,alpha):
    tags=dict(G=['G','G-abs'],E=['E'],R=['R-in','R-all'])[channel]
    saved={name:[] for name in tags}
    for seed in range(3):
        z,cut,extra=synthetic(d,channel,noise,seed,alpha)
        prev=None
        for name in tags:
            if channel=='G':pred,n,bad=assign_g(d,z,cut if name=='G-abs' else 0)
            elif channel=='E':pred,n,bad=assign_e(d,z)
            else:pred,n,bad=assign_r(d,z,name=='R-in',alpha==.5)
            # In sign-flip G every positive utility is >=1, so both policies coincide.
            if prev is not None and channel=='G' and n==prev[0]:
                ap,hit=prev[1:]
            else:
                ap,hit=measure(d,pred)
            prev=(n,ap,hit)
            saved[name].append((ap-d.ref_ap,hitdiff(d,hit),dict(**extra,edits=n,fallback=bad,
                                 delta_pp=ap[0]-d.ref_ap[0],net_class_equal_hit_pp=hitdiff(d,hit))))
    out={}
    for name,items in saved.items():
        v,h,detail=zip(*items)
        v=np.array(v)
        out[name+'_'+noise]=dict(target=alpha,achieved=np.mean([j['achieved'] for j in detail]),
                delta_pp=describe(v.mean(0),d.scene),seed_range_pp=np.ptp(v[:,0],axis=0),
                net_class_equal_hit_pp=np.mean(h,0),mean_edits=np.mean([j['edits'] for j in detail]),seeds=detail)
    return out

def curves(d):
    allc=defaultdict(list)
    for ch,noise in [('R','Gauss'),('G','Gauss'),('E','Gauss'),('G','Flip'),('E','Flip')]:
        for a in GRID:
            p=JOB/f'{ch}-{noise}-{a:.2f}.json'
            if not p.exists():compact(p,curve_point(d,ch,noise,a))
            for k,v in read(p).items():allc[k].append(v)
            info('E0-a',ch,noise,a)
    return allc

def crossing(x,y,target):
    for i,p in enumerate(y):
        if p>=target:return x[0] if not i else x[i-1]+(x[i]-x[i-1])*(target-y[i-1])/(p-y[i-1])
    return None

def summarize(curves):
    out={}
    for name,v in curves.items():
        x=np.array([j['achieved'] for j in v])
        y=np.array([j['delta_pp']['point'][0] for j in v])
        out[name]=dict(required_010=crossing(x,y,.10),required_030=crossing(x,y,.30),
                         nonmonotone=bool(np.any(np.diff(y)<0)),per_005=np.diff(y)/np.diff(x)*.05,
                         slope_005=np.polyfit(x,y,1)[0]*.05)
    return out

def features(d, kind='B', *, raw_path=None, edge_path=None):
    import torch
    torch.set_num_threads(1)
    p=edge_path or A.R20/'D'/f'{kind}-edge.pt'
    edge=torch.load(p,map_location='cpu',weights_only=True)
    raw=C.load(raw_path or A.R20/'D'/f'{kind}.json.gz')
    raw=C.E.unpack(raw.get('rows',raw))
    out=[];joined=0;k=0
    for s,rows in d.ref.items():
        assert len(raw[s])==len(edge[s])
        lookup={}
        for idx,b in enumerate(raw[s]):
            if b.confidence>=.001:
                key=(b.category,b.confidence,*np.clip(b.xyxy,0.,1.))
                lookup.setdefault(key,idx)
        for i,b in enumerate(rows):
            assert (d.rows[k].stem,d.rows[k].row,d.rows[k].ref)==(s,i,b)
            c=d.rows[k].a
            fam=c[:,3].astype(int);native=c[:,1]/c[:,2]
            f=np.array([max(native[fam==h],default=0.) for h in range(3)])
            w=c[:,4:]
            pairs=[iou(a,b) for m,a in enumerate(w) for b in w[:m]] or [0.]
            x=np.zeros(8)
            if f[2]:
                l=np.flatnonzero(fam==2)[0]
                key=(int(c[l,0]),native[l],*w[l])
                x=edge[s][lookup[key]].numpy()
                joined+=1
            out.append([len(c),*(f>0),*f,min(pairs),sum(pairs)/len(pairs),*(w.std(0)/np.tile(d.wh[k],2)),
                        d.rank[k],*x,d.s[k],*np.log(d.wh[k])])
            k+=1
    X=np.array(out,dtype=float)
    assert np.isfinite(X).all()
    return X,dict(joined=joined,raw_sha=sha(p),columns=X.shape[1])

def amplitude(d):
    X,status=features(d)
    np.save(JOB/'features.npy',X)
    out={'features':status}
    kw=dict(max_iter=200,learning_rate=.05,max_leaf_nodes=15,early_stopping=False,random_state=0)
    Y=d.q[d.m];fo=d.fo[d.m]
    vals={}
    for name,x in [('full',X[d.m]),('context',X[d.m,-3:])]:
        curves=[]
        for t in (.90,.95):
            p=np.zeros(len(Y))
            for f in range(5):
                m=(fo==f)
                p[m]=HistGradientBoostingClassifier(**kw).fit(x[~m],Y[~m]>=t).predict_proba(x[m])[:,1]
            curves.append(w_auc(d,p,t))
        vals[name]=np.array(curves)
    vals['increment']=vals['full']-vals['context']
    for name,v in vals.items():
        out[name]={k:summary1(m) for k,m in zip(('90','95','mean'),[*v,v.mean(0)])}
    compact(JOB/'amplitude.json',out)
    info('E0-d done')
    return out


def adjacent(d):
    # Exact R4 thumbnails, then M1 translation and local NCC. No query outside B.
    import cv2
    from functools import lru_cache
    cv2.setNumThreads(1)
    sys.path.insert(0,str(M1))
    import memory as M
    cfg=M.config()
    sig={};seq=defaultdict(list)
    for s in sorted(d.stems):
        gray=cv2.imread(str(d.paths[s]),cv2.IMREAD_REDUCED_GRAYSCALE_8)
        t=cv2.resize(gray,(32,18),interpolation=cv2.INTER_AREA).astype(np.float32)
        l=cv2.dct(t)[:8,:8].ravel()[1:]
        sig[s]=(t,l>np.median(l),t[:,1:]>t[:,:-1])
        seq[(d.groups[s],*d.dim[d.index[s]])].append(s)
    @lru_cache(6)
    def full(s):return M.load_gray(d.paths[s])
    pairs=[];m=0;links={}
    def root(a):
        while a!=links.setdefault(a,a):a=links[a]
        return a
    for ss in seq.values():
        for q,n in zip(ss,ss[1:]):
            t,p,h=sig[q];u,r,j=sig[n]
            if (p!=r).sum()>6 or (h!=j).mean()>.16 or abs(t-u).mean()>14:continue
            m+=1
            W,H=d.dim[d.index[q]]
            shift=M.translation(full(q),full(n),2 if W>=1280 else 1)[:2]
            scale=np.array([W,H,W,H])
            off=np.tile(shift,2)
            options=[]
            for b,g in enumerate(d.gt[n]):
                box=np.clip(scale*g.xyxy+off,0,scale)
                ncc=M.local_ncc(full(q),full(n),box,shift,cfg['verification'])
                if ncc is None or ncc<.9:continue
                for a,f in enumerate(d.gt[q]):
                    if f.category!=g.category:continue
                    ov=iou(f.xyxy,box/scale)
                    if ov>=.75:options.append((ov,ncc,a,b))
            left=set();right=set()
            for ov,ncc,a,b in sorted(options,reverse=True):
                if a in left or b in right:continue
                left.add(a);right.add(b)
                i=(q,a);j=(n,b)
                links[root(j)]=root(i)
                pairs.append((i,j,off/scale,ov,ncc))
    full.cache_clear()
    # Prevent adjacent links from turning 1 stationary object into n independent targets.
    select={}
    for p in pairs:
        k=root(p[0])
        if k not in select or select[k][-1]<p[-1]:select[k]=p
    return m,pairs,list(select.values())

def repeats(d):
    m,pairs,items=adjacent(d)
    counts=Counter(CLASSES[d.gt[s][i].category] for (s,i),*_ in items)
    out=dict(r4_image_pairs=m,links=len(pairs),targets=len(items),classes=dict(counts),
         scenes=len({d.groups[i[0]] for i,*_ in items}),supported=len(items)>=150 and len(counts)>=5)
    if out['supported']:
        from r22_calcs import simulate
        by={(c.stem,c.ref.category,c.gt):c for c in d.train}
        obs=[];err=[];offset=[];o=[];hits=[]
        for (s,i),(n,j),ds,ov,_ in items:
            a,b=d.gt[s][i],d.gt[n][j]
            g,h=np.array(a.xyxy),np.array(b.xyxy)
            scale=np.tile((g[2:]-g[:2]+h[2:]-h[:2])/2,2)
            obs.append((a.category,ov,*(g-h-ds)/scale))
            for frame,box,p,q in [(s,a,g,h+ds),(n,b,h,g-ds)]:
                c=by.get((frame,a.category,box.xyxy))
                if c is None:continue
                mem=c.a[:,4:]; boxes=np.vstack((mem,c.ref.xyxy))
                k=mem.shape[0]
                e=(mem-p)/np.tile(p[2:]-p[:2],2)
                err.append(np.mean(e**2,axis=0))
                offset.append((e.sum(0)**2-(e**2).sum(0))/(k*(k-1)))
                oracle=[boxes[np.argmax([iou(v,z) for v in boxes])] for z in (p,q)]
                edges=[mem[abs(mem-z).argmin(0),np.arange(4)] for z in (p,q)]
                hits.append(np.array([iou(box,p) for box in [boxes[-1],*oracle,*edges]])[:,None]>=T)
                o.append(a.category)
        a=np.array(obs)
        sn2=np.mean(a[:,2:]**2,axis=0)/2
        se2=np.mean(err)-sn2.mean()
        common=np.mean(offset)-sn2.mean()
        rho=common/se2 if se2>0 else np.nan
        out.update(matched_directed=len(o),sn_rms=np.sqrt(sn2),se2=se2,common=common)
        if 0<=rho<=1:
            mod=simulate(float(np.sqrt(se2)),float(np.sqrt(sn2.mean())),rho,n=20000)
            out.update(model=mod)
        else:out['model']='variance components incompatible; G_T unidentified'
        out['classes_and_total']={}
        for c in [-1,*sorted(set(a[:,0].astype(int)))]:
            subset=a if c<0 else a[a[:,0]==c]
            sel=np.ones(len(o),bool) if c<0 else np.array(o)==c
            rec=dict(n=len(subset),matched_directed=int(sel.sum()),
                     IoU_quantiles=np.quantile(subset[:,1],[0,.25,.50,.75,1]),
                     edge_sigma=np.sqrt(np.mean(subset[:,2:]**2,0)/2))
            if sel.any():
                vals=np.mean(np.array(hits)[sel],0)
                for name,go,gp in [('box',vals[1]-vals[0],vals[2]-vals[0]),('edge',vals[3]-vals[0],vals[4]-vals[0])]:
                    rec[name]=dict(GO=go,GP=gp,ratio=gp.sum()/go.sum() if go.sum()>1e-10 else None)
            out['classes_and_total'][CLASSES[c] if c>=0 else 'total']=rec
    else:out['verdict']='insufficient_support'
    compact(JOB/'repeats.json',out)
    info('E0-c done')
    return out

def run():
    d=initialize()
    auc_pairs(d)
    t0=time.process_time()
    sig,_,_=synthetic(d,'R','Gauss',0,.70)
    pred,_,_=assign_r(d,sig,False,False)
    measure(d,pred)
    dt=time.process_time()-t0
    del pred
    cpu=time.process_time();wall=time.monotonic()-START
    # Full rescore timing, 216 channel×dose×seed×policy upper bound plus non-curve work.
    remaining=1.2*(216*(dt+.25)+300)
    admitted=cpu+remaining<float(os.environ['R22_CPU']) and wall<360 and wall+remaining*max(1,wall/cpu)<float(os.environ['R22_WALL'])
    compact(JOB/'admission.json',dict(core_s=cpu,wall_s=wall,probe_s=dt,projected_remaining_s=remaining,
           admitted=admitted,identity=d.info,W0_ap=d.ref_ap[0],W0_matched=int(d.m.sum()),
           gt=d.nc,matched_by_class=d.hit[:,0],rows_by_class=np.bincount(d.cls),
           auc_pairs={k:len(a) for k,(a,b) in d.ai.items()}))
    info('ADMIT',admitted,'projected remaining CPU seconds',remaining)
    if not admitted:raise SystemExit(77)
    rep=read(JOB/'repeats.json') if (JOB/'repeats.json').exists() else repeats(d)
    dose_out=whole(d)
    gc.collect()
    prep_edges(d)
    amplitude_out=read(JOB/'amplitude.json') if (JOB/'amplitude.json').exists() else amplitude(d)
    allc=curves(d)
    summary=summarize(allc)
    r=allc['R-all_Gauss']
    def project(v):
        return float(np.interp(v,[z['achieved'] for z in r],[z['delta_pp']['point'][0] for z in r]))
    est={key:project(value['estimate']) for key,value in amplitude_out['full'].items()}
    best=max(.523,dose_out['alpha'])
    high={name:bool(rec['required_010'] is not None and rec['required_010']>=best+.03)
            for name,rec in summary.items() if name[0] in ('E','G') and not name.startswith('G-abs')}
    gate=dict(alpha_reference=best,required_far=high,geometry_closed=all(high.values()) and dose_out['raw']['flat'],
              structural_head=dose_out['raw']['positive_head'],R_expected=est,R=est['mean']>=.15,
              M=bool(summary['R-all_Gauss']['slope_005']>=.15))
    compact(JOB/'report.json',dict(kiro='f9fa1abc5fbb7c88d26cd43f66b79c57867ca92c',source=os.environ['R22_SOURCE'],
              classes=CLASSES,metrics=C.METRICS,W0=describe(d.ref_ap,d.scene),gate=gate,curves=allc,thresholds=summary,
              markers=dict(A0=[dose_out['alpha'],-.04079],SxW=[None,-.13398],W3=[.52316,-.15120]),
              E0b=dose_out,E0c=rep,E0d=amplitude_out,maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    info('DONE',gate)

if __name__=='__main__':run()

