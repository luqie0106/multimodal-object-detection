"""R23-A X0, fixed B700 CPU audit; see FREEZE.md."""
import json, os, sys
from pathlib import Path
from types import SimpleNamespace as Obj
import numpy as np
from numba import njit
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'r22-kiro-20261215'))
import r22 as R
A,C=R.A,R.C
from geometry import fuse,torch
torch.set_num_threads(1)
ROOT=C.RESULT
L=[0,0,1]; U=[1,2,2]
SEED=20261223

def stat(x):
    ok=np.isfinite(x[1:]); a=x[1:][ok]
    return dict(point=x[0],ci95=np.quantile(a,[.025,.975]) if len(a) else [None,None],valid=len(a))

def jsonable(x):
    if isinstance(x,(np.ndarray,np.generic)):return jsonable(x.tolist())
    if isinstance(x,dict):return {k:jsonable(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [jsonable(v) for v in x]
    if isinstance(x,float) and not np.isfinite(x):return None
    return x

def save(out):
    R.compact(HERE/'x0.json',jsonable(out))

def load(out):
    d=R.initialize()
    err=abs(d.ref_ap[0]-R.read(ROOT/'D1_W0.json')['ap']).max()
    assert err<1e-8
    w1=ROOT/'D1_W1.npz'; rec=R.read(w1.with_suffix('.json'))
    assert R.sha(w1)==rec['cache_sha']
    ar=np.load(w1)
    p1=d.predictions(ar['coords'])
    ap1,h1=R.measure(d,p1)
    w1err=max(abs(ap1[0]-rec['ap']).max(),abs(ap1[1:601]-ar['draws']).max())
    assert w1err<1e-8
    train=R.read(ROOT/'train.json')
    logits=[];shas={}
    for f in range(5):
        delta=[]
        for s in range(3):
            p=ROOT/f'B{f}_W1_{s}.pt'
            shas[p.name]=R.sha(p)
            assert shas[p.name]==train[f'B{f}_W1']['seeds'][str(s)]['sha']
            delta.append(torch.load(p,map_location='cpu',weights_only=True)['state']['static.weight'])
        logits.append(torch.stack(delta).mean(0))
    idx=np.array([i for i,c in enumerate(d.multi) if len(set(c.a[:,3]))==3])
    rows=[d.multi[i] for i in idx]
    n=len(idx)
    ii=np.array([d.index[c.stem]*100+c.row for c in rows])
    pad=np.zeros((n,max(len(c.a) for c in d.multi),8))
    for i,c in enumerate(rows):pad[i,:len(c.a)]=c.a
    pa=torch.tensor(pad,dtype=torch.float32)
    fam=pa[:,:,3].long()
    q=pa[:,:,1]
    delta=torch.stack(logits)[d.fo[ii][:,None],fam]
    z,w,bad=fuse(pa[:,:,4:],q,delta)
    w1b=ar['coords'][idx]
    ew=abs(w1b-z.numpy()).max()
    assert ew<1e-6
    prior=np.stack([(w.numpy()*(pad[:,:,3]==j)[:,:,None]).sum(1) for j in range(3)],2)
    rep=np.stack([pad[np.arange(n),np.where(pad[:,:,3]==j,pad[:,:,1],-1).argmax(1)] for j in range(3)],1)
    b=rep[:,:,4:].transpose(0,2,1)
    score=rep[:,:,1]/rep[:,:,2]
    m=d.m[ii]
    g=np.array([c.gt if c.gt is not None else [np.nan]*4 for c in rows])
    gs=np.tile(g[:,2:]-g[:,:2],2)
    sc=np.tile(d.wh[ii],2)
    w0=np.array([c.ref.xyxy for c in rows])
    src=d.dim[d.im[ii]]
    area=(d.wh[ii]*src).prod(1)
    cuts=np.quantile(area,[1/3,2/3])
    scores=np.quantile(d.s[ii],[1/3,2/3])
    size=np.searchsorted(cuts,area)
    axis=np.broadcast_to([0,1,0,1],sc.shape)
    cross=axis*3+size[:,None]
    border=np.any((w0[:,:2]<.01)|(w0[:,2:]>.99),1)
    cls=np.select([d.cls[ii]==k for k in (0,2,6)], [0,1,2],3)
    dims=dict(cat=cls,area=size,res=(src[:,0]==640).astype(int),
              axis=axis,border=border.astype(int),score=np.searchsorted(scores,d.s[ii]),cross=cross)
    dims={k:np.broadcast_to(v[:,None],sc.shape) if v.ndim==1 else v for k,v in dims.items()}
    strict=np.array([min(R.iou(r[j],r[k]) for j,k in zip(L,U))>=.75 for r in rep[:,:,4:]])
    sets=dict(M=m,A=np.ones(n,bool),M75=m&strict)
    diff=(b[:,:,L]-b[:,:,U])/sc[:,:,None]
    dev=(1.5*b-.5*b.sum(2,keepdims=True))/sc[:,:,None]
    gt_err=(b-g[:,:,None])/gs[:,:,None]
    m_err=(b-g[:,:,None])/sc[:,:,None]
    out.update(source=os.environ['R23_SOURCE'],assets=d.info,W0_maxerr=err,
              W1=dict(cache_sha=rec['cache_sha'],weights=shas,avg_logits=torch.stack(logits).numpy(),
                      maxerr=w1err,coorderr=ew,fallback=int(bad.sum())),
              columns=C.METRICS,classes=R.CLASSES,n_class=d.nc,family=['F','R','D'],pair=['FR','FD','RD'],
              sample={k:int(v.sum()) for k,v in sets.items()},extra_family=(pad[:,:,2]>0).sum()-3*n,
              dimensions=np.unique(src,axis=0),area_cuts=cuts,score_cuts=scores,
              layers=dict(cat=['person','animal','car','other'],res=['1080','360'],axis=['x','y'],
                          border=['interior','border'],cross=['x0','x1','x2','y0','y1','y2']))
    R.info('admission',out['sample'],ew)
    return Obj(**locals())

@njit
def medmad(x,im,W):
    # x sorted; integer weights are numbers of copies of the entire image.
    out=np.empty(len(W))
    for h in range(len(W)):
        n=0
        for i in im:n+=W[h,i]
        if n==0:
            out[h]=np.nan
            continue
        lo=(n-1)//2; hi=n//2
        r=0; total=0
        while total<=lo:
            total+=W[h,im[r]]; r+=1
        left=x[r-1]
        while total<=hi:
            total+=W[h,im[r]]; r+=1
        center=.5*(left+x[r-1])
        # Merge absolute distances from the two sides of the weighted median.
        r=np.searchsorted(x,center); l=r-1
        total=0; low=0.; val=0.
        while total<=hi:
            if r==len(x) or (l>=0 and center-x[l]<x[r]-center):
                val=center-x[l]; weight=W[h,im[l]];l-=1
            else:
                val=x[r]-center; weight=W[h,im[r]];r+=1
            if total<=lo:low=val
            total+=weight
        out[h]=(1.4826*.5*(low+val))**2
    return out

def hat(V):
    return .5*V.sum(2,keepdims=True)-V[:,:,[2,1,0]]

def tab(diff,im,W,layer):
    k=layer.max()+1
    count=np.zeros((len(W),k))
    bias=np.zeros((k,3))
    V=np.zeros((len(W),k,3)); MAD=np.zeros_like(V)
    for h in range(k):
        a,b=np.where(layer==h)
        y=diff[a,b]; i=im[a]
        count[:,h]=W@np.bincount(i,minlength=W.shape[1])
        bias[h]=y.mean(0)
        for j,x in enumerate(y.T):
            order=x.argsort()
            MAD[:,h,j]=medmad(x[order],i[order],W)
            V[:,h,j]=(W@np.bincount(i,weights=x*x,minlength=W.shape[1]))/count[:,h]
    return count,bias,V,MAD

def structure(cnt,V,common,mse):
    v=hat(V)
    valid=(v>0).all((1,2))
    log=np.log(np.where(v>0,v,np.nan))
    ratio=log[:,:,L]-log[:,:,U]
    # Sampling variance on scene draws, not iid edges.
    samp=np.nanvar(ratio[1:],axis=0,ddof=1)
    H=ratio.var(1)-samp.mean(0)
    avg=(v*cnt[:,:,None]).sum(1)/cnt.sum(1)[:,None]
    inv=lambda a:1/(1/a).sum(-1)
    static=inv(avg)
    dynamic=(inv(v)*cnt).sum(1)/cnt.sum(1)
    c=common if common is not None else mse-avg.mean(1)
    valid&=np.isfinite(c)&(c+static>0)
    pct=np.where(valid,100*(static-dynamic)/(c+static),np.nan)
    out=dict(V=V[0],v=v[0],log_v_ratio=ratio[0],nonpositive=np.mean(v[0]<=0),
             negative=np.mean(v[0]<0),invalid_draw_rate=(~(v[1:]>0)).mean((0,2)),
             log_ratio_sampling_var=samp,H=list(map(stat,H.T)),gain_pct=stat(pct),
             static_idiosyncratic=static[0],conditional_idiosyncratic=dynamic[0],common_incl_noise=c[0])
    return out,c

def tables(z):
    W=z.d.W[:601]; out={}; scales={}; common={}; im0=z.d.im[z.ii]
    for sample,mask in z.sets.items():
        im=im0[mask]
        info=out[sample]={}
        diff=z.diff[mask]
        if sample=='M':
            r=np.square(z.m_err[mask]).mean((1,2))
            mse=(W@np.bincount(im,weights=r,minlength=700))/(W@np.bincount(im,minlength=700))
        if sample!='A':info['gt_normalized_mse']=np.square(z.gt_err[mask]).mean((0,1))
        for k,a in z.dims.items():
            cnt,bias,V,MAD=tab(diff,im,W,a[mask])
            block=info[k]=dict(edges=cnt[0],bias=bias)
            for name,v in zip(('square','mad'),(V,MAD)):
                key=(k,name)
                block[name],c=structure(cnt,v,common.get(key),mse)
                if sample=='M':common[key]=c
            if k=='cross':scales[sample]=np.sqrt(np.where(hat(V)>0,hat(V),np.nan))
        R.info('X0-a',sample)
    return out,scales
# Fixed output of 065686cc:research/kiro/results/r23_calcs_20261215.json
ODD=np.array([1/3,.3479,.3621,.4087,.46485])
S=np.array([0,.2,.3,.5,.7])
SIM=np.array([[0.,0.,0.],[.278,.338,.267],[.678,.731,.670],[1.002,.955,1.030]])

def tr(x):
    return np.interp(x,ODD,S)

def heterogeneity(z,scales):
    result={}
    for sample,mask in z.sets.items():
        a=z.cross[mask]; v=z.dev[mask]; im=z.d.im[z.ii[mask]]
        e=np.abs(z.diff[mask])
        q=e.min(2)/e.max(2)
        q=q[np.isfinite(q)]
        o=[];o0=[];cut=[]
        for j,sd in enumerate(scales[sample]):
            dev=np.abs(v)/sd[a]
            eligible=np.isfinite(dev).all((1,2))
            odd=dev.argmax(2)
            w=z.d.W[j,im]*eligible
            n=w.sum()
            if n==0:
                o.append(np.nan);o0.append(np.nan);continue
            tags=(a*3+odd).ravel()
            cnt=np.bincount(tags,weights=np.repeat(w,4),minlength=18).reshape(6,3)
            totals=cnt.sum(1)
            p=cnt/np.maximum(1.,totals[:,None])
            null=((4*p**3-3*p**4).sum(1)*totals).sum()/(n*4)
            hits=sum((odd==k).sum(1)>=3 for k in range(3))
            o.append((hits*w).sum()/n);o0.append(null)
            if j==0:cut=[int(n),p,(w[:,None]*((dev==dev.max(2,keepdims=True)).sum(2)>1)).sum()]
        o=np.array(o);o0=np.array(o0);s=tr(o)
        upper=.66*np.interp(s,[0,.3,.5,.7],SIM.mean(1))
        result[sample]=dict(O=stat(o),O0=stat(o0),empirical_excess=stat(o-o0),table_excess=stat(o-1/3),
                 n_p_ties=cut,s=stat(s),above_table=bool(o[0]>ODD[-1]),above_table_boot=int((o[1:]>ODD[-1]).sum()),
                 below_table=bool(o[0]<ODD[0]),below_table_boot=int((o[1:]<ODD[0]).sum()),
                 precision_oracle_proxy_pp=stat(upper),Q=dict(count=len(q),mean=q.mean(),quantile=np.quantile(q,[.05,.25,.5,.75,.95]),
                                                            lt10=np.mean(q<.1),lt25=np.mean(q<.25)))
        R.info('X0-b',sample,result[sample]['s'])
    return result

def cloud(z):
    sigma=np.full_like(z.b,np.nan);shift=sigma.copy()
    out={}
    # Match before NMS by the exact R22 key. Identical copies are interchangeable.
    paths=[C.FA['B'],C.DIR/'R/B.json.gz',C.DIR/'D/B.json.gz']
    d=z.d
    im=d.im[z.ii]
    splits=np.searchsorted(im,np.arange(701))
    for j,p in enumerate(paths):
        tmp=C.load(p)
        raw=C.E.unpack(tmp.get('rows',tmp))
        del tmp
        counts=[len(x) for x in raw.values()]
        assert len(raw)==700 and max(counts)<=300
        nself=dup=0
        for i,stem in enumerate(d.stems):
            rows=raw[stem]
            xy=np.clip([b.xyxy for b in rows],0.,1.)
            sc=np.array([b.confidence for b in rows])
            lab=np.array([b.category for b in rows])
            area=(xy[:,2:]-xy[:,:2]).prod(1)
            lookup={}
            for u,b in enumerate(rows):
                if b.confidence>=.001:
                    key=(b.category,b.confidence,*xy[u])
                    dup+=key in lookup
                    lookup.setdefault(key,u)
            for h in range(splits[i],splits[i+1]):
                b=z.b[h,:,j]
                g=lookup[(int(z.rep[h,j,0]),z.score[h,j],*b)]
                nself+=1
                ids=np.flatnonzero((lab==lab[g]) & (np.arange(len(rows))!=g))
                u=xy[ids]
                inter=np.maximum(0.,np.minimum(b[2:],u[:,2:])-np.maximum(b[:2],u[:,:2])).prod(1)
                ids=ids[inter/(area[g]+area[ids]-inter)>=.5]
                if len(ids)<2 or sc[ids].sum()<=0:continue
                w=sc[ids]/sc[ids].sum()
                rel=(xy[ids]-b)/z.sc[h]
                offset=w@rel
                sigma[h,:,j]=np.sqrt(w@np.square(rel-offset))
                shift[h,:,j]=offset
        out[['F','R','D'][j]]=dict(n_raw=sum(counts),min_rows=min(counts),max_rows=max(counts),joined=nself,
                         present=int(np.isfinite(sigma[:,0,j]).sum()),identical_keys=dup,
                         offset_mean=np.nanmean(shift[:,:,j],axis=0),offset_abs_mean=np.nanmean(np.abs(shift[:,:,j]),axis=0),
                         sigma_median=np.nanmedian(sigma[:,:,j],axis=0))
        del raw
    out['complete_rows']=int(np.isfinite(sigma).all((1,2)).sum())
    out['weights_offset_sha256']=None
    np.savez_compressed(HERE/'cloud_local.npz',row=z.ii,sd=sigma,offset=shift)
    out['weights_offset_sha256']=R.sha(HERE/'cloud_local.npz')
    R.info('X0-d raw',out['complete_rows'])
    return out,sigma

def loading(z,scales,hetero,sigma):
    out={}
    for sample,mask in z.sets.items():
        sig=sigma[mask]
        std=np.abs(z.dev[mask])/scales[sample][0][z.cross[mask]]
        valid=(sig>0)&(std>0)&np.isfinite(sig)&np.isfinite(std)
        use=valid&(valid.sum(2,keepdims=True)>=2)
        def center(x):
            l=np.log(np.where(valid,x,1.))
            return (l-l.sum(2,keepdims=True)/np.maximum(1,valid.sum(2,keepdims=True)))[use]
        corr=np.corrcoef(center(sig),center(std))[0,1] if use.sum()>1 else None
        s=hetero[sample]['s']['point']
        upper=s/np.sqrt(s*s+np.pi**2/8)
        item=out[sample]=dict(valid=int(use.sum()),correlation=corr,ceiling=upper,loading=corr/upper if upper>0 and corr is not None else None)
        if sample=='A':continue
        e=np.abs(z.gt_err[mask])
        gap=e[:,:,L]-e[:,:,U]; ds=sig[:,:,L]-sig[:,:,U]
        ok=np.isfinite(gap)&np.isfinite(ds)
        med=np.median(np.abs(gap[ok])) if ok.any() else np.nan
        far=ok&(np.abs(gap)>med)
        item.update(eligible=ok.sum(),median=med,far=far.sum(),
                    concordance=np.mean(((gap*ds>0)+.5*(ds==0))[far]) if far.any() else None)
    return out

def combine(b,w):
    return (b*w).sum(2)/w.sum(2)

def rules(z,sd,sigma):
    # Leave W1 unchanged where no intervention, including outside three-source support.
    result={}; diag={}
    base=z.w1b
    def put(name,v,active):
        ok=np.isfinite(v).all(1)&(v[:,2:]>v[:,:2]).all(1)
        diag[name]=dict(active=active.sum(),illegal=(active&~ok).sum())
        result[name]=np.where((active&ok)[:,None],v,base)
    sd=sd[0]
    s=sd[z.cross]
    ok=np.isfinite(s).all((1,2))
    mu=base
    for _ in range(10):
        w=z.prior*np.minimum(1.,1.345*s*z.sc[:,:,None]/np.abs(z.b-mu[:,:,None]))
        mu=combine(z.b,w)
    put('R1',mu,ok)
    perm=np.random.default_rng(SEED).permutation(6)
    diag['R2_perm_order']=perm
    for name,t in [('R2',s),('R2-PERM',sd[perm][z.cross])]:
        put(name,combine(z.b,z.score[:,None,:]/t**2),np.isfinite(t).all((1,2)))
    dev=np.abs(z.dev)/s
    odd=dev.argmax(2)
    drop=np.stack([((odd==k).sum(1)>=3)&(dev[:,:,k].max(1)>2) for k in range(3)],axis=1)
    put('R3',combine(z.b,z.prior*(~drop[:,None,:])),ok&drop.any(1))
    diag['R3_drop']=(drop&ok[:,None]).sum(0)
    med=np.nanmedian(sigma**2)
    diag['R4_median_var']=med
    rng=np.random.default_rng(SEED)
    t=sigma.copy()
    for j in range(3):
        for h in range(6):
            use=(z.cross==h)&np.isfinite(t[:,:,j])
            t[:,:,j][use]=rng.permutation(t[:,:,j][use])
    for name,a in [('R4',sigma),('R4-PERM',t)]:
        put(name,combine(z.b,z.prior/(a*a+med)),np.isfinite(a).all((1,2)))
    return result,diag
def replay(z,variants,out):
    d=z.d
    ap={'W1':z.ap1,'W0':d.ref_ap}
    h={'W1':z.h1,'W0':d.hit}
    def rec(k,arm,n):
        a,b=ap[k],h[k]
        entry=dict(arm=arm,changed=n,metrics=R.describe(a,d.scene),tp=b)
        for baseline in ['W1','W0']:
            entry['vs_'+baseline]=dict(ap=R.describe(a-ap[baseline],d.scene),
                      tp=b-h[baseline],equal_class_hits_pp=R.hitdiff(d,b)-R.hitdiff(d,h[baseline]))
        out['replays'][k]=entry
    rec('W0','W0',0);rec('W1','W1',0)
    for name,v in variants.items():
        change=(v!=z.w1b).any(1)
        for suffix,mask in [('',np.ones(z.n,bool)),('_matched',z.m),('_unmatched',~z.m)]:
            k=name+suffix
            ids=np.flatnonzero(change&mask)
            if len(ids)==0: ap[k],h[k]=ap['W1'],h['W1']
            elif suffix and len(ids)==change.sum():ap[k],h[k]=ap[name],h[name]
            else:
                pred={s:boxes.copy() for s,boxes in z.p1.items()}
                for i in ids:
                    c=z.rows[i]
                    pred[c.stem][c.row]=C.box_at(c.ref,v[i])
                ap[k],h[k]=R.measure(d,pred)
            rec(k,name,len(ids))
        R.info(name,ap[name][0,0]-ap['W1'][0,0])
        save(out)
    return ap

def decide(z,ap,out):
    four=['R1','R2','R3','R4']
    delta={k:ap[k]-ap['W1'] for k in four}
    p={}
    for k,x in delta.items():
        tail=x[1:601,0]
        p[k]=min(1.,2*(1+min((tail<=0).sum(),(tail>=0).sum()))/601)
    gates={};adj=0.;prev=True
    for i,k in enumerate(sorted(four,key=p.get)):
        x=delta[k]
        adjusted=.05/(4-i)
        ci=np.quantile(x[1:601,0],[adjusted/2,1-adjusted/2])
        adj=max(adj,min(1.,p[k]*(4-i)))
        prev=prev and adj<=.05 and (ci[0]>0 or ci[1]<0)
        crit=dict(gain=x[0,0]>=.10,holm=prev and ci[0]>0,AP50=x[0,1]>=-.10,
                  strict=x[0,9]+x[0,10]>0,folds=(x[601:606,0]>0).sum()>=4)
        if k in ('R2','R4'):
            q=ap[k]-ap[k+'-PERM']
            out['replays'][k]['vs_perm']=R.describe(q,z.d.scene)
            crit['perm']=q[0,0]>0
        gates[k]=dict(p=p[k],p_holm=adj,rank=i+1,interval_stage=ci,positive_folds=(x[601:606,0]>0).sum(),
                      tests=crit,passed=all(crit.values()) if k!='R2' else None)
    info=out['X0a']['M']
    H=[(k,j) for k in z.dims if k!='cross' for j,r in enumerate(info[k]['square']['H']) if
       r['valid']>=570 and r['ci95'][0]>0]
    gains=[info[k]['square']['gain_pct'] for k in z.dims]
    gates['R2']['static_tests']=dict(H_positive=bool(H),noninferior=delta['R2'][0,0]>=-.05,
             perm=gates['R2']['tests']['perm'])
    gates['R2']['passed']=all(gates['R2']['static_tests'].values())
    s=out['X0b']['M']['s']
    crossed=any(gates[k]['passed'] for k in ('R1','R3','R4'))
    tiny=all(r['valid']>=570 and r['ci95'][1]<2. for r in gains)
    close=s['valid']>=570 and s['ci95'][1]<.3 and tiny and not crossed
    instance=(s['valid']>=570 and s['ci95'][0]>=.4) or crossed
    static=gates['R2']['passed']
    return dict(rules=gates,H_positive=H,all_upper_lt_2=tiny,close=close,instance=instance,
           static=static,weak=not(close or instance or static))

def main():
    out={}
    z=load(out)
    out['X0a'],scales=tables(z)
    out['X0b']=heterogeneity(z,scales)
    save(out)
    out['X0d'],sigma=cloud(z)
    out['X0d']['loading']=loading(z,scales,out['X0b'],sigma)
    variants,out['X0c']=rules(z,scales['A'],sigma)
    out['replays']={}
    ap=replay(z,variants,out)
    out['verdict']=decide(z,ap,out)
    save(out)
    R.info('done',out['verdict'])

if __name__=='__main__':
    with np.errstate(divide='ignore',invalid='ignore'):
        main()

