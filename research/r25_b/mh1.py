"""F_A same-forward FDR calibration and conditional fixed-seat set utility. No training."""
from shared import *
from scipy.special import expit,softmax,ndtr
from scipy.stats import spearmanr
from numba import njit
from r9_cpu.d2_rt_duplicates_lib import nms
from e05_competition_eval import Box,top_predictions
sys.path.insert(0,str(S0))
from replay import menu

def gather(d,bank):
    # Query id tied to the native FP32 top-k class/query pair; do not align BF16 ranks.
    flat=bank['top_flat']
    indices=np.full(len(d.p),-1,int)
    native={};qids={}
    center=np.zeros((210000,4))
    for i,(s,rows) in enumerate(zip(d.stems,bank['native'])):
        candidates=[];mapping_q={}
        for j,(cat,x,y,w,h,sco) in enumerate(rows):
            if sco<.001:continue
            assert cat==flat[i,j]%12
            q=300*i+flat[i,j]//12
            b=Box(int(cat),(float(x),float(y),float(w),float(h)),float(sco))
            candidates.append(b);mapping_q[id(b)]=q
            center[q]=b.xyxy
        by_class=defaultdict(list)
        cand=nms(candidates,.7)
        for b in cand:by_class[b.category].append(b)
        native[s]=top_predictions(cand)
        qids[s]=[mapping_q[id(b)] for b in native[s]]
        for j,p in enumerate(d.ref[s]):
            x,q=max(((iou(p.xyxy,b.xyxy),mapping_q[id(b)]) for b in by_class[p.category]),key=lambda z:z[0],default=(0.,-1))
            if x>=.5:indices[100*i+j]=q
    q0=mapping(d,native,qids)[:,0]
    a=np.flatnonzero(q0>=0)
    b=np.flatnonzero((d.orig[:,0]>=0)&(indices[d.orig[:,0]]>=0))
    return indices,center,{'F':(a,q0[a]),'W0':(b,indices[d.orig[b,0]])}

def lattice(bank):
    z=bank['corners'].reshape(-1,4,33)
    project=bank['project'].astype(float).reshape(33)
    r=bank['ref'].reshape(-1,4).astype(float)
    prob=softmax(z,axis=2)
    # Increasing left/top distance means decreasing spatial position.
    prob[:,:2]=prob[:,:2,::-1].copy()
    unit=np.tile(r[:,2:],2)/abs(float(bank['reg_scale'].item()))
    return prob,unit,project

def modes(p):
    prev=np.empty_like(p);prev[:,:,0]=-1;prev[:,:,1:]=p[:,:,:-1]
    peak=p>prev
    peak[:,:,:-1]&=p[:,:,:-1]>=p[:,:,1:]
    prev[~peak]=0;prev[peak]=p[peak]
    first=prev.argmax(-1)
    m=np.take_along_axis(prev,first[:,:,None],axis=2)[:,:,0]
    np.put_along_axis(prev,first[:,:,None],0.,axis=2)
    second=prev.argmax(-1)
    ratio=prev.max(-1)/m
    return first,second,ratio,(ratio>=.3)&(abs(second-first)>=2)

def class_counts(cls,flag):
    return {c:dict(n=(cls==k).sum(),bimodal=flag[cls==k].sum(0)) for k,c in enumerate(R.CLASSES)}

def slope(d,x,y,ims):
    # Exact scene frequency weights, unregularized logistic slope.
    a=dict(edges=len(y),nearer=int(y.sum()),scenes=len({d.groups[d.stems[i]] for i in ims}))
    if not len(y):return a
    z=np.c_[np.ones(len(x)),x]
    def one(w):
        mask=w>0
        u=x[mask&(y==1)];v=x[mask&(y==0)]
        if not len(u) or not len(v) or u.max()<=v.min() or v.max()<=u.min():return np.nan
        beta=np.zeros(2)
        for _ in range(60):
            p=expit(z@beta)
            g=z.T@(w*(y-p))
            if np.max(abs(g))<1e-8:return beta[1]
            try:beta+=np.linalg.solve(z.T@((w*p*(1-p))[:,None]*z),g)
            except np.linalg.LinAlgError:return np.nan
        return np.nan
    fits=np.array([one(w[ims]) for w in d.w])
    a.update(slope=stat(fits),valid_draws=np.isfinite(fits[1:601]).sum(),mean_ratio=x.mean())
    return a

def posterior(prob,u,w,center):
    off=(w-(prob@w)[:,:,None])*u[:,:,None]
    sd=np.sqrt(np.sum(prob*off**2,axis=2))
    return off+center[:,:,None],sd

def calibration(d,gt,q,P,U,W,cent,m):
    x=P[q].astype(float);x/=x.sum(2,keepdims=True)
    support,sd=posterior(x,U[q],W,cent[q])
    split=(support[:,:,1:]+support[:,:,:-1])/2
    bounds=np.concatenate([2*support[:,:,:1]-split[:,:,:1],split,2*support[:,:,-1:]-split[:,:,-1:]],axis=2)
    target=d.g[gt,:,None]
    pit=(((target-bounds[:,:,:-1])/np.diff(bounds,axis=2)).clip(0,1)*x).sum(2)
    a,b,r,flag=[v[q] for v in m]
    err=abs(support-target)
    dis=lambda ix:np.take_along_axis(err,ix[:,:,None],axis=2)[:,:,0]
    win=dis(b)<dis(a)
    output=dict(bimodal=class_counts(d.gcls[gt],flag),secondary=slope(d,r[flag],win[flag],d.gim[gt][np.nonzero(flag)[0]]))
    scale=np.tile(d.g[gt,2:]-d.g[gt,:2],2)
    dist=np.abs(d.g[gt]-cent[q])
    for area in [-1,0,1,2]:
        v=d.garea[gt]==area if area>=0 else np.ones(len(gt),bool)
        z=pit[v]
        def rho(s):
            return [spearmanr((sd/s)[v,j],(dist/s)[v,j]).statistic for j in range(4)]
        output[str(area)]=dict(n=v.sum(),PIT=np.stack([np.histogram(z[:,j],bins=10,range=(0,1))[0] for j in range(4)]),
           coverage={str(t):(np.abs(z-.5)<=t/2).mean(0) for t in [.5,.8,.9]},
           rho_normalized=rho(scale),rho_image=rho(1.),PIT_mean=z.mean(0))
    return output

@njit
def proposal_hits(a,b):
    w=min(a[2],b[2])-max(a[0],b[0]);h=min(a[3],b[3])-max(a[1],b[1])
    if w<=0 or h<=0:return 0
    ar=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])
    x=w*h/(ar-w*h)
    return 0 if x<.5 else min(10,int(x*20)-9)

@njit
def best(p,choices,cdf,support,u):
    result=np.zeros(len(p),np.int32);benefit=np.zeros(len(p),np.int32)
    for i in range(len(p)):
        counts=np.zeros(33,np.int32);y=np.empty(4)
        for l in range(256):
            for k in range(4):
                j=0
                while j<32 and cdf[i,k,j]<u[i,l,k]:j+=1
                y[k]=support[i,k,j]
            h=proposal_hits(p[i],y)
            if h==10:continue
            for j in range(33):
                counts[j]+=max(0,proposal_hits(choices[i,j],y)-h)
        result[i]=np.argmax(counts)
        benefit[i]=counts[result[i]]
    return result,benefit

def normal(w,target):
    # Quantize normal on the same centered W grid; solve SD after discretization.
    mid=(w[16:-1]+w[17:])*.5
    lo=np.full_like(target,1e-10);hi=np.full_like(target,1e5)
    for _ in range(36):
        sig=np.sqrt(lo*hi)
        f=ndtr(-mid/sig[:,:,None])
        right=np.diff(-f,axis=2,append=0.)
        small=2*(right@(w[17:]**2))<target**2
        lo[small]=sig[small];hi[~small]=sig[~small]
    return np.concatenate([right[:,:,::-1],1-2*f[:,:,:1],right],axis=2)

def candidates(p,peaks,flag):
    mid=(p[:,2:]+p[:,:2])/2
    wh=p[:,2:]-p[:,:2]
    x=np.broadcast_to(p[:,None,:],(len(p),33,4)).copy()
    for k,t in enumerate([.01,.02,.03,.04]):
        for j in range(8):
            a=8*k+j;s=(-1 if j%2==0 else 1)*t;v=(j//2)%2
            if j<4:
                x[:,a,v]+=s*wh[:,v];x[:,a,v+2]+=s*wh[:,v]
            else:
                h=wh[:,v]*np.exp(2*s)/2
                x[:,a,v]=mid[:,v]-h;x[:,a,v+2]=mid[:,v]+h
    x[:,32]=np.where(flag,peaks,p)
    return x

def generate(d,ids,idx,P,U,W,cent,m):
    n=len(ids)
    orders=cycle(d,ids)
    rng=np.random.default_rng(20261216)
    choices=np.empty((3,n),np.int32);values=np.empty_like(choices)
    boxes=np.empty((3,n,4)); max_error=0.
    for i in range(0,n,512):
        t=slice(i,i+512)
        j=ids[t];p=d.p[j];q=idx[j]
        x=P[q].astype(float);x/=x.sum(2,keepdims=True)
        support,sd=posterior(x,U[q],W,cent[q])
        peaks=np.take_along_axis(support,m[1][q,:,None],axis=2)[:,:,0]
        cand=candidates(p,peaks,m[3][q])
        y=normal(W,sd/U[q])
        lattice0=W*U[q,:,None]
        max_error=max(max_error,np.max(abs(np.sqrt((y*lattice0**2).sum(2))-sd)))
        donor=ids[orders[t]];b=idx[donor]
        z=P[b].astype(float);z/=z.sum(2,keepdims=True)
        shape,_=posterior(z,U[b]*d.side[j]/d.side[donor],W,cent[q])
        unif=rng.random((len(j),256,4))
        for k,(prob,lattice1) in enumerate([(x,support),(y,lattice0+cent[q,:,None]),(z,shape)]):
            pick,gain=best(p,cand,np.cumsum(prob,axis=2),lattice1,unif)
            choices[k,t]=pick;values[k,t]=gain
            boxes[k,t]=cand[np.arange(len(j)),pick]
    overlap=align_iou(d.p[ids],boxes[0])
    window=(overlap>=.5)&(overlap<.995)
    mask=window&legality(boxes[0])
    keep=ids[mask]
    real,scale,shuf=boxes[:,mask]
    fixed=np.full_like(real,np.nan)
    rng=np.random.default_rng(20261215)
    for i,j in enumerate(keep):
        opts=menu(d.rows[j].ref)
        if opts:fixed[i]=opts[rng.choice(list(opts))].xyxy
    desc=dict(parents=n,invalid_DIST_in_window=(window&~mask).sum(),outside_window=(~window).sum(),
              singleton_cells=(orders==np.arange(n)).sum(),sd_residual=max_error,
              chosen_actions=[np.bincount(k,minlength=33) for k in choices],
              zero_estimated_gain=(values==0).sum(1))
    np.savez(HERE/'fdr_actions.npz',linked=ids,queries=idx[ids],selection=choices,window_legal=mask,counts=values,donor=orders)
    return keep,dict(DIST=real,SCALE=scale,SHAPE_SHUF=shuf,MIRROR_DIST=2*d.p[keep]-real,FIXED=fixed),desc

def main():
    d,out=init()
    bank=np.load(HERE/'fdr.npz')
    assert list(bank['stems'])==d.stems and R.read(HERE/'capture.json')['max_error']<1e-5
    idx,cent,groups=gather(d,bank)
    P,U,W=lattice(bank)
    m=modes(P)
    ids=np.flatnonzero(idx>=0)
    out['peak_incidence']=dict(unique_native_queries=m[3].mean(0),all_queries_by_argmax=class_counts(bank['logits'].reshape(-1,12).argmax(1),m[3]),
            mapped=class_counts(d.cls[ids],m[3][idx[ids]]))
    out['calibration']={k:calibration(d,gt,q,P,U,W,cent,m) for k,(gt,q) in groups.items()}
    R.info('calibrated',len(ids))
    keep,variants,out['sampling']=generate(d,ids,idx,P,U,W,cent,m)
    doc,a,sel=seats(d,keep,variants)
    out['ledger']=doc
    out['contrasts']={f'{x}-{y}':compare(a,x,y) for x,y in [('DIST',k) for k in [*list(variants)[1:],'NONE']]+[('SCALE','FIXED')]}
    delta=out['contrasts']['DIST-SCALE']
    t=delta['delta'];p=t['point'][:2];w,l,pval=delta['mc']['strict']
    wins=(t['fold'][:,:2]>0).sum(0)
    gate=dict(mAP10=p[1]>=.03,lower10=t['ci95'][0,1]>0,mAP12=p[0]>=0,folds=(wins>=4).all(),mcnemar=pval<.01 and w>l)
    scale_ok=(out['contrasts']['SCALE-FIXED']['delta']['ci95'][0,:2]>0).all()
    out.update(gate=gate,positive_folds=wins,shape=all(gate.values()),scale_over_fixed=scale_ok)
    np.savez(HERE/'fdr_seats.npz',parents=keep,entered=sel,**variants)
    L.save('mh1',out)
    R.info('gate',gate,p,pval)
if __name__=='__main__':main()
