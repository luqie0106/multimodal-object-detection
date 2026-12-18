"""Frozen image evidence, not a detector or a box editor.

NumPy witness head; the caller supplies independently sealed candidate geometry
and a shared original-image stride-8 map. No project dataset access in this file.
"""
import numpy as np

THRESHOLDS=np.array([.75,.80,.85,.90,.95],np.float32)
HIDDEN=24
CROP_WIDTH=16
SOURCES=('D','E','R','GD','X1280','B2','W0')
KINDS=('member','anchor','reserve')
GEOM_WIDTH=6+12+2+len(KINDS)
PRED_WIDTH=1+12+5


def projector():
    r=np.random.default_rng(2026121809)
    return (r.integers(0,2,(CROP_WIDTH,384))*2-1).astype(np.float32)/np.sqrt(np.float32(384))


def project_actual_map(stride8):
    """GPU side: use after the existing PBJ infer(), before copying to CPU."""
    import torch
    if stride8.ndim!=3 or stride8.shape[0]!=384:
        raise ValueError("expected the original normalized ConvNeXt stride-8 tensor")
    p=torch.as_tensor(projector(),device=stride8.device)
    return torch.einsum("kc,chw->khw",p,stride8.float()).detach().cpu().numpy()


def roi_evidence(map16, xyxy_pixels, hw):
    """10 region averages with real-pixel areas, never padding in the denominator."""
    h,w=hw
    z=np.asarray(xyxy_pixels,np.float64).reshape(-1,4)
    f=np.asarray(map16,np.float32)
    if f.ndim!=3 or f.shape[0]!=16 or f.shape[1]<(h+7)//8 or f.shape[2]<(w+7)//8:
        raise ValueError("spatial map and original dimensions disagree")
    f=f[:,:((h+7)//8),:((w+7)//8)]
    if not np.isfinite(z).all() or not np.isfinite(f).all():
        raise ValueError("nonfinite ROI input")
    clip=lambda r: np.clip(r,0,np.array([w,h,w,h]))
    a=clip(z)
    l,t,r,b=a.T
    ww,hh=np.maximum(0,r-l),np.maximum(0,b-t)
    bw,bh=np.minimum(8,ww/4),np.minimum(8,hh/4)
    expansion=clip(np.stack([l-ww/8,t-hh/8,r+ww/8,b+hh/8],1))
    R=lambda *cols: clip(np.stack(cols,1))
    rect=np.stack((a,expansion,R(l,t,l+bw,b),R(l-bw,t,l,b),
                   R(r-bw,t,r,b),R(r,t,r+bw,b),
                   R(l,t,r,t+bh),R(l,t-bh,r,t),
                   R(l,b-bh,r,b),R(l,b,r,b+bh)),1)
    p=np.pad(f.astype(np.float64).cumsum(1).cumsum(2),((0,0),(1,0),(1,0)))
    H,W=f.shape[1:]
    def integral(x,y):
        xx,yy=x/8,y/8
        u,v=np.minimum(xx.astype(int),W-1),np.minimum(yy.astype(int),H-1)
        ax,ay=xx-u,yy-v
        return ((1-ax)*(1-ay)*p[:,v,u]+ax*(1-ay)*p[:,v,u+1]+
                (1-ax)*ay*p[:,v+1,u]+ax*ay*p[:,v+1,u+1]).transpose(1,2,0)
    L,T,X,Y=rect.transpose(2,0,1)
    val=integral(X,Y)-integral(L,Y)-integral(X,T)+integral(L,T)
    mass=np.maximum(0,X-L)*np.maximum(0,Y-T)/64
    # Slot 1 is the surrounding ring, NOT an overlapping enlarged ROI mean.
    val[:,1]-=val[:,0]
    mass[:,1]=np.maximum(0,mass[:,1]-mass[:,0])
    mask=(mass>1e-12)&((ww>0)&(hh>0))[:,None]
    out=np.where(mask[:,:,None],val/np.maximum(mass[:,:,None],1e-12),0.)
    return out.astype(np.float32),mask


def feature_arm(vision,mask,image,source,kind,cls,score,area,arm):
    if arm=="REAL":
        return vision,0
    if arm=="GEOM":
        return np.zeros_like(vision),0
    if arm!="PERM":
        raise ValueError("unknown feature arm")
    groups={}
    # Never use GT, move a row across images, sources, types, or availability.
    ranks=np.searchsorted([.05,.20,.50],score,side='right')
    sizes=np.searchsorted([.002,.02],area,side='right')
    for i in range(len(vision)):
        identity=(image[i],int(source[i]),int(kind[i]),int(cls[i]),
                  ranks[i],sizes[i],mask[i].tobytes())
        groups.setdefault(identity,[]).append(i)
    out=vision.copy();moved=0
    for i in groups.values():
        if len(i)>1 and mask[i[0]].any():
            out[i]=vision[np.roll(i,1)]
            moved+=len(i)
    return out,moved


def geometry_input(box,score,cls,kind,has_real_query,agrees):
    """Query-availability flag only; no embeddings synthesized or used here."""
    return np.concatenate((box,score[:,None],np.log1p(agrees[:,None]),
                           np.eye(12)[cls],has_real_query[:,None],
                           (agrees>0)[:,None],np.eye(len(KINDS))[kind]),1).astype(np.float32)


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-25,25)))


def softmax(x):
    y=np.exp(x-x.max(-1,keepdims=True))
    return y/y.sum(-1,keepdims=True)


def bce(logits,target):
    return np.logaddexp(0.,logits)-logits*target


def iou(a,b):
    l=np.maximum(a[:,None,:2],b[None,:,:2]);r=np.minimum(a[:,None,2:],b[None,:,2:])
    inter=np.maximum(0,r-l).prod(-1)
    va=(a[:,2:]-a[:,:2]).prod(-1);vb=(b[:,2:]-b[:,:2]).prod(-1)
    return inter/np.maximum(va[:,None]+vb[None,:]-inter,1e-9)


def labels(box,pairs,gt,classes):
    """One image, training folds only; ownership never depends on model agreement."""
    mat=iou(np.asarray(box),np.asarray(gt))
    n=len(box)
    if len(gt):
        ix=mat.argmax(1)
        best=mat[np.arange(n),ix]
    else:
        ix=np.full(n,-1,dtype=int);best=np.zeros(n)
    good=best>=.50
    known=good|(best<=.25)
    owner=np.where(good,ix,-1)
    cls=np.full(n,-1,int)
    cls[good]=np.asarray(classes)[owner[good]]
    ords=np.clip((best[:,None]-THRESHOLDS)/.04+.50,0.,1.).astype(np.float32)
    a,b=pairs.T
    duplicate_known=good[a]&good[b]
    same=duplicate_known&(owner[a]==owner[b])
    delta=ords[a].mean(1)-ords[b].mean(1)
    return dict(obj=good,known=known,owner=owner,cls=cls,ord=ords,paired=same,
                duplicate=same.astype(np.float32),duplicate_known=duplicate_known,
                relative=(.50+.50*delta).astype(np.float32))


class Witness:
    """Tiny, directly trainable CPU head. Box outputs and V2 are untouched."""
    def __init__(self, seed=60917):
        r=np.random.default_rng(seed)
        init=lambda *d: (r.normal(0,.025,d)).astype(np.float32)
        self.p={'g':init(GEOM_WIDTH+10,HIDDEN),'v':init(len(SOURCES),10*CROP_WIDTH,HIDDEN),
                'w':init(HIDDEN,PRED_WIDTH),'b':np.zeros(PRED_WIDTH,np.float32),
                'd':init(2*HIDDEN+2,1),'db':np.zeros(1,np.float32)}

    def forward(self,g,v,mask,source,pairs,rel):
        p=self.p; a,b=pairs.T
        x=np.concatenate((g,mask),1)
        vv=np.clip(v,-8,8).reshape(-1,10,CROP_WIDTH)*mask[:,:,None]
        vv=vv.reshape(len(g),-1)
        pre=x@p['g']
        for s in range(len(SOURCES)):
            z=source==s
            pre[z]+=vv[z]@p['v'][s]
        h=np.tanh(pre)
        logits=h@p['w']+p['b']
        raw=logits[:,13:]
        strict=np.concatenate((raw[:,:1],raw[:,:1]-np.logaddexp(0,raw[:,1:]).cumsum(1)),1)
        diff=h[a]-h[b]
        pair_feature=np.concatenate((abs(diff),h[a]*h[b],rel),1)
        dp=(pair_feature@p['d']+p['db'])[:,0]
        return dict(exist=sigmoid(logits[:,0]),classes=softmax(logits[:,1:13]),
                    strict=sigmoid(strict),same=sigmoid(dp)),(x,vv,h,logits,strict,diff,pair_feature,dp)

    def loss_grad(self, g,v,mask,source,pairs,rel,y,step=0.):
        p=self.p
        pred,(x,vv,h,logits,strict,diff,pf,dp)=self.forward(g,v,mask,source,pairs,rel)
        a,b=pairs.T
        dlog=np.zeros_like(logits);total=0.
        k=y['known']
        if k.any():
            total+=bce(logits[k,0],y['obj'][k]).mean()
            dlog[k,0]=(pred['exist'][k]-y['obj'][k])/k.sum()
        pos=np.flatnonzero(y['obj'])
        if len(pos):
            c=y['cls'][pos]
            cls=pred['classes'][pos].copy()
            total-=np.log(cls[np.arange(len(c)),c].clip(1e-9)).mean()
            cls[np.arange(len(c)),c]-=1
            dlog[pos,1:13]=cls/len(pos)
        dord=np.zeros_like(strict)
        if len(pos):
            total+=bce(strict[pos],y['ord'][pos]).mean()
            dord[pos]=(pred['strict'][pos]-y['ord'][pos])/(5*len(pos))
        pp=y['paired'];aa=a[pp];bb=b[pp]
        if len(aa):
            q=pred['strict']
            margin=5*(q[aa].mean(1)-q[bb].mean(1))
            tgt=y['relative'][pp]
            total+=bce(margin,tgt).mean()
            e=(sigmoid(margin)-tgt)/len(aa)
            u=np.zeros(len(g),np.float32)
            np.add.at(u,aa,e);np.add.at(u,bb,-e)
            dord+=u[:,None]*q*(1-q)
        dlog[:,13]=dord.sum(1)
        dlog[:,14:]=-(dord[:,1:][:,::-1].cumsum(1)[:,::-1])*sigmoid(logits[:,14:])
        eh=dlog@p['w'].T
        ed=np.zeros((len(pairs),1),np.float32)
        kp=y['duplicate_known']
        if kp.any():
            yes=y['duplicate'][kp]
            kweight=np.where(yes>0,.5/max(1,yes.sum()),.5/max(1,(1-yes).sum()))
            kweight=kweight/kweight.sum()
            total+=np.sum(bce(dp[kp],yes)*kweight)
            ed[kp,0]=(pred['same'][kp]-yes)*kweight
        dpf=ed@p['d'].T
        left=dpf[:,:HIDDEN]*np.sign(diff);mul=dpf[:,HIDDEN:2*HIDDEN]
        np.add.at(eh,a,left+mul*h[b]);np.add.at(eh,b,-left+mul*h[a])
        dh=eh*(1-h*h)
        dv=np.zeros_like(p['v'])
        for s in range(len(SOURCES)):
            z=source==s
            dv[s]=vv[z].T@dh[z]
        grad=dict(g=x.T@dh,v=dv,w=h.T@dlog,b=dlog.sum(0),d=pf.T@ed,db=ed.sum(0))
        if step:
            norm=np.sqrt(sum(np.square(u).sum() for u in grad.values()))
            scale=step/max(1.,norm)
            for k in grad:
                p[k]-=scale*grad[k]
        return float(total),grad


def evidence_scores(pred,claimed_class):
    """Optional caller scores, not a policy to change V2 boxes or thresholds."""
    q=pred['strict'].mean(1)
    return pred['exist']*pred['classes'][np.arange(len(q)),claimed_class]*(.50+.50*q),pred['same']
def smoke():
    import json,time
    clk=time.perf_counter()
    rng=np.random.default_rng(19)
    box=np.array([[.10,.10,.45,.65],[.12,.12,.43,.63],[.41,.15,.72,.65],
                  [.85,.10,.97,.26],[.42,.16,.70,.63],[.10,.12,.44,.64]],np.float64)
    gt=np.array([[.10,.10,.45,.65],[.41,.15,.72,.65]],np.float32)
    score=np.array([.82,.78,.88,.91,.75,.73],np.float32)
    ass=np.array([3,0,2,0,0,1])
    assert ass[1]==0
    src=np.array([0,3,2,4,5,0])
    kind=np.array([0,2,0,2,2,0]);claim=np.array([4,4,4,4,4,4])
    has_q=np.array([True,False,True,False,False,True])
    g=geometry_input(box,score,claim,kind,has_q,ass)
    px=box*np.array([101,77,101,77])
    t=rng.normal(0,.4,(16,12,16))
    v,m=roi_evidence(t,px,(77,101));ones,om=roi_evidence(np.ones_like(t),px,(77,101))
    assert v.shape==(6,10,16) and m.shape==(6,10)
    assert np.allclose(ones[om],1.,atol=1e-6) and (ones[~om]==0).all()
    edge=np.array([[-5.,-4.,15.,20.],[101.,50.,101.,50.]])
    ev,em=roi_evidence(np.ones_like(t),edge,(77,101))
    assert em[0].any() and not em[1].any() and np.allclose(ev[em],1.,atol=1e-6)
    pairs=np.array([[0,1],[0,2],[1,2],[2,4],[0,5],[2,3]])
    ov=iou(box,box)
    mid=(box[:,:2]+box[:,2:])*.5
    ar,br=pairs.T
    rel=np.stack((ov[ar,br],np.linalg.norm(mid[ar]-mid[br],axis=1)),1).astype(np.float32)
    y=labels(box,pairs,gt,np.array([4,4]))
    assert y['obj'][1] and y['owner'][1]==0 and y['paired'][0] and not y['paired'][1]
    assert y['duplicate_known'][1] and y['duplicate'][1]==0
    assert y['known'][3] and not y['obj'][3]
    h=Witness();before,vv1=h.forward(g,v,m,src,pairs,rel)
    a,grad=h.loss_grad(g,v,m,src,pairs,rel,y)
    stats={'exist':float(np.linalg.norm(grad['w'][:,0])),
           'class':float(np.linalg.norm(grad['w'][:,1:13])),
           'strict':float(np.linalg.norm(grad['w'][:,13:])),
           'duplicate':float(np.linalg.norm(grad['d'])),
           'visual_gd':float(np.linalg.norm(grad['v'][3])),
           'visual_1280':float(np.linalg.norm(grad['v'][4])),
           'visual_b2':float(np.linalg.norm(grad['v'][5]))}
    assert all(x>0. for x in stats.values())
    j=np.unravel_index(np.argmax(abs(grad['v'][3])),grad['v'][3].shape)
    q=(3,*j);base=h.p['v'][q].item();epsilon=.002
    h.p['v'][q]=base+epsilon;a_plus=h.loss_grad(g,v,m,src,pairs,rel,y)[0]
    h.p['v'][q]=base-epsilon;a_minus=h.loss_grad(g,v,m,src,pairs,rel,y)[0]
    h.p['v'][q]=base
    fd=(a_plus-a_minus)/(2*epsilon)
    assert abs(fd-grad['v'][q])<1e-3
    h.loss_grad(g,v,m,src,pairs,rel,y,step=.02)
    after,_=h.forward(g,v,m,src,pairs,rel)
    loss2=h.loss_grad(g,v,m,src,pairs,rel,y)[0]
    assert loss2<a and not np.array_equal(before['exist'],after['exist'])
    assert (np.diff(after['strict'],axis=1)<=1e-7).all()
    area=(box[:,2:]-box[:,:2]).prod(1)
    per,moved=feature_arm(v,m,np.zeros(len(box)),src,kind,claim,score,area,'PERM')
    geo,zero=feature_arm(v,m,np.zeros(len(box)),src,kind,claim,score,area,'GEOM')
    assert moved==2 and zero==0 and np.array_equal(per[0],v[5]) and np.array_equal(per[1],v[1])
    assert not geo.any() and h.forward(g,geo,m,src,pairs,rel)[0]['strict'].shape==(6,5)
    print(json.dumps(dict(fake_cpu_only=True,shape=list(v.shape),paired_count=int(y['paired'].sum()),
         crowded_different_gt_count=int((y['duplicate_known']&(~y['paired'])).sum()),
         zero_consensus_true_positive=bool(y['obj'][1] and ass[1]==0),true_gradients=stats,
         finite_difference=float(fd),analytic_derivative=float(grad['v'][q]),
         loss_before=a,loss_after=loss2,areas_padding_excluded=True,geom_spatial_nonzero=int(np.count_nonzero(geo)),
         permuter_rows=moved,seconds=time.perf_counter()-clk,gpu_s=0),indent=2,allow_nan=False))

if __name__=='__main__':
    smoke()

