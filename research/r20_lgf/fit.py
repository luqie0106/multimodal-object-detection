"""Small CPU-only full-batch geometric weight learners. Supports resuming by (fold,arm,seed)."""
from clusters import *
from geometry import LGF,features,fuse,error
import torch
torch.set_num_threads(4)
torch.set_num_interop_threads(1)

def permute(rows):
    # Every donor comes from this training partition; reuse one pseudo-target per base row.
    rng=np.random.default_rng(31)
    b=np.array([r.ref.xyxy for r in rows]); scale=(b[:,2:]-b[:,:2])[:,[0,1,0,1]]
    cls=np.array([r.ref.category for r in rows]);gt=np.array([r.gt for r in rows])
    area=scale[:,0]*scale[:,1]
    donor=np.full(len(rows),-1)
    for c in np.unique(cls):
        ids=np.flatnonzero(cls==c)
        if len(ids)<2:continue
        chunks=list(np.array_split(ids[area[ids].argsort(kind="stable")],3))
        chunks=[a for a in chunks if len(a)]
        while any(len(a)==1 for a in chunks):
            j=next(i for i,a in enumerate(chunks) if len(a)==1)
            k=j-1 if j else 1
            chunks[k]=np.r_[chunks[k],chunks[j]];chunks.pop(j)
        for ids0 in chunks:
            rng.shuffle(ids0);donor[ids0]=np.roll(ids0,1)
    keep=donor>=0;ids=np.flatnonzero(keep)
    assert all(i!=donor[i] and cls[i]==cls[donor[i]] for i in ids)
    pseudo=b[ids]+((gt-b)/scale)[donor[ids]]*scale[ids]
    span=(pseudo[:,2:]-pseudo[:,:2]);center=(pseudo[:,2:]+pseudo[:,:2])/2
    fix=((span<=0)|(span>1)|(pseudo[:,:2]<0)|(pseudo[:,2:]>1)).any(1)
    span=span.clip(1e-6,1.)
    xy=np.clip(center-span/2,0,1-span)
    pseudo=np.c_[xy,xy+span]
    assert (pseudo[:,2:]>pseudo[:,:2]).all() and (pseudo>=0).all() and (pseudo<=1).all()
    return [replace(rows[i],gt=g) for i,g in zip(ids,pseudo)],dict(repaired=int(fix.sum()),excluded=int((~keep).sum()))

class Batch:
    def __init__(self,rows,weights=None):
        a=np.zeros((len(rows),max(len(c.a) for c in rows),8),np.float32)
        for i,c in enumerate(rows):a[i,:len(c.a)]=c.a
        a=torch.from_numpy(a)
        self.b=a[:,:,4:].contiguous();self.family=a[:,:,3].long()
        w=a[:,:,2];s=a[:,:,1]/w.clamp_min(1e-8)
        self.x,self.p,self.q,self.m=features(self.b,s,w,self.family,a[:,0,0].long(),torch.tensor([float(c.small) for c in rows]))
        self.ref=torch.tensor([c.ref.xyxy for c in rows],dtype=torch.float32)
        if weights is not None:
            self.g=torch.from_numpy(np.asarray([c.gt for c in rows],np.float32))
            self.omega=torch.tensor(weights,dtype=torch.float32)
    def stats(self):
        def standard(x):
            sd,mean=torch.std_mean(x,dim=0,unbiased=False)
            return mean,torch.where(sd<1e-7,1.,sd)
        return *standard(self.x[self.m]),*standard(self.p[self.m[:,:,None]&self.m[:,None,:]])
    def normalize(self,stats):
        mu,sd,mu2,sd2=stats
        self.x=torch.where(self.m[:,:,None],(self.x-mu)/sd,0.)
        self.p=torch.where((self.m[:,:,None]&self.m[:,None,:])[...,None],(self.p-mu2)/sd2,0.)
    def delta(self,net,j):
        return net(self.x[j],self.p[j],self.m[j],self.family[j])

def training(rows):
    freq=Counter(c.ref.category for c in rows)
    data=[];omega=[]
    for c in rows:
        weight=freq[c.ref.category]**(-.5)
        data.append(c);omega.append(weight)
        for f in np.unique(c.a[:,3]):
            a=c.a[c.a[:,3]!=f]
            if len(a)>=2:
                data.append(replace(c,a=a,ref=box_at(c.ref,np.average(a[:,4:],axis=0,weights=a[:,1]))))
                omega.append(.5*weight)
    t=Batch(data,omega);stats=t.stats();t.normalize(stats)
    return t,stats

def fit(t,arm,seed,epochs=300):
    torch.manual_seed(seed)
    model=LGF(arm,t.x.shape[-1]);start=time.process_time();wall=time.monotonic()
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    denom=t.omega.sum();size=t.m.sum()*4
    err=0.;bad_train=0;log=[];gradient=[]
    for i in range(epochs+1):
        opt.zero_grad(set_to_none=True)
        loss_sum=0.;ad=0.;n_invalid=0
        for lo in range(0,len(t.x),4096):
            j=slice(lo,lo+4096)
            delta=t.delta(model,j)
            z,_,bad=fuse(t.b[j],t.q[j],delta)
            if i==0:
                err=max(err,float((z.detach()-t.ref[j]).abs().max()))
                assert err<1e-6,err
            reg=(delta.square()*t.m[j,:,None]).sum()/size
            loss=(error(z,t.g[j])*t.omega[j]).sum()/denom+.001*reg
            loss_sum+=float(loss.detach());ad+=float(reg.detach());n_invalid+=int(bad.sum())
            if i<epochs:loss.backward()
        if i in (0,1,50,100,200,epochs):
            log.append(dict(epoch=i,loss=loss_sum,delta_rms=ad**.5,fallback=n_invalid))
        if i==epochs:break
        bad_train+=n_invalid
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        if i in (0,1):gradient.append(float(norm))
        opt.step();schedule.step()
    assert log[-1]['loss']<log[0]['loss'] and ad>0 and gradient[0]>0,(log,gradient)
    return model.eval(),dict(seed=seed,zero_init_max=err,loss=log,first_grad_norm=gradient,
               train_fallback_count=bad_train,train_count=len(t.x)*epochs,
               cpu_s=time.process_time()-start,wall_s=time.monotonic()-wall)

def learners(rows,name,tag,cache):
    kind='W3' if name in ('PERM','LC50','INS') else name
    note={}
    if name=='PERM': rows,note=permute(rows)
    key=f'{tag}_{name}'
    info=cache.setdefault(key,dict(matched=len(rows),perm=note,seeds={}))
    models=[];batch=None
    for seed in range(3):
        path=RESULT/f'{key}_{seed}.pt'
        if path.exists():
            v=torch.load(path,map_location='cpu',weights_only=True)
            stats=v['stats'];net=LGF(kind,len(stats[0]));net.load_state_dict(v['state']);rec=v['rec']
        else:
            if batch is None:batch,stats=training(rows)
            net,rec=fit(batch,kind,seed)
            tmp=path.with_suffix('.tmp')
            torch.save(dict(stats=stats,state=net.state_dict(),rec=rec),tmp);tmp.replace(path)
        info['seeds'][str(seed)]=dict(**rec,sha=sha(path))
        models.append(net.eval());write(RESULT/'train.json',cache)
        print('FIT',key,seed,rec['cpu_s'],rec['loss'][-1],flush=True)
    return models,stats

@torch.no_grad()
def predict(rows,models,stats):
    b=Batch(rows);b.normalize(stats)
    d=torch.stack([b.delta(m,slice(None)) for m in models])
    z,w,bad=fuse(b.b,b.q,d.mean(0))
    seeds=torch.stack([fuse(b.b,b.q,x)[0] for x in d])
    assert torch.isfinite(z).all()
    ref=b.q/b.q.sum(1,keepdim=True)
    kl=(w*(w.clamp_min(1e-12)/ref[:,:,None].clamp_min(1e-12)).log()).sum(1).mean(1)
    # Orientation concordance on ordered within-cluster edge pairs, with ties worth 1/2.
    m=np.array([r.gt is not None for r in rows])
    g=torch.tensor(np.array([r.gt if r.gt is not None else np.zeros(4) for r in rows],np.float32))
    e=(b.b-g[:,None,:]).abs()
    ordered=(e[:,:,None]<e[:,None,:]) & b.m[:,:,None,None] & b.m[:,None,:,None] & torch.tensor(m)[:,None,None,None]
    def concordance(u):
        diff=(u[:,:,None]-u[:,None,:]).expand_as(ordered)[ordered]
        return float((diff>0).sum()+.5*(diff==0).sum()),len(diff)
    return z.numpy(),seeds.numpy(),dict(fallback=int(bad.sum()),count=len(rows),kl_sum=float(kl.sum()),
                 learnt=concordance(w),baseline=concordance(ref[...,None]),delta=concordance(d.mean(0)),
                 mass_error=float((w.sum(1)-1).abs().max()))

