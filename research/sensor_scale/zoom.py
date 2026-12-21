"""Point-conditioned detection from raw luminance. A single training serves all three views."""
from points import HERE,DATA,train,val,labels,np,cv2,json,gzip,sys,time,resource
import torch
from torch import nn
from torch.nn import functional as F

K=40
FOV=2.5
axes=['mask','shift','real']
grid=((np.arange(K,dtype=np.float32)+.5)/K-.5)*FOV

def view(im,point):
    # Normalized sampling to pixel centers, no label or painted frame at inference.
    x,y,w,h=np.asarray(point,dtype=np.float32).T
    u=(x[:,None,None]+w[:,None,None]*grid[None,None,:])*im.shape[1]-.5
    v=(y[:,None,None]+h[:,None,None]*grid[None,:,None])*im.shape[0]-.5
    u,v=np.broadcast_arrays(u,v)
    return cv2.remap(im,u.reshape(-1,K),v.reshape(-1,K),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(-1,K,K)


def data():
    rng=np.random.default_rng(46)
    X,Y=[],[]
    for p in train:
        boxes=labels(p)
        if not boxes:
            continue
        g=np.array([b.xywh for b in boxes])
        im=cv2.imread(str(DATA/'visible'/p.name),0)
        for it in range(4):
            delta=np.clip(rng.normal(0,.13,(len(g),2)),-.32,.32)
            scale=np.exp(np.clip(rng.normal(0,.29,(len(g),2)),-.53,.53))
            xy=g[:,:2]+delta*g[:,2:]
            wh=g[:,2:]*scale
            z=(g[:,:2]-xy)/(wh*FOV)+.5
            a=g[:,2:]/(2*wh*FOV)
            keep=((z-a>=0)&(z+a<=1)).all(1)
            if keep.any():
                X.append(view(im,np.c_[xy,wh][keep]))
                Y.append(np.c_[[b.category for b in boxes],z-a,z+a][keep])
        # Negatives use the same image and support sizes. Never use holdout peaks.
        xy=rng.random((len(g)*2,2))
        wh=np.repeat(g[:,2:],2,axis=0)
        far=(np.abs(xy[:,None]-g[None,:,:2])>(g[None,:,2:]+wh[:,None])*.5).any(2).all(1)
        if far.any():
            X.append(view(im,np.c_[xy,wh][far]))
            Y.append(np.tile([12,0,0,0,0],(int(far.sum()),1)))
    return torch.from_numpy(np.concatenate(X)),torch.from_numpy(np.concatenate(Y)).float()


class Crop(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual=nn.Sequential(nn.Conv2d(1,12,3,padding=1),nn.BatchNorm2d(12),nn.ReLU(),
            nn.Conv2d(12,24,3,stride=2,padding=1),nn.BatchNorm2d(24),nn.ReLU(),
            nn.Conv2d(24,32,3,stride=2,padding=1),nn.BatchNorm2d(32),nn.ReLU(),
            nn.Conv2d(32,48,3,padding=1),nn.BatchNorm2d(48),nn.ReLU())
        self.fc=nn.Sequential(nn.Linear(48*5*5,160),nn.ReLU(),nn.Linear(160,13+4*K))

    def forward(self,x):
        x=x.float().unsqueeze(1)/255.
        x=(x-x.mean((2,3),keepdim=True))/(x.std((2,3),keepdim=True)+.05)
        z=self.fc(F.avg_pool2d(self.visual(x),2).flatten(1))
        return z[:,:13],z[:,13:].reshape(-1,4,K)


def fit():
    torch.manual_seed(46)
    x,y=data()
    print('train',len(x),int((y[:,0]<12).sum()),flush=True)
    net=Crop().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    stats=[]
    before=net.fc[-1].weight.detach().clone()
    for it in range(8):
        opt.param_groups[0]['lr']=.002*(.1+.9*(1+np.cos(np.pi*it/8))/2)
        losses=[]
        for idx in torch.randperm(len(y)).split(128):
            t=y[idx]
            p=t[:,0]<12
            c,r=net(x[idx])
            # One bin per side; auxiliary expectation loss restricts diffuse solutions.
            u=t[p,1:]*K
            q=r[p]
            mu=(q.softmax(-1)*(torch.arange(K)+.5)).sum(-1)
            l=F.cross_entropy(c,t[:,0].long())+F.cross_entropy(q.flatten(0,1),u.long().clamp(max=K-1).flatten())+.25*F.l1_loss(mu,u)
            opt.zero_grad(set_to_none=True)
            assert torch.isfinite(l)
            l.backward()
            nn.utils.clip_grad_norm_(net.parameters(),5,error_if_nonfinite=True)
            opt.step()
            if it==0 and not losses:
                update=(net.fc[-1].weight.detach()-before).norm().item()
                assert update>0
            losses.append(l.item())
        stats.append([it+1,len(losses),np.mean(losses)])
        print('epoch',stats[-1],round(time.process_time(),2),flush=True)
    torch.save(net.state_dict(),HERE/'zoom.pt')
    return dict(samples=len(y),positives=int((y[:,0]<12).sum()),loss=stats,first_update=update)


@torch.inference_mode()
def export():
    net=Crop().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(HERE/'zoom.pt',weights_only=True,map_location='cpu'),strict=True)
    net.eval()
    with gzip.open(HERE/'predictions.json.gz') as fp:
        pred=json.load(fp)
    bank={k:{} for k in axes}
    raw={k:0 for k in axes}
    for i,p in enumerate(val):
        im=cv2.imread(str(DATA/'visible'/p.name),0)
        for k in axes:
            # All three inputs are the same pre-NMS point identities. No A inputs.
            rows=np.asarray(pred[k][p.stem])
            cls=rows[:,0].astype(int)
            q=rows[:,1:5]
            patch=view(im,q)
            c,r=net(torch.from_numpy(patch))
            assert torch.isfinite(c).all() and torch.isfinite(r).all()
            scores=np.sqrt(c.softmax(-1)[np.arange(len(cls)),cls].numpy()*rows[:,-1])
            edge=(r.softmax(-1)*(torch.arange(K)+.5)).sum(-1).numpy()/K-.5
            a=q[:,:2]+edge[:,:2]*q[:,2:]*FOV
            b=q[:,:2]+edge[:,2:]*q[:,2:]*FOV
            a,b=np.clip(a,0,1),np.clip(b,0,1)
            valid=((b-a)>0).all(1)&(scores>=.001)
            raw[k]+=len(cls)
            bank[k][p.stem]=[[int(cat),*box,sc] for cat,box,sc in zip(cls[valid],np.c_[(a+b)/2,b-a][valid],scores[valid])]
        if i%100==99:
            print('images',i+1,round(time.process_time(),2),flush=True)
    with gzip.open(HERE/'zoom.json.gz','wt',compresslevel=2) as fp:
        json.dump(bank,fp,separators=(',',':'),allow_nan=False)
    return dict(points=raw,retained={k:sum(map(len,b.values())) for k,b in bank.items()})


if __name__=='__main__':
    start=time.monotonic()
    out={}
    if sys.argv[1]=='fit':
        out.update(fit())
    out.update(export())
    out.update(cpu_s=time.process_time(),wall_s=time.monotonic()-start,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (HERE/'zoom-fit.json').write_text(json.dumps(out,indent=1)+'\n')
