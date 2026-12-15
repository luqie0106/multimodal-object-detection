"""Frozen W0 cluster geometry, no scorer or detector weights in graph."""
import torch
from torch import nn
from torch.nn.functional import one_hot

def iou(a,b):
    lo=torch.maximum(a[...,:2],b[...,:2]); hi=torch.minimum(a[...,2:],b[...,2:])
    inter=(hi-lo).clamp_min(0).prod(-1)
    area=lambda z:(z[...,2:]-z[...,:2]).clamp_min(0).prod(-1)
    return inter/(area(a)+area(b)-inter).clamp_min(1e-16)

def size(b):
    return (b[...,2:]-b[...,:2]).clamp_min(1e-8)[...,[0,1,0,1]]

@torch.no_grad()
def features(b,s,w,family,label,small):
    # b [B,N,4] normalized xyxy, zero w for pads; s is the original score
    mask=w>0; n=mask.sum(1,keepdim=True)
    q=s*w; mass=q/q.sum(1,keepdim=True)
    center=(mass[...,None]*b).sum(1,keepdim=True)
    scale=size(center)
    other=(center-mass[...,None]*b)/(1-mass[...,None]).clamp_min(1e-8)
    d=(b-other)/scale*b.new_tensor([-1.,-1.,1.,1.])
    rel=torch.cat((d,d.abs(),iou(b,other)[...,None]),-1)
    ids=one_hot(family,3).float()
    count=(ids*mask[...,None]).sum(1,keepdim=True); uniq=(count>0).sum(-1)
    std=((mass[...,None]*(b-center).square()).sum(1,keepdim=True)).sqrt()/scale
    shape=scale[:,:,:2].log(); label0=one_hot(label,12)
    global_x=torch.cat((std[:,0],n.log(),uniq,shape[:,0],shape[:,0,:1]-shape[:,0,1:],
                        small[:,None],label0),1)
    log_s=s.clamp_min(1e-8).log()
    rank=(s[:,None,:]>s[:,:,None]).sum(-1)+1
    local=torch.stack(((ids*count).sum(-1),log_s,s/s.amax(1,keepdim=True),mass,rank/n),-1)
    x=torch.cat((rel,global_x[:,None].expand(-1,s.shape[1],-1),local,ids),-1)
    edge=torch.cat((iou(b[:,:,None],b[:,None,:])[...,None],
                    (b[:,:,None]-b[:,None,:])/scale[:,None],
                    (log_s[:,:,None]-log_s[:,None,:])[...,None],
                    (family[:,:,None]==family[:,None,:])[...,None]),-1)
    return x,edge,q,mask

class SAB(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn=nn.MultiheadAttention(64,4,batch_first=True)
        self.ln1=nn.LayerNorm(64); self.ln2=nn.LayerNorm(64)
        self.bias=nn.Sequential(nn.Linear(7,32),nn.GELU(),nn.Linear(32,4))
        self.ff=nn.Sequential(nn.Linear(64,128),nn.GELU(),nn.Linear(128,64))

    def forward(self,y,edge,mask):
        z=self.ln1(y)
        bias=self.bias(edge).permute(0,3,1,2).masked_fill(~mask[:,None,None,:],-torch.inf)
        y=y+self.attn(z,z,z,need_weights=False,attn_mask=bias.flatten(0,1))[0]
        return y+self.ff(self.ln2(y))

class LGF(nn.Module):
    def __init__(self,arm,dim):
        super().__init__(); self.arm=arm
        if arm=='W1':
            self.static=nn.Embedding(3,4); nn.init.zeros_(self.static.weight); return
        if arm=='W4':
            self.proj=nn.Linear(dim,64); self.blocks=nn.ModuleList([SAB(),SAB()])
        else:
            self.phi=nn.Sequential(nn.Linear(dim,64),nn.GELU(),nn.Linear(64,64),nn.GELU())
            self.psi=nn.Sequential(nn.Linear(192,64),nn.GELU())
        self.out=nn.Linear(64,1 if arm=='W2' else 4)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self,x,pair,mask,f):
        if self.arm=='W1': return self.static(f)
        if self.arm=='W4':
            y=self.proj(x)
            for block in self.blocks:y=block(y,pair,mask)
        else:
            v=self.phi(x)
            avg=(v*mask[...,None]).sum(1)/mask.sum(1,keepdim=True)
            mx=v.masked_fill(~mask[...,None],-torch.inf).amax(1)
            y=self.psi(torch.cat((v,avg[:,None].expand_as(v),mx[:,None].expand_as(v)),2))
        return self.out(y).expand(-1,-1,4)

def fuse(box,q,delta,mapped=None):
    # M: learned only within the mapped mass; U fixed even for edge-specific weights.
    fixed=q/q.sum(1,keepdim=True)
    mask=q>0 if mapped is None else (q>0)&mapped
    active=mask.sum(1)>=2
    mask=torch.where(active[:,None],mask,q>0)
    shifted=q.clamp_min(1e-20).log()[...,None]+delta
    dyn=shifted.masked_fill(~mask[...,None],-torch.inf).softmax(1)
    weights=torch.where(mask[...,None],dyn*(fixed*mask).sum(1)[:,None,None],fixed[...,None])
    weights=torch.where(active[:,None,None],weights,fixed[...,None])
    z=(weights*box).sum(1)
    bad=(z[:,2:]<=z[:,:2]).any(-1)
    weights=torch.where(bad[:,None,None],fixed[...,None],weights)
    return (weights*box).sum(1),weights,bad

def error(z,g): return 1-iou(z,g)+((z-g).abs()/size(g)).sum(-1)

def smoke():
    torch.manual_seed(0); torch.set_num_threads(1)
    b=torch.tensor([[[.25,.20,.60,.50],[.26,.21,.61,.52],[.24,.18,.58,.51]]])
    x,p,q,m=features(b,torch.tensor([[.74,.88,.65]]),torch.tensor([[2.,4.,4.]]),torch.arange(3)[None],torch.tensor([2]),torch.tensor([0.]))
    ref=(q[...,None]*b).sum(1)/q.sum(1,keepdim=True)
    out={}
    for arm in ['W1','W2','W3','W4']:
        net=LGF(arm,x.size(2)); opt=torch.optim.AdamW(net.parameters(),lr=.002)
        losses=[]
        for step in range(3):
            d=net(x,p,m,torch.arange(3)[None])
            z,w,bad=fuse(b,q,d)
            if not step: assert (z-ref).abs().max()<1e-6
            loss=error(z,b[:,1]).mean()+.001*d.square().mean()
            opt.zero_grad();loss.backward()
            assert not bad.any() and torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)>0
            if step and arm=='W4':
                assert all(layer.bias[0].weight.grad.abs().sum()>0 for layer in net.blocks)
            opt.step(); losses.append(float(loss.detach()))
        assert losses[-1]<losses[0] and d.abs().max()>0
        z,w,bad=fuse(b,q,d,torch.tensor([[True,True,False]]))
        assert (w.sum(1)-1).abs().max()<1e-6 and (w[:,2]-q[:,2]/q.sum()).abs().max()<1e-6
        out[arm]=dict(loss=losses,parameters=sum(p.numel() for p in net.parameters()))
    print(out)
if __name__=='__main__': smoke()
