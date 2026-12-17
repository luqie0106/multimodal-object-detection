"""Confidence-anchored relation decisions on exact geometry; stage A."""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

@dataclass
class Frame:
    rows: list
    anchor: int
    feat: torch.Tensor  # [rows, source, width]; missing must be honest, never guessed
    logits: torch.Tensor
    present: torch.Tensor
    lineage: list
    member_count: list

class Residual(nn.Module):
    def __init__(self,dim=256):
        super().__init__()
        self.proj=nn.ModuleList(nn.Linear(dim+12,48) for _ in range(3))
        self.box=nn.Linear(5+12+3+2,48)
        self.rel=nn.MultiheadAttention(48,4,batch_first=True)
        self.norm=nn.LayerNorm(48)
        self.out=nn.Linear(48,3) # residual logit, admission, duplicate-witness strength
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)

    def forward(self,f,device):
        rows=torch.tensor(f.rows,device=device,dtype=torch.float32)
        anchor=torch.arange(len(rows),device=device)<f.anchor
        base=torch.logit(rows[:,5].clamp(1e-5,1-1e-5))
        feat=f.feat.to(device=device,dtype=torch.float32);c=f.logits.to(device=device,dtype=torch.float32)
        m=f.present.to(device)
        content=torch.stack([h(torch.cat((F.layer_norm(feat[:,j],(feat.shape[-1],)),c[:,j].tanh()),-1))
                             for j,h in enumerate(self.proj)],1)
        support=(content*m[...,None]).sum(1)/m.sum(1,keepdim=True).clamp_min(1)
        member=torch.tensor(f.member_count,device=device,dtype=torch.float32).log1p()
        meta=torch.cat((rows[:,1:6],F.one_hot(rows[:,0].long(),12),m,anchor[:,None],member[:,None]),1)
        x=self.norm(support+self.box(meta))
        x=self.norm(x+self.rel(x[None],x[None],x[None],need_weights=False)[0][0])
        delta,admit,dup=self.out(x).T
        # Fixed bound protects calibrated anchor confidence; verify gains against the real base.
        score=base+2*delta.tanh()
        return score,admit+torch.where(anchor,1.25,-2.),dup,anchor

def overlaps(a,b):
    ca=torch.cat([a[:,:2]-a[:,2:]/2,a[:,:2]+a[:,2:]/2],1)
    cb=torch.cat([b[:,:2]-b[:,2:]/2,b[:,:2]+b[:,2:]/2],1)
    v=(torch.minimum(ca[:,None,2:],cb[None,:,2:])-torch.maximum(ca[:,None,:2],cb[None,:,:2])).clamp_min(0).prod(-1)
    return v/(a[:,2:].prod(-1)[:,None]+b[:,2:].prod(-1)[None,:]-v).clamp_min(1e-10)

def label(frame,gt):
    from scipy.optimize import linear_sum_assignment
    a=torch.tensor(frame.rows,dtype=torch.float64);b=torch.tensor(gt,dtype=torch.float64).reshape(-1,5)
    u=np.zeros(len(a),dtype='float32');d=np.zeros(len(a),dtype=bool)
    if len(b):
        io=overlaps(a[:,1:5],b[:,1:5]).numpy()
        same=(a[:,0,None]==b[None,:,0]).numpy()
        q=(io[...,None]>=np.arange(50,100,5)/100).sum(-1)*same
        rr,cc=linear_sum_assignment(-(q+((q>0)*(.001*io+1e-6*a[:,5,None].numpy()))))
        for r,c in zip(rr,cc):
            if q[r,c]>0:u[r]=q[r,c]/10
        # Match the selected target and label same-class alternatives as competing duplicates.
        # Neither confidence nor a synthetic geometry chooses the positive.
        for r,c in zip(rr,cc):
            if q[r,c]>0:
                d |= (q[:,c]>0)
        d[u>0]=False
    return torch.tensor(u),torch.tensor(d)

def loss_for(head,f,target,device):
    y,d=(x.to(device) for x in target)
    score,admit,dup,anchor=head(f,device)
    pos=y>0
    # Background gradient is controlled; native admission and duplicate losses do not use H data.
    w=torch.where(pos,4.,torch.where(d,1.,.04))
    return ((F.binary_cross_entropy_with_logits(score,y,reduction='none')+
             F.binary_cross_entropy_with_logits(admit,pos.float(),reduction='none')+
             .5*F.binary_cross_entropy_with_logits(dup,d.float(),reduction='none'))*w).sum()/w.sum().clamp_min(1)

@torch.no_grad()
def select(head,f,device='cpu',bypass=False):
    if bypass or not torch.count_nonzero(head.out.weight).item() and not torch.count_nonzero(head.out.bias).item():
        return f.rows[:f.anchor]  # immutable native baseline order, scores and coords
    if not f.rows:return []
    z,a,d,anchor=head(f,device)
    p=z.sigmoid().detach().cpu()
    # Strictly no outsider at init. After training, admission gates native and base
    # candidates symmetrically; compare using calibrated original confidence + residual.
    mask=torch.where(anchor,a>=0,a>0).cpu() & (p>=.001)
    ix=torch.where(mask)[0];ix=ix[torch.argsort(p[ix],descending=True,stable=True)]
    x=torch.tensor(f.rows,dtype=torch.float64)
    score=(d>0).cpu()
    o=overlaps(x[:,1:5],x[:,1:5]) if len(ix) else torch.empty(0,0)
    keep=[]
    for i in ix.tolist():
        if keep:
            same=x[keep,0]==x[i,0]
            # Hard production duplicate guarantee; learned competition can suppress additional
            # near-overlaps. This uses predicted duplicate risk and actual visual relations.
            hit=(o[i,keep]>.70)|((o[i,keep]>.50)&score[i])
            if bool((hit&same).any()):continue
        keep.append(i)
        if len(keep)==100:break
    return [f.rows[i][:5]+[float(p[i])] for i in keep]
