"""CAS-R: fixed-seat WBF box refinement from an external frozen P3 map.

No detector query, class/logit change, score gating or proposal deletion.
The auxiliary gains decide coordinates only. The original list remains authoritative.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import roi_align,box_iou,generalized_box_iou_loss

GRID=7
TAU=(.60,.75)
SEATS=32
MIN_SIDE=4
CTX=1.25
STEP=.10
LIMIT=.15
GAIN=.005
EPOCHS=1
SEED=20261218

def legal(box):
    return torch.isfinite(box).all(-1)&(box>=0.).all(-1)&(box<=1.).all(-1)&((box[:,2:]-box[:,:2])>0.).all(-1)

def refine(b,raw):
    wh=b[:,2:]-b[:,:2]
    p=(b+STEP*torch.tanh(raw)*torch.cat((wh,wh),1)).clamp(0,1)
    return torch.where(legal(p)[:,None],p,b)

def align(p3,box):
    assert p3.shape==(1,256,160,160) and box.ndim==2 and box.shape[-1]==4
    c=(box[:,:2]+box[:,2:])*.5;h=(box[:,2:]-box[:,:2])*(CTX*.5)
    crop=torch.cat((c-h,c+h),1).clamp(0,1)
    return roi_align(p3.float(),[crop.float()*1280.],output_size=(GRID,GRID),
                     spatial_scale=1/8,sampling_ratio=2,aligned=True)

class BoxStage(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj=nn.Conv2d(256,16,1)
        self.hidden=nn.Linear(16*GRID*GRID,96)
        self.box=nn.Linear(96,4)
        self.gain=nn.Linear(96,1)
        for layer in (self.box,self.gain):
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
    def forward(self,roi):
        x=F.silu(self.hidden(F.silu(self.proj(roi)).flatten(1)))
        return self.box(x),self.gain(x).squeeze(1)

class Cascade(nn.Module):
    def __init__(self,spatial):
        super().__init__()
        self.spatial=bool(spatial)
        self.first=BoxStage()
        self.second=BoxStage()

    def forward(self,p3,original):
        b=original
        run=[]
        for h in (self.first,self.second):
            f=align(p3,b)
            if not self.spatial: f=f.mean((2,3),keepdim=True).expand_as(f)
            raw,q=h(f)
            p=refine(b,raw.float())
            run.append((b,p,q.float()))
            b=p.detach()
        return run

@torch.no_grad()
def select(run,original):
    # Stage 2 is the sole deployed action. The gate predicts incremental IoU,
    # not class confidence. Retain original on a tie or invalid geometry.
    _,b,q=run[-1]
    wh=original[:,2:]-original[:,:2]
    safe=((b-original).abs()<=LIMIT*torch.cat((wh,wh),1)).all(1)&legal(b)
    ok=safe & (q>GAIN)
    return torch.where(ok[:,None],b,original),ok

@torch.no_grad()
def matches(box,cls,target,tcls):
    if len(target)==0:
        return torch.zeros(len(box),device=box.device),[],torch.full((len(box),),-1,device=box.device,dtype=torch.long)
    mat=box_iou(box,target).masked_fill(cls[:,None]!=tcls[None,:],-1.)
    v,i=mat.max(1)
    return v.clamp_min(0.),mat,i

def diag_iou(a,b):
    inter=(torch.minimum(a[:,2:],b[:,2:])-torch.maximum(a[:,:2],b[:,:2])).clamp_min(0).prod(1)
    union=(a[:,2:]-a[:,:2]).prod(1)+(b[:,2:]-b[:,:2]).prod(1)-inter
    return inter/union.clamp_min(1e-9)

def stage_loss(row,original,cls,tbox,tcls,min_iou):
    b,p,q=row
    v,mat,j=matches(b.detach(),cls,tbox,tcls)
    pos=v>=min_iou
    loss=p.sum()*0.
    if bool(pos.any()):
        target=tbox[j[pos]]
        start=b[pos]
        wh=(start[:,2:]-start[:,:2]).clamp_min(1e-6)
        den=torch.cat((wh,wh),1)
        loss=F.smooth_l1_loss((p[pos]-target)/den,torch.zeros_like(target),beta=.02)+generalized_box_iou_loss(p[pos],target,reduction='mean')
    with torch.no_grad():
        if len(tbox):
            d_new=box_iou(p.detach(),tbox).masked_fill(cls[:,None]!=tcls[None,:],-1).max(1).values.clamp_min(0)
            d_old=box_iou(original,tbox).masked_fill(cls[:,None]!=tcls[None,:],-1).max(1).values.clamp_min(0)
            label=d_new-d_old
        else:
            label=torch.zeros_like(q)
    return loss+2.*F.smooth_l1_loss(q,label,beta=.02),int(pos.sum())

def objective(run,original,cls,tbox,tcls):
    z=[stage_loss(r,original,cls,tbox,tcls,t) for t,r in zip(TAU,run)]
    return sum(v for v,n in z),[n for v,n in z]

def synthetic():
    x=torch.arange(160.).view(1,1,1,160).expand(1,256,160,160).contiguous()/160.
    b=torch.tensor([[.1,.15,.5,.6],[.45,.1,.9,.55]],dtype=torch.float32)
    ro=align(x,b)
    assert torch.all(ro[:,:,:,1:]>ro[:,:,:,:-1]) and torch.all(ro[1]>ro[0])
    m=Cascade(True); old=m(x,b); new,ok=select(old,b)
    assert torch.equal(new,b) and not ok.any() and all(torch.equal(z[1],b) for z in old)
    target=b+torch.tensor([[.015,0, .015,0],[.009,0, .009,0]])
    loss,ns=objective(old,b,torch.tensor([1,0]),target,torch.tensor([1,0]))
    assert ns==[2,2] and torch.isfinite(loss)
    loss.backward()
    assert m.first.box.weight.grad.abs().sum()>0 and m.second.box.weight.grad.abs().sum()>0
