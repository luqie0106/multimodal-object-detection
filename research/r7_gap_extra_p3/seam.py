"""Cold H2 P3 proposal head seam for isolated extra-positive candidate research."""
from copy import deepcopy
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F

P3_WIDTH=128
P3_CELLS=P3_WIDTH**2
LEVELS=((128,128),(64,64),(32,32))
KEEP=300
CLASSES=12

def need(ok,n):
    if not ok:raise ValueError(n)

@dataclass(frozen=True)
class FrozenView:
    feature: torch.Tensor
    anchor: torch.Tensor
    valid: torch.Tensor
    native: object=None

def freeze_parent(model):
    model.eval()
    model.requires_grad_(False)
    return model

@torch.no_grad()
def capture(model,x,*,with_native=False):
    """One original RGB backbone/encoder pass; preserve original decode separately."""
    need(x.ndim==4 and tuple(x.shape[1:])==(3,1024,1024)
         and not model.training and not any(p.requires_grad for p in model.parameters()),
         'require original H2-X freeze / true 1024 three-channel source')
    d=model.decoder
    need(tuple(d.feat_strides)==(8,16,32) and d.eps==.01 and d.num_classes==12,
         'frozen H2 actual config / classes / strides')
    feats=model.forward_features(x)
    if with_native:
        projected=[]; tapped=[]
        def projection(_module,_args,q):
            projected.append(tuple(q.shape[-2:]))
        def score_input(_module,args):
            need(len(args)==1,'native encoder score input drift')
            tapped.append(args[0])
        # Take the exact pre-Top300 memory already computed by original native
        # inference. The observational hooks never replace an input/output.
        hooks=[q.register_forward_hook(projection) for q in d.input_proj]
        hooks.append(d.enc_score_head.register_forward_pre_hook(score_input))
        try:native=d(feats)
        finally:
            for q in hooks:q.remove()
        need(len(tapped)==1,'exact original encoder-score invocation required')
        mem,shape=tapped[0],projected
    else:
        mem,shape=d._get_encoder_input(feats)
        native=None
    need(tuple(tuple(map(int,s)) for s in shape)==LEVELS and tuple(mem.shape[1:])==(21504,256),
         'original row-major projected H2 memory/shape mismatch')
    ac,valid=d._generate_anchors(shape,device=mem.device)
    need(tuple(ac.shape)==(1,21504,4) and tuple(valid.shape)==(1,21504,1),'native anchor ABI')
    c,v=ac[0,:P3_CELLS].detach(),valid[0,:P3_CELLS,0].detach()
    need(bool(torch.isfinite(c[v]).all()) and int(v.sum())==15876,'valid shape, epsilon or row order drift')
    return FrozenView(mem[:,:P3_CELLS].detach(),c,v,native)

class GapP3(nn.Module):
    def __init__(self,model):
        super().__init__()
        d=model.decoder
        need(d.enc_score_head.in_features==256 and d.enc_score_head.out_features==12
             and len(d.enc_bbox_head.layers)==3 and d.enc_bbox_head.layers[-1].out_features==4,'actual native head schema')
        self.score=deepcopy(d.enc_score_head).float().requires_grad_(True)
        self.box=deepcopy(d.enc_bbox_head).float().requires_grad_(True)
        old=tuple(model.parameters())
        need(not set(map(id,old))&set(map(id,self.parameters())),'frozen parent alias')

    def sparse_loss(self,v,b,pos,classes,xyxy,neg):
        """Identical cold objective for both arms: labels at true selected coordinates."""
        dev=v.feature.device
        need(v.feature.shape[1:]==(P3_CELLS,256) and not v.feature.requires_grad,'exact detached H2 pre-Top300 features')
        pos=torch.as_tensor(pos,device=dev,dtype=torch.long)
        neg=torch.as_tensor(neg,device=dev,dtype=torch.long)
        rows=torch.cat((pos,neg))
        need(rows.ndim==1 and len(rows)>0 and len(torch.unique(rows))==len(rows)
             and int(rows.min())>=0 and int(rows.max())<P3_CELLS and bool(v.valid[rows].all()),'unique eligible cell IDs')
        labels=torch.as_tensor(classes,device=dev,dtype=torch.long)
        want=torch.as_tensor(xyxy,device=dev,dtype=torch.float32).reshape(-1,4)
        need(len(labels)==len(pos)==len(want) and (
            len(pos)==0 or bool((labels>=0).all() and (labels<12).all() and (want>=0).all() and
             (want<=1).all() and (want[:,2:]>want[:,:2]).all())), 'verified normalized genuine positive targets only')
        f=v.feature[b,rows].float()
        l=self.score(f); y=torch.zeros_like(l)
        if len(pos):y[torch.arange(len(pos),device=dev),labels]=1.
        num=max(1,len(pos))
        cl=F.binary_cross_entropy_with_logits(l,y,reduction='sum')/num
        reg=l.sum()*0.
        if len(pos):
            geom=torch.cat(((want[:,2:]+want[:,:2])*.5,want[:,2:]-want[:,:2]),-1)
            reg=F.smooth_l1_loss(self.box(f[:len(pos)])+v.anchor[pos],torch.logit(geom.clamp(.0001,.9999)),reduction='sum')/num
        return cl+reg

    @torch.no_grad()
    def export(self,v,b,*,horizontal_reflection=False):
        """Truth-free native proposal branch, one score/class per physical P3 cell."""
        ids=torch.arange(P3_CELLS,device=v.feature.device)[v.valid]
        f=v.feature[b,ids].float()
        p,classes=self.score(f).sigmoid().max(dim=1)
        order=torch.argsort(p,descending=True,stable=True)[:KEEP]
        take,conf=ids[order],p[order]
        bx=(self.box(f[order])+v.anchor[take]).sigmoid()
        x,y,w,h=bx.T
        left,top,right,bottom=(x-w/2).clamp(0,1),(y-h/2).clamp(0,1),(x+w/2).clamp(0,1),(y+h/2).clamp(0,1)
        if horizontal_reflection:left,right=1.-right,1.-left
        good=(right>left)&(bottom>top)&torch.isfinite(conf)
        rows=torch.stack((classes[order],(left+right)/2,(top+bottom)/2,right-left,bottom-top,conf),dim=1)
        need(bool(torch.isfinite(rows[good]).all()), 'invalid serialized candidate')
        return rows[good].cpu(),take[good].cpu()
