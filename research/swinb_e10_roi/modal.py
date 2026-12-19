"""Conditional M: same sealed RGB ROI geometry and samples, fixed luminance/IR twins."""
import copy
from collections import defaultdict
import torch
from torch import nn
import torch.nn.functional as F
from bridge import require,ensure_meta

PATCH=64
RATIO=1.5
NCLS=13

def metadata_gate(authorization,ready_b):
    """Do not arm M off an assumed, incomplete, in-domain or unapproved B."""
    require(authorization['independently_approved'] is True and
      ready_b['scope']=='B_FORMAL_H600_SEALED_HYBRID_U' and ready_b['U_head_sha256']==authorization['U_head_sha256']
      and ready_b['mixed_candidates_exact'] is True and ready_b['held_out_success'] is True and
      authorization['paired_pixel_registration_verified'] is True and
      ready_b['produced_source']=='Swin-B_E10_Q32_ATSS_RPN','M requires reviewed usable held-out B and registered ROI data')

def same_crop(raw,boxes,meta):
    """One shared sampling grid, nearest image identity in normalized edge convention."""
    h,w,oh,ow=ensure_meta(meta)
    require(raw.shape==(2,1,oh,ow) and torch.is_floating_point(raw)
      and bool(torch.isfinite(raw).all()),'both actual paired grayscale planes registered to RGB original')
    require(boxes.ndim==2 and boxes.shape[1]==4 and bool((boxes[:,2:] > boxes[:,:2]).all()),'nondegenerate fixed sampled proposals')
    if len(boxes)==0:return raw.new_empty(2,0,2,PATCH,PATCH)
    c=(boxes[:,:2]+boxes[:,2:])/2
    span=(boxes[:,2:]-boxes[:,:2])*RATIO
    offs=(torch.arange(PATCH,device=boxes.device,dtype=boxes.dtype)+.5)/PATCH-.5
    gx=(c[:,0,None]+span[:,0,None]*offs[None])/w
    gy=(c[:,1,None]+span[:,1,None]*offs[None])/h
    if meta['flip']:gx=1-gx
    g=torch.stack((gx[:,None,:].expand(-1,PATCH,-1),gy[:,:,None].expand(-1,-1,PATCH)),dim=-1)
    lower=g.new_tensor((.5/ow,.5/oh));upper=1-lower
    mask=((g>=lower)&(g<=upper)).all(-1)
    # Chunked callers preserve source geometry; both see the same mask and pad.
    # Flatten grid into one output row-major canvas per modality to avoid
    # materializing N copies of the full image.
    G=(2*g-1).view(1,len(boxes)*PATCH,PATCH,2).expand(2,-1,-1,-1)
    v=F.grid_sample(raw,G,mode='bilinear',padding_mode='zeros',align_corners=False).reshape(2,len(boxes),PATCH,PATCH)
    val=[]
    for a in v:
        samples=[]
        for i,u in enumerate(a):
            available=u[mask[i]]
            require(available.numel()>=16,'insufficient shared valid crop support; no modality fallback')
            mid=available.median()
            sd=(available-mid).abs().median().clamp_min(1e-5)*1.4826
            u=((u-mid)/sd).clamp(-6,6)*mask[i]
            samples.append(torch.stack((u,mask[i].to(u.dtype)),0))
        val.append(torch.stack(samples))
    return torch.stack(val)

class Branch(nn.Module):
    def __init__(self):
        super().__init__()
        sizes=(2,16,32,64)
        net=[]
        for c,d in zip(sizes,sizes[1:]):
            net += [nn.Conv2d(c,d,3,stride=2,padding=1),nn.GroupNorm(4 if d==16 else 8,d),nn.SiLU()]
        self.conv=nn.Sequential(*net)
        self.aux=nn.Linear(64,NCLS)
        self.delta=nn.Linear(64,NCLS)
        nn.init.zeros_(self.delta.weight);nn.init.zeros_(self.delta.bias)
    def forward(self,patch,rgb_logits):
        require(rgb_logits.ndim==2 and rgb_logits.shape[1]==NCLS and len(patch)==len(rgb_logits)
             and not rgb_logits.requires_grad and patch.shape[1:]==(2,PATCH,PATCH),'only frozen aligned native logits')
        feat=self.conv(patch).mean(dim=(-2,-1))
        return self.aux(feat),rgb_logits+self.delta(feat)

def paired_branches(seed,device):
    with torch.random.fork_rng():
        torch.random.default_generator.manual_seed(seed)
        B=Branch()
    R,I=B.to(device),copy.deepcopy(B).to(device)
    require({p.data_ptr() for p in R.parameters()}.isdisjoint({p.data_ptr() for p in I.parameters()}),'equal but independent modality twins')
    return {'RGB':R,'IR':I}

def loss_same_samples(mod,pair,rgb_logits,labels):
    require(labels.ndim==1 and len(labels)>0 and bool(((labels>=0)&(labels<NCLS)).all()),'legal native fg/bg labels')
    out={}
    for i,k in enumerate(('RGB','IR')):
        p,s=mod[k](pair[i],rgb_logits)
        out[k]=F.cross_entropy(p,labels)+F.cross_entropy(s,labels)
    return out

def cross_scene_mapping(rows):
    """A fixed score-blind, class/size-binned eval-only cyclic content control."""
    by=defaultdict(list)
    for i,q in enumerate(rows):by[q['class'],q['area_bin']].append((q['scene'],q['stem'],q['row_id'],i))
    out=list(range(len(rows)))
    for v in by.values():
        v=sorted(v)
        if len({a[0] for a in v})<2:continue
        L=len(v);sz=max(sum(a[0]==s for a in v) for s in {a[0] for a in v})
        if 2*sz>L:continue
        for k,a in enumerate(v):
            b=v[(k+sz)%L]
            require(a[0]!=b[0],'cross-scene or explicit unsupported bin')
            out[a[3]]=b[3]
    return out
