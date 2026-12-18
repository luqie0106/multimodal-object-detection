"""Generate and retain geometry as competing hypotheses, on frozen expert rows."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from setfusion import CLASSES, SOURCES, SetFuse, _fetch, neighborhood, pair_iou, refined

IOUS=(.75,.80,.85,.90,.95)


def ordered_probability(logits):
    logits=logits.float()
    decreasing=torch.cat((logits[...,:1],logits[...,:1]-F.softplus(logits[...,1:]).cumsum(-1)),-1)
    return decreasing, decreasing.sigmoid()


class PreserveSet(SetFuse):
    def __init__(self, dim=64, k=8):
        super().__init__(dim,k)
        del self.iou_head
        self.raw_quality=nn.Linear(dim,5)
        self.generated_quality=nn.Linear(dim+4,5)
        self.link=nn.Sequential(nn.Linear(2*dim+5,32),nn.GELU(),nn.Linear(32,1))

    def forward(self, box, score, label, source, feature, valid, seen):
        if box.dtype!=torch.float64:
            raise ValueError('exact native coordinates must enter as float64')
        ss=source.clamp(0,SOURCES-1)
        geometry=box.float()
        m=torch.cat((geometry,score.float()[...,None],F.one_hot(label.clamp(0,CLASSES-1),CLASSES),
                     F.one_hot(ss,SOURCES),seen[...,None]),-1).float()
        x=self.metadata(m)
        f=F.normalize(feature.float(),dim=-1,eps=1e-8)
        for s,proj in enumerate(self.projections):
            x=x+proj(f)*(seen&valid&(ss==s))[...,None].to(x.dtype)
        x=self.norm(x)
        idx,edge_mask,relative=neighborhood(geometry,ss,valid,self.k)
        q=self.q(x)[:,:,None]
        k=_fetch(self.kproj(x),idx)
        y=_fetch(x,idx)
        assoc=self.link(torch.cat(((y-x[:,:,None]).abs(),y*x[:,:,None],relative.abs()),-1)).squeeze(-1).float()
        bias=F.logsigmoid(assoc)
        bias=torch.cat((torch.zeros_like(bias[...,:1]),bias[...,1:]),-1)
        attn=((q*k).sum(-1).float()/x.shape[-1]**.5+self.edge(relative).squeeze(-1).float()+bias)
        attn=attn.masked_fill(~edge_mask,-torch.inf).softmax(-1)
        z=self.norm2(x+self.project((attn[...,None].to(x.dtype)*_fetch(self.v(x),idx)).sum(-2)))
        z=z+self.ff(z)
        adjusted=refined(geometry,self.delta(z))
        raw_logit,raw_p=ordered_probability(self.raw_quality(z))
        gen_logit,gen_p=ordered_probability(self.generated_quality(torch.cat((z,adjusted-geometry),-1)))
        return dict(native=box, generated=adjusted, cls=self.klass(z).float(),
                    quality_logit=torch.stack((raw_logit,gen_logit),-2),
                    quality=torch.stack((raw_p,gen_p),-2), link=assoc,
                    edge_idx=idx, edge_valid=edge_mask, valid=valid,
                    cross_mass=(attn[...,1:].sum(-1)*valid).sum()/valid.sum().clamp_min(1))


def quality_targets(iou):
    thresholds=iou.new_tensor(IOUS)
    return ((iou[...,None]-thresholds)/.04+.5).clamp(0,1)


def objective(out, targets, *, keep_detail=False):
    """One Hungarian per image/seed across the two paired box hypotheses."""
    from scipy.optimize import linear_sum_assignment

    valid=out['valid']
    if not valid.any():
        raise ValueError('no candidates')
    bsz,n=valid.shape
    owner=torch.full((bsz,n),-1,dtype=torch.long,device=valid.device)
    labels=torch.full_like(owner,CLASSES)
    qt=torch.zeros_like(out['quality'])
    total=out['generated'].sum()*0
    gl=gg=total
    wins=[0,0];nmatch=0;records=[]
    for b,(gt,cls) in enumerate(targets):
        ix=valid[b].nonzero(as_tuple=True)[0]
        if not len(gt) or not len(ix):
            continue
        native=out['native'][b,ix].float()
        gen=out['generated'][b,ix]
        with torch.no_grad():
            ri,rg=pair_iou(native,gt)
            gi,g=pair_iou(gen,gt)
            p=out['cls'][b,ix].softmax(-1)
            class_cost=-2*p[:,cls]
            native_cost=5*torch.cdist(native,gt,p=1)+2*(1-rg)+class_cost
            gen_cost=5*torch.cdist(gen,gt,p=1)+2*(1-g)+class_cost
            i,j=linear_sum_assignment(torch.minimum(native_cost,gen_cost).detach().cpu().numpy())
            i=torch.as_tensor(i,device=ix.device)
            j=torch.as_tensor(j,device=ix.device)
            labels[b,ix[i]]=cls[j]
            # Unmatched seeds with actual geometry support still teach quality
            # and association. Their classification remains background.
            best,nearest=ri.max(-1)
            witness=torch.where(best>=.50,nearest,-1)
            witness[i]=j
            owner[b,ix]=witness
            observed=(witness>=0).nonzero(as_tuple=True)[0]
            gt_idx=witness[observed]
            pious=torch.stack((ri[observed,gt_idx],gi[observed,gt_idx]),-1)
            qt[b,ix[observed]]=quality_targets(pious)
            # Tie handling only for the diagnostic kind counts; no selection
            # preference and no effect on gradients/matching.
            r,gc=native_cost[i,j],gen_cost[i,j]
            gen_win=(gc<r)|((gc==r)&(((i+b)%2)==1))
            ng=int(gen_win.sum())
            wins[0]+=len(i)-ng;wins[1]+=ng
            nmatch+=len(i)
            if keep_detail:
                records.append(dict(seeds=ix[i].tolist(),gt=j.tolist(),owners=witness.tolist()))
        # Warm start new boxes even when a raw box wins. Coordinates of the
        # real native alternative are never turned into trainable weights.
        _,gmatch=pair_iou(gen[i],gt[j])
        gl=gl+F.l1_loss(gen[i],gt[j],reduction='sum')
        gg=gg+(1-gmatch.diagonal()).sum()
    ce=F.cross_entropy(out['cls'][valid],labels[valid],reduction='none')
    weights=torch.where(labels[valid]==CLASSES,.04,1.)
    classification=(ce*weights).sum()/weights.sum()
    qw=torch.where(owner[valid]>=0,1.,.04)
    qce=F.binary_cross_entropy_with_logits(out['quality_logit'][valid],qt[valid],reduction='none').mean((1,2))
    quality=(qce*qw).sum()/qw.sum()
    peer=_fetch(owner[...,None],out['edge_idx']).squeeze(-1)
    known=out['edge_valid']&(peer>=0)&(owner[...,None]>=0)
    known[...,:1]=False
    links=(peer==owner[...,None]).float()
    if known.any():
        c=F.binary_cross_entropy_with_logits(out['link'][known],links[known],reduction='none')
        lk=links[known]
        npos,nneg=lk.sum(),(1-lk).sum()
        positive=c[lk>0].sum()/npos.clamp_min(1)
        negative=c[lk==0].sum()/nneg.clamp_min(1)
        association=(positive+negative)/((npos>0).int()+(nneg>0).int())
    else:
        association=out['link'].sum()*0
    return dict(loss=classification+quality+.5*association+(5*gl+2*gg)/max(1,nmatch),
                classification=classification,quality=quality,association=association,
                bbox_l1=gl/max(1,nmatch),bbox_giou=gg/max(1,nmatch),
                matches=nmatch,matching_hypothesis=wins,known_links=int(known.sum()),
                positive_links=int(links[known].sum()),details=records,
                **({'targets':qt,'owners':owner} if keep_detail else {}))


@torch.no_grad()
def select(out,b,limit=100):
    # Shared class per instance seed, ordinal quality per geometry hypothesis.
    valid=out['valid'][b]
    native,gen=out['native'][b],out['generated'][b]
    n=len(native)
    joint=torch.stack((native,gen.to(native.dtype)),1).reshape(-1,4)
    cls=out['cls'][b].softmax(-1)
    cl_score,label=cls[:,:CLASSES].max(-1)
    score=(cl_score[:,None]*(.50+.50*out['quality'][b].mean(-1))).reshape(-1)
    ii=torch.arange(n,device=valid.device)[:,None].expand(n,2).reshape(-1)
    origin=torch.arange(2,device=valid.device)[None,:].expand(n,2).reshape(-1)
    labels=label[ii]
    allowed=valid[ii]&(cls.argmax(-1)[ii]!=CLASSES)&(score>=.001)
    counter=lambda mask:[int((mask&(origin==s)).sum()) for s in (0,1)]
    rows=torch.cat((labels[:,None].to(native.dtype),joint,score[:,None].to(native.dtype)),-1)
    active=allowed.nonzero(as_tuple=True)[0]
    tie=(origin[active]+ii[active])%2
    active=active[tie.argsort(stable=True)]
    active=active[score[active].argsort(descending=True,stable=True)]
    active_seed=ii[active]
    # Model association is kept separate from class and ordinal quality. A
    # learned link cannot remove a pair without class and geometric support.
    allowed_edge=out['edge_valid'][b].clone()
    allowed_edge[:,:1]=False
    relation=torch.zeros((n,n),device=native.device,dtype=torch.bool)
    nz=(allowed_edge&(out['link'][b].sigmoid()>=.50)).nonzero(as_tuple=True)
    relation[nz[0],out['edge_idx'][b][nz]]=True
    relation=relation|relation.T
    iou,_=pair_iou(joint[active].float(),joint[active].float())
    same_seed=active_seed[:,None]==active_seed[None,:]
    same_class=labels[active][:,None]==labels[active][None,:]
    linked=relation[active_seed[:,None],active_seed[None,:]]&(iou>.50)
    conflict=same_seed|(same_class&((iou>.70)|linked))
    # One transfer, no per-pair CUDA synchronization. Stable original scores are
    # not changed by the selector. A later lower-scoring alternative from
    # a seed can survive if the higher-scoring one was rejected elsewhere.
    conf=conflict.cpu().numpy()
    kept=[];n_seed=n_geometry=n_link=0;tried=0
    for i in range(len(active)):
        if len(kept)==limit:
            break
        tried+=1
        rivals=[j for j in kept if conf[i,j]]
        if not rivals:
            kept.append(i)
        else:
            # Split attribution below after the one CPU-side greedy pass.
            n_seed+=1
    chosen=active[torch.as_tensor(kept,dtype=torch.long,device=active.device)]
    # Exact counts by first violated contract using batched indices; keep
    # diagnostic order outside scientific scoring.
    if n_seed:
        trace=[]
        seen_i=[]
        for i in range(tried):
            if i in kept:
                seen_i.append(i)
            else:
                trace.append((i,next(j for j in seen_i if conf[i,j])))
        uv=torch.as_tensor(trace,dtype=torch.long,device=active.device)
        u,v=uv[:,0],uv[:,1]
        sd=same_seed[u,v]
        gd=(~sd)&(iou[u,v]>.70)
        n_seed,n_geometry,n_link=int(sd.sum()),int(gd.sum()),int((~sd&~gd).sum())
    chosen_mask=torch.zeros_like(allowed);chosen_mask[chosen]=True
    return dict(rows=rows[chosen],kind=origin[chosen],seed=ii[chosen],
                audit=dict(gate_allowed=counter(allowed),selected=counter(chosen_mask),
                           duplicates=dict(same_seed=n_seed,geometry=n_geometry,learned_link=n_link),
                           skipped_by_top100=len(active)-tried,
                           gate_excluded=counter(valid[ii]&~allowed)))


@torch.no_grad()
def assist(native, proposal, *, enabled=True, protect=92):
    """Protect native row values; report actual native-tail replacement."""
    learned, origin=proposal['rows'],proposal['kind']
    if not enabled or len(learned)==0:
        return dict(rows=native.clone(),added=[0,0],displaced=0,duplicates=0,passthrough=True)
    if native.dtype!=torch.float64 or learned.dtype!=native.dtype:
        raise ValueError('active assist requires float64 REF and exact source proposals')
    old=[r for r in native[:protect]]
    tags=[-1]*len(old)
    tail=native[protect:]
    mids=torch.cat((tail,learned),0)
    incoming=torch.cat((torch.full((len(tail),),-1,device=origin.device),origin))
    pair,_=pair_iou(torch.cat((native[:protect],mids),0)[:,1:5].float(),
                    torch.cat((native[:protect],mids),0)[:,1:5].float())
    all_rows=torch.cat((native[:protect],mids),0)
    allow=(all_rows[:,0,None]==all_rows[None,:,0])&(pair>.70)
    are_new=torch.cat((torch.zeros(len(old),dtype=torch.bool,device=origin.device),incoming>=0))
    block=(allow&(are_new[:,None]|are_new[None,:])).cpu().numpy()
    kept=list(range(len(old)));dup=0
    start=len(old)
    for j in mids[:,-1].argsort(descending=True,stable=True).tolist():
        if len(kept)>=100:
            break
        if any(block[start+j,v] for v in kept):
            dup+=1
            continue
        kept.append(start+j)
        tags.append(int(incoming[j]))
    picks=torch.as_tensor(kept,dtype=torch.long,device=all_rows.device)
    return dict(rows=all_rows[picks],added=[tags.count(0),tags.count(1)],
                displaced=len(native)-tags.count(-1),duplicates=dup,passthrough=not any(t>=0 for t in tags))
