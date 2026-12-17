"""Dense POS queries: native ECTransformer and its native DN remain unmodified."""
from contextlib import nullcontext
from types import MethodType

import torch
import torch.nn.functional as F

CAP_QUERIES=16
LOSS_WEIGHT=.25


def choose(memory, shapes, proposals, targets):
    assert memory.shape[0]==len(targets) and memory.shape[1]==sum(h*w for h,w in shapes)
    # The original assignment supplies one owner for each site. Highest foreground
    # per GT; then rank by model foreground, not by GT size, IoU or class.
    offers=[{} for _ in targets]
    offset=[0]
    for h,w in shapes:
        offset.append(offset[-1]+h*w)
    for lev,lineage,raw_score,xyxy in proposals:
        assert len(lineage)==len(raw_score)==len(xyxy)
        for i,((im,q,j),score) in enumerate(zip(lineage,raw_score.float().cpu().tolist())):
            key=(-score,offset[lev]+q,j)
            old=offers[im].get(j)
            if old is None or key<old[0]:
                offers[im][j]=(key,xyxy[i])
    sets=[sorted(m.values(),key=lambda e:e[0])[:CAP_QUERIES] for m in offers]
    return sets


class IsolatedQueries:
    """Second invocation of shared decoder; no tensor contains either native block."""
    cache=None
    def __init__(self, net):
        self.outer=net.decoder
        self.native=self.outer._get_encoder_input
        def remember(this,feats):
            orig=self.native(feats)
            if this.training:
                assert self.cache is None
                self.cache=orig
            return orig
        self.outer._get_encoder_input=MethodType(remember,self.outer)
    def close(self):
        assert self.cache is None
        del self.outer._get_encoder_input
    def __call__(self, proposals, targets):
        mem,shapes=self.cache
        self.cache=None
        Q=self.outer
        assert Q.training and Q.decoder.training
        sets=choose(mem,shapes,proposals,targets)
        n=max(map(len,sets),default=0)
        if n==0:
            return mem.new_zeros((),dtype=torch.float32),0
        assert n<=CAP_QUERIES
        ids=[]; valid=[]; refs=[]; ycls=[]; ybox=[]
        for rows,t in zip(sets,targets):
            pad=n-len(rows)
            ids.append([key[1] for key,_ in rows]+[0]*pad)
            valid.append([True]*len(rows)+[False]*pad)
            rr=[coords for _,coords in rows]
            rr.extend([mem.new_tensor([.375,.375,.625,.625],dtype=torch.float32)]*pad)
            refs.append(torch.stack(rr))
            j=torch.tensor([key[2] for key,_ in rows],device=mem.device,dtype=torch.long)
            ycls.append(t['labels'][j]); ybox.append(t['boxes'][j])
        ix=torch.tensor(ids,device=mem.device)
        valid=torch.tensor(valid,device=mem.device,dtype=torch.bool)
        box=torch.stack(refs).float().clamp(0,1)
        lo,hi=box[...,:2],box[...,2:]
        ref=torch.cat(((lo+hi)*.5,hi-lo),dim=-1).clamp(1e-5,1-1e-5).logit().detach()
        content=mem.detach().gather(1,ix[...,None].expand(-1,-1,mem.shape[-1]))
        # Diagonal only even within auxiliary groups (including dummy slots).
        # Native forward/criterion ran before this. fork_rng restores CPU and
        # CUDA generators so dropout cannot alter later ordinary/DN samples.
        mask=~torch.eye(n,device=mem.device,dtype=torch.bool)
        dev=[mem.device.index] if mem.is_cuda else []
        with torch.random.fork_rng(devices=dev), torch.autocast('cuda',dtype=torch.bfloat16,enabled=mem.is_cuda):
            b,log,*_=Q.decoder(None,content,ref,mem,shapes,Q.dec_bbox_head,Q.dec_score_head,
                    Q.query_pos_head,Q.pre_bbox_head,Q.integral,Q.up,Q.reg_scale,
                    attn_mask=mask,dn_meta=None)
        # Final layer only; existing main/DN losses remain exactly the baseline.
        log=log[-1][valid].float()
        b=b[-1][valid].float()
        trg=torch.cat(ybox).float().detach()
        labels=torch.cat(ycls)
        cls=F.one_hot(labels,num_classes=log.shape[-1]).float()
        pt=(1-cls)+(2*cls-1)*log.sigmoid()
        alpha=.25*cls+.75*(1-cls)
        classification=(alpha*(1-pt).square()*F.binary_cross_entropy_with_logits(log,cls,reduction='none')).sum()
        xy=lambda z:(z[:,:2]-.5*z[:,2:],z[:,:2]+.5*z[:,2:])
        l1,h1=xy(b); l2,h2=xy(trg)
        area=lambda l,h:(h-l).clamp_min(0).prod(1)
        inter=area(torch.maximum(l1,l2),torch.minimum(h1,h2))
        union=(area(l1,h1)+area(l2,h2)-inter).clamp_min(1e-7)
        hull=area(torch.minimum(l1,l2),torch.maximum(h1,h2)).clamp_min(1e-7)
        giou=1-(inter/union-(hull-union)/hull)
        loss=LOSS_WEIGHT*(classification+5*F.l1_loss(b,trg,reduction='sum')+2*giou.sum())/len(b)
        return loss,len(b)
