"""Frozen mature-row RoI evidence and paired perturbations; never replace coordinates."""
import torch
from bridge import (normalized_boxes,native_rois,clamp_xyxy,legal_xyxy,require,
                    orig_xyxy,ensure_meta)

SHIFT=.05  # one pre-label proposed dose; subject to separate formal approval
SCORE_LOG_ODDS_CAP=.10
BATCH=96

def _paired_iou(a,b):
    wh=(torch.minimum(a[...,2:],b[...,2:])-torch.maximum(a[...,:2],b[...,:2])).clamp_min(0)
    it=wh.prod(-1)
    a0=(a[...,2:]-a[...,:2]).clamp_min(0).prod(-1)
    b0=(b[...,2:]-b[...,:2]).clamp_min(0).prod(-1)
    return it/(a0+b0-it).clamp_min(1e-15)

def union_rows(names,banks):
    """Dedup exact normalized class/geometry only; restore original scores/IDs."""
    d={};keys=[];local={}
    for p in names:
        ix=[]
        for j,row in enumerate(banks[p]):
            require(len(row)==6 and int(row[0])==row[0] and 0<=int(row[0])<12,'locked pool row format')
            z=tuple(row[:5])
            if z not in d:d[z]=len(keys);keys.append(z)
            ix.append(d[z])
        local[p]=tuple(ix)
    return keys,local

def four_perturb(boxes,meta):
    v=boxes[:,2:]-boxes[:,:2]
    off=torch.stack((v[:,0]*SHIFT,torch.zeros_like(v[:,1])),1)
    offy=torch.stack((torch.zeros_like(v[:,0]),v[:,1]*SHIFT),1)
    shift=torch.stack((off,-off,offy,-offy),1)
    z=boxes[:,None]+shift.repeat(1,1,2)
    clipped=clamp_xyxy(z,meta)
    keep=legal_xyxy(clipped)&(clipped!=boxes[:,None]).any(-1)
    # Clipping may collapse two different perturbations near the boundary.
    for k in range(1,4):
        keep[:,k]&=~(((clipped[:,k:k+1]==clipped[:,:k]).all(-1))&keep[:,:k]).any(-1)
    return clipped,keep,(z!=clipped).any(-1)

def one_roi_row(roi,packet,boxes,labels):
    if not len(boxes):
        return boxes.new_empty(0,13),boxes.new_empty(0,4)
    P=[];B=[];m=packet.meta
    for start in range(0,len(boxes),BATCH):
        z=boxes[start:start+BATCH];y=labels[start:start+BATCH]
        r=native_rois(z)
        with torch.autocast(z.device.type,enabled=False):
            x=roi._bbox_forward(list(packet.features),r)
            c,b=x['cls_score'].float(),x['bbox_pred'].float()
            require(c.shape==(len(z),13) and b.ndim==2 and b.shape[1] in (4,48),'exact 12-way background/coordinate head')
            h,w,*_=ensure_meta(m)
            if b.shape[1]>4:b=b.reshape(-1,12,4)[torch.arange(len(z),device=z.device),y]
            d=roi.bbox_head.bbox_coder.decode(z,b,max_shape=(h,w))
            require(bool(torch.isfinite(c).all()) and bool(legal_xyxy(d).all()),'nonfinite/illegal frozen native response')
        P.append(c);B.append(d)
    return torch.cat(P),torch.cat(B)

@torch.no_grad()
def read_both_pools(roi,packet,pools,*,do_perturb=True,carry=False):
    """Takes a Packet made once by feature_once. No repeated backbone for B/C."""
    names=tuple(pools)
    keys,idx=union_rows(names,pools)
    dev=packet.features[0].device;d=torch.as_tensor(keys,device=dev,dtype=torch.float32).reshape(-1,5)
    labels=d[:,0].long();b=normalized_boxes(d[:,1:5],packet.meta)
    l,p=one_roi_row(roi,packet,b,labels)
    logp=torch.log_softmax(l,dim=1)
    row=torch.arange(len(labels),device=dev)
    current=logp[row,labels]
    competitor=l[:,:12].clone()
    competitor[row,labels]=float('-inf')
    out=dict(original_xyxy=orig_xyxy(b,packet.meta),klass=labels,
             logits=l,foreground_logprob=current,background_logprob=logp[:,12],
             competitor_logits=competitor.amax(1),
             cls_margin_bg=l[row,labels]-l[:,12],
             cls_margin_other=l[row,labels]-competitor.amax(1),
             class_regressed_xyxy=orig_xyxy(p,packet.meta),
             class_regression_d=1-_paired_iou(b,p),
             normalized_edge_movement=(p-b)/(b[:,2:]-b[:,:2]).repeat(1,2))
    if do_perturb:out.update(perturb_from_same_roi(roi,packet,b,labels))
    return (out,idx,(b,labels)) if carry else (out,idx)


@torch.no_grad()
def perturb_from_same_roi(roi,packet,b,labels):
    out={}
    pp,ok,clip=four_perturb(b,packet.meta);i,k=torch.where(ok)
    _,z=one_roi_row(roi,packet,pp[ok],labels[i])
    full=torch.zeros_like(pp);full[i,k]=z
    n=ok.sum(1)
    mu=full.sum(1)/n.clamp_min(1)[:,None]
    eps=(full-mu[:,None]).square()*ok[...,None]
    sd=(eps.sum(1)/n.clamp_min(1)[:,None]).sqrt()
    ratio=(sd/(b[:,2:]-b[:,:2]).repeat(1,2)).mean(1)
    known=n>=2
    out.update(perturb_present=ok,perturb_clip=clip,perturb_count=n,stability_known=known,
               U=torch.where(known,ratio,torch.zeros_like(ratio)),
               D=torch.where(known,1-_paired_iou(b,mu),torch.zeros_like(ratio)),
               mean_regressed_xyxy=orig_xyxy(torch.where(known[:,None],mu,b),packet.meta))
    return out
