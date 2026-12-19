"""Scoped Swin-B E10 image/ROI interface; all menus are label-free."""
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
import hashlib
import torch

E10_SHA='8d6cbb8eecae731b3bd973aaf48d8919d8bc5a0ecdfb3900bc982f9bbc251ebc'
E10_BYTES=504441400
H600_SHA='1a6bf43a5483a918e96246600bc5beaadae40c9defa7779a2d517bf696ce7657'
TRAIN_SHA='c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694'
BTRAIN='5a6b553c7044417ef49a14a8bfcd00b6f189847a'
VISUAL='427da405776f422c1013e39a2acde05d00775566'
NCLS=12


def require(ok,msg):
    if not ok:raise ValueError(msg)

def strictzip(*seq):
    require(len({len(x) for x in seq})<=1,'paired cardinality mismatch')
    return zip(*seq)

def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as io:
        for b in iter(lambda:io.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def ensure_meta(meta):
    h,w=map(int,meta['img_shape'][:2])
    oh,ow=map(int,meta['ori_shape'][:2])
    require(h>0 and w>0 and ow>0 and oh>0 and (h,w)==tuple(meta['pad_shape'][:2])
         ==tuple(meta['batch_input_shape']),'exact unpadded 1024-area B geometry')
    require(meta.get('flip_direction') in (None,'horizontal'),'unexpected native flip')
    return h,w,oh,ow

def check_pack(image,meta):
    h,w,oh,ow=ensure_meta(meta)
    require(image.ndim==4 and tuple(image.shape)==(1,3,h,w),'native image tensor/meta identity')
    return h,w,oh,ow

def native_rois(boxes):
    require(boxes.ndim==2 and boxes.shape[1]==4,'one image ROI, resized XYXY only')
    return torch.cat((boxes.new_zeros((len(boxes),1)),boxes.float()),1)

def clamp_xyxy(b,meta):
    h,w,_,_=ensure_meta(meta)
    z=b[..., :4].float().clone()
    z[...,0::2].clamp_(0,w)
    z[...,1::2].clamp_(0,h)
    return z

def legal_xyxy(z):
    return torch.isfinite(z).all(-1) & (z[...,0]<z[...,2]) & (z[...,1]<z[...,3])

def normalized_boxes(rows,meta):
    """Frozen pool input uses normalized original cxcywh, never resized XYXY."""
    h,w,_,_=ensure_meta(meta)
    xy,wh=rows[...,:2].float(),rows[...,2:4].float()
    q=torch.cat((xy-wh/2,xy+wh/2),-1)
    if meta['flip']:
        q=q[..., [2,1,0,3]].clone()
        q[...,0::2]=1-q[...,0::2]
    q=q*q.new_tensor((w,h,w,h))
    a=clamp_xyxy(q,meta)
    require(bool(legal_xyxy(a).all()),'invalid existing fixed-row ROI')
    return a

def orig_xyxy(rows,meta):
    h,w,oh,ow=ensure_meta(meta)
    y=rows.float().clone()
    if meta['flip']:
        y=y[..., [2,1,0,3]].clone()
        y[...,0::2]=w-y[...,0::2]
    return y*y.new_tensor((ow/w,oh/h,ow/w,oh/h))

def exported_rows(det,labels,meta):
    q=orig_xyxy(det[:,:4],meta)
    _,_,oh,ow=ensure_meta(meta)
    z=q/q.new_tensor((ow,oh,ow,oh))
    require(len(z)==len(labels) and bool(legal_xyxy(z).all()) and
         bool(((labels>=0)&(labels<NCLS)).all()) and bool(torch.isfinite(det).all()),'native decoded identity')
    z=torch.cat(((z[:,:2]+z[:,2:4])/2,z[:,2:4]-z[:,:2]),1)
    return torch.cat((labels[:,None].float(),z,det[:,4:5].float()),1)

@dataclass(frozen=True)
class Menu:
    boxes:torch.Tensor
    lineage:tuple  # each row ("RPN"/"Q32"/"ATSS", native source index)
    raw_scores:torch.Tensor  # never fed to RoI; order/diagnostics only

def freeze_sources(rpn,q32,atss,meta):
    """B preregistered order: RPN up to 300, U 100 per source then RPN backfill."""
    parts={}
    for kind,item in (('RPN',rpn),('Q32',q32),('ATSS',atss)):
        require(item.ndim==2 and item.shape[1]==5,'native source must be [N, 5]')
        clipped=clamp_xyxy(item,meta)
        s=item[:,4].float()
        ids=torch.nonzero(legal_xyxy(clipped)&torch.isfinite(s),as_tuple=False).flatten()
        ids=ids[torch.argsort(s[ids],descending=True,stable=True)][:300]
        parts[kind]=(clipped[ids],s[ids],ids.detach().cpu().tolist(),clipped[ids].detach().cpu().tolist())
    def compose(schedule,like):
        boxes=[];values=[];out=[];used=set();counts={}
        for k,quota in schedule:
            q,s,i,b=parts[k]
            if quota==0:continue
            got=0
            for at,key in enumerate(map(tuple,b)):
                if key in used:continue
                used.add(key);boxes.append(q[at]);values.append(s[at]);out.append((k,i[at]))
                got+=1
                if got==quota or len(boxes)==300:break
            counts[k]=counts.get(k,0)+got
            if len(boxes)==300:break
        return Menu(torch.stack(boxes) if boxes else like.new_empty(0,4),
                tuple(out),torch.stack(values) if values else like.new_empty(0))
    return compose((('RPN',300),),rpn),compose((('RPN',100),('Q32',100),('ATSS',100),('RPN',300)),rpn)

@dataclass(frozen=True)
class Packet:
    features:tuple
    meta:dict
    native_query:tuple
    native_q32:tuple
    native_rpn:torch.Tensor
    menus:tuple
    atss:tuple
    query_pool:tuple=()
    raw_parent:tuple=()
    raw_q32:torch.Tensor=None

def ampctx(dev,amp):
    return torch.autocast(dev.type,dtype=torch.bfloat16) if amp else nullcontext()

@torch.no_grad()
def feature_once(model,image,meta,*,amp=True,need_proposals=True,capture_historical=True):
    """Exact original readout: promote final residual sum only; do not replay encoder."""
    check_pack(image,meta)
    q=model.query_head
    require(not model.training and len(model.roi_head)==len(model.bbox_head)==1 and int(q.num_classes)==NCLS,
            'exact native Swin-B family and frozen state')
    from projects.models.co_deformable_detr_head import inverse_sigmoid
    delta=[];refs=[]
    last=int(q.transformer.decoder.num_layers)-1
    hs=[q.reg_branches[last].register_forward_hook(lambda m,a,v:delta.append(v.clone())),
        q.transformer.decoder.register_forward_hook(lambda m,a,v:refs.append(v[1]))]
    try:
        with ampctx(image.device,amp):
            out=q(model.extract_feat(image),[meta])
    finally:
        for hook in hs:hook.remove()
    require(len(refs)==1 and len(delta)==2 and len(refs[0])==last+1,'verified exact single final native decode')
    ref=refs[0][-2]
    require(ref.shape==delta[-1].shape and ref.shape[-1]==4,'native reference/delta lineage drift')
    q32=(delta[-1].float()+inverse_sigmoid(ref.float())).sigmoid()
    require(tuple(q32.shape)==(1,300,4) and bool(torch.isfinite(q32).all()),'300 actual Q32 queries required')
    logits,boxes,_,_,feats=out
    def native(v):return q.get_bboxes(logits,v,None,None,None,[meta],rescale=False,with_nms=False)[0]
    qq,rr=(),()
    raw32,raw_parent=(),()
    if capture_historical:
        # Original export_b.py native Q is still inside BF16 autocast; Q32 decode is distinct.
        with ampctx(image.device,amp):qq=native(boxes)
        rr=native(q32[None])
        require(torch.equal(qq[1],rr[1]) and torch.equal(qq[0][:,-1],rr[0][:,-1]),'Q32 adds precision only')
        from dual_decode import raw300
        raw32=raw300(logits[-1,0],q32[0],meta['img_shape'][:2])
        raw_parent=raw300(logits[-1,0],boxes[-1,0],meta['img_shape'][:2])
    x=tuple(v.detach().float() for v in feats)
    if not need_proposals:
        return Packet(x,meta,qq,rr,image.new_empty(0,5),(),(),raw32,raw_parent,q32[0])
    with ampctx(image.device,amp):
        rpn=model.rpn_head.simple_test_rpn(feats,[meta])[0]
    atss=model.bbox_head[0].simple_test(list(x),[meta],rescale=False)[0]
    score=logits[-1,0].float().sigmoid().amax(1)
    c,wh=q32[0,:,:2],q32[0,:,2:4]
    h,w,_,_=ensure_meta(meta)
    xy=torch.cat((c-wh/2,c+wh/2),-1)*c.new_tensor([w,h,w,h])
    qmen=torch.cat((xy,score[:,None]),1)
    menus=freeze_sources(rpn,qmen,atss[0],meta)
    return Packet(x,meta,qq,rr,rpn,menus,atss,raw32,raw_parent,q32[0])

def roi_features(roi,packet,boxes):
    r=native_rois(boxes)
    with torch.no_grad(),torch.autocast(boxes.device.type,enabled=False):
        f=roi.bbox_roi_extractor(list(packet.features[:roi.bbox_roi_extractor.num_inputs]),r).float()
        if roi.with_shared_head:f=roi.shared_head(f)
    return r,f.detach()

def original_roi_readout(roi,packet):
    """Historical RPN->RoI uses all original proposals for parity."""
    r=native_rois(packet.native_rpn[:,:4])
    with torch.no_grad(),torch.autocast(r.device.type,enabled=False):
        f=roi._bbox_forward(list(packet.features),r)
        m=packet.meta
        return roi.bbox_head.get_bboxes(r,f['cls_score'],f['bbox_pred'],m['img_shape'],
                                    m['scale_factor'],rescale=False,cfg=roi.test_cfg)
