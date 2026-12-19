"""B E10 auxiliary inference engineering. No GT, labels, I/O, or fitting on import."""
import math
from contextlib import nullcontext

import torch

CAP = 300
FLOOR = .001
NMS = .70
NCLASS = 12
FEATURES = 256


def require(ok, why):
    if not ok:
        raise ValueError(why)


def img_domain(meta, image):
    h,w=map(int,meta['img_shape'][:2]); ph,pw=map(int,meta['batch_input_shape'])
    oh,ow=map(int,meta['ori_shape'][:2])
    require(tuple(image.shape)==(1,3,ph,pw) and tuple(meta['pad_shape'][:2])==(ph,pw)
            and 0<h<=ph and 0<w<=pw and oh>0 and ow>0 and not meta.get('flip',False),
            'native single image, no flip, exact valid input/padding geometry')
    s=torch.as_tensor(meta['scale_factor'],dtype=torch.float32)
    require(s.shape==(4,) and torch.allclose(s,torch.tensor([w/ow,h/oh,w/ow,h/oh]),
                 rtol=1e-6,atol=0), 'anisotropic native round resize geometry mismatch')
    return h,w,oh,ow


def in_image(box,h,w):
    require(box.ndim==2 and box.shape[1]==4 and torch.isfinite(box).all(),'nonfinite xyxy')
    return (box[:,2]>box[:,0])&(box[:,3]>box[:,1])&(box[:,0]>=0)&(box[:,1]>=0)&(box[:,2]<=w)&(box[:,3]<=h)


def cxcywh(b):
    return torch.cat(((b[..., :2]+b[..., 2:])*.5,b[..., 2:]-b[..., :2]),-1)


def xyxy(b):
    return torch.cat((b[..., :2]-b[..., 2:]*.5,b[..., :2]+b[..., 2:]*.5),-1)


def normalized_anchor(anchor, h, w):
    require(anchor.ndim==2 and anchor.shape[1]==4 and torch.isfinite(anchor).all(),'bad encoder anchor')
    dim=anchor.new_tensor([w,h,w,h],dtype=torch.float32)
    v=cxcywh(anchor.float()/dim)
    require((v[:, :2]>=0).all() and (v[:, :2]<=1).all() and (v[:,2:]>0).all(),
            'outside true image anchor center or missing geometry')
    # An anchor may extend beyond an edge, as in the native training path.
    # Leave original size/reference untouched; do not substitute decoded ATSS box.
    return v[None]


def position_id(level, local, fmap, anchors_per_cell):
    h,w=fmap.shape[-2:]
    require(local.ndim==1 and local.dtype==torch.long and
            ((local>=0)&(local<h*w*anchors_per_cell)).all(), 'grid anchor id out of range')
    cell=local//anchors_per_cell
    y,x=cell//w,cell%w
    f=fmap[0,:,y,x].T.contiguous()
    ids=torch.stack((torch.full_like(local,level),y,x,local%anchors_per_cell,local),dim=1)
    return ids,f


def selected_box_score(vectors, candidates, legal, nms, cap=CAP):
    require(vectors.shape==(len(candidates),NCLASS) and torch.isfinite(vectors).all()
            and (vectors>=0).all() and (vectors<=1).all(),'bad exact source score vectors')
    score,label=vectors.max(1)
    legal=legal&(score>=FLOOR)
    ij=torch.nonzero(legal,as_tuple=True)[0]
    if not len(ij):
        return ij
    # Resolve ties explicitly before stable operator NMS. Stable sequential
    # tie labels are not substituted as scores and no score is perturbed.
    ij=ij[torch.argsort(score[ij],descending=True,stable=True)]
    rank=torch.arange(len(ij),0,-1,device=ij.device,dtype=torch.float32)
    ordered=nms(candidates[ij].contiguous(),rank,NMS)
    require(ordered.dtype==torch.long and torch.isfinite(score[ij]).all() and
            (ordered>=0).all() and (ordered<len(ij)).all(),'invalid NMS lineage index')
    return ij[ordered[:cap]]


def atss(model, x, meta, nms):
    """Native ATSS path + lineage-preserving, proposal-mode independently gated view."""
    h,w=meta['img_shape'][:2]
    head=model.bbox_head[0]
    scores,deltas,factors=head(x)
    require(len(scores)==len(deltas)==len(factors)==len(x)==5,'exact ATSS five-level native head')
    cfg=head.test_cfg
    require(int(head.num_classes)==NCLASS and head.use_sigmoid_cls,'exact ATSS objective')
    native=head.get_bboxes(scores,deltas,factors,[meta],rescale=False)[0]
    pri=head.prior_generator.grid_priors([v.shape[-2:] for v in scores],device=x[0].device,dtype=torch.float32)
    buckets=[]
    for level,(cl,delta,f,priors,fmap) in enumerate(zip(scores,deltas,factors,pri,x)):
        require(cl.shape[0]==1 and cl.shape[-2:]==fmap.shape[-2:],'ATSS fmap provenance mismatch')
        n=f.shape[1]
        require(cl.shape[1]==n*NCLASS and delta.shape[1]==n*4 and len(priors)==n*fmap.shape[-2]*fmap.shape[-1],
                'ATSS (level,y,x,anchor) cardinality mismatch')
        pred=cl[0].permute(1,2,0).reshape(-1,NCLASS).float().sigmoid()
        ct=f[0].permute(1,2,0).reshape(-1).float().sigmoid()
        d=delta[0].permute(1,2,0).reshape(-1,4).float()
        # Exact native preselection by class score before multiplication with
        # centerness. A retained source token can still carry other lower
        # supported classes; they are not created from decoder output alone.
        from mmdet.core.utils import filter_scores_and_topk
        _,_,keep,_=filter_scores_and_topk(pred,float(cfg.score_thr),int(cfg.get('nms_pre',-1)))
        keep=torch.unique(keep,sorted=True)
        cid,feat=position_id(level,keep,fmap,n)
        p=priors[keep]
        b=head.bbox_coder.decode(p,d[keep],max_shape=meta['img_shape'])
        v=pred[keep]*ct[keep,None]
        center=(p[:,:2]+p[:,2:])*.5
        legal=in_image(b,h,w)&(center[:,0]>=0)&(center[:,0]<=w)&(center[:,1]>=0)&(center[:,1]<=h)
        buckets.append((p,b,v,cid,feat,legal,ct[keep]))
    p,b,v,cid,feat,valid,ct=(torch.cat(a) for a in zip(*buckets))
    k=selected_box_score(v,b,valid,nms)
    return native, dict(anchor=p[k],seed=b[k],source_scores=v[k],id=cid[k],
                        source_factor=ct[k],feature=feat[k].float())


def roi(model, x, proposals, meta, nms):
    from mmdet.core import bbox2roi
    head=model.roi_head[0]
    h,w=meta['img_shape'][:2]
    pr=proposals.float()
    rois=bbox2roi([pr])
    require(pr.ndim==2 and pr.shape[1]==5 and torch.equal(rois[:,1:],pr[:,:4]),'native RPN row→RoI identity')
    outputs=head._bbox_forward(x,rois)
    cls=outputs['cls_score']; delta=outputs['bbox_pred']
    native=head.bbox_head.get_bboxes(rois,cls,delta,meta['img_shape'],meta['scale_factor'],rescale=False,cfg=head.test_cfg)
    b,s=head.bbox_head.get_bboxes(rois,cls,delta,meta['img_shape'],meta['scale_factor'],rescale=False,cfg=None)
    require(s.shape==(len(rois),NCLASS+1) and (b.shape==(len(rois),4) or b.shape==(len(rois),4*NCLASS)),
            'unknown foreground/background or class-specific RoI decode')
    v=s[:,:NCLASS]
    p,c=v.max(1)
    index=torch.arange(len(c),device=c.device)
    seed=b if b.shape[1]==4 else b.reshape(-1,NCLASS,4)[index,c]
    # The 120-image historical RPN score-only proposal injection failed.
    # The only new RoI arm uses predeclared foreground support from the same RoI.
    eligible=(p>s[:,NCLASS])&in_image(seed,h,w)&in_image(rois[:,1:],h,w)
    k=selected_box_score(v,seed,eligible,nms)
    feat=outputs['bbox_feats'][k].mean(-1).mean(-1)
    require(feat.shape==(len(k),FEATURES),'use native pooled RoI feature, not the FC classification vector')
    return native,dict(anchor=rois[k,1:],seed=seed[k],source_scores=v[k],id=k[:,None],
                       source_factor=s[k,NCLASS],proposal_score=pr[k,4],feature=feat.float())


def autocast(im,enabled):
    return torch.autocast(im.device.type,dtype=torch.bfloat16) if enabled else nullcontext()


def readout(q,call,device,amp):
    from projects.models.co_deformable_detr_head import inverse_sigmoid
    hits=[]; refs=[]
    last=int(q.transformer.decoder.num_layers)-1
    hooks=[q.reg_branches[last].register_forward_hook(lambda m,a,v:hits.append(v.clone())),
           q.transformer.decoder.register_forward_hook(lambda m,a,v:refs.append(v[1]))]
    try:
        with autocast(device,amp):
            returned=call()
    finally:
        for hook in hooks:hook.remove()
    require(len(refs)==1 and len(hits)==2 and len(refs[0])==last+1 and last>=1,
            'exact one native decode, internal plus supervised box head readout')
    # Scoped Q32 readout only: no model weights, decoder trajectory or
    # auxiliary return API are changed. No training forward_aux target call.
    pos=refs[0][-2]
    require(pos.shape==hits[-1].shape and pos.shape[-1]==4,'final box/reference exact identity')
    q32=(hits[-1].float()+inverse_sigmoid(pos.float())).sigmoid()
    require(torch.isfinite(q32).all(),'nonfinite final FP32 readout')
    return returned,q32


def one_inject(q,x,meta,bag,head_idx,image,amp):
    h,w=meta['img_shape'][:2]
    k=len(bag['anchor'])
    require(k<=CAP and bag['feature'].shape==(k,FEATURES),'aux query budget or provenance')
    if not k:
        return dict(**bag,logits=bag['source_scores'].clone(),final_xyxy=bag['anchor'].clone(),
                    final_class=bag['id'].new_empty(0),score=bag['source_factor'].clone(),head_idx=head_idx)
    pos=normalized_anchor(bag['anchor'],h,w)
    # Only real candidates, singleton unpadded query sequence. Native
    # forward_aux supplies spatial key_padding_mask/valid_ratios; it uses
    # slot-specific positional projection, not query embeddings from GT.
    # No Q32 self-attention mixing, no placeholder background/targets.
    aux=(pos,None,None,None,None,bag['feature'][None],None)
    got,b=readout(q,lambda:q.forward_aux(x[:-1],[meta],aux,head_idx),image,amp)
    logits=got[0][-1,0].float()
    require(logits.shape==(k,NCLASS) and b.shape==(1,k,4) and torch.isfinite(logits).all(),
            'real forward_aux return/roster identity')
    prob=logits.sigmoid()
    score,cls=(prob*bag['source_scores']).clamp_min(0.).sqrt().max(1)
    coord=xyxy(b[0])*b.new_tensor([w,h,w,h])
    coord[:,0::2].clamp_(0,w);coord[:,1::2].clamp_(0,h)
    return dict(**bag,logits=logits,final_xyxy=coord,final_class=cls,score=score,head_idx=head_idx)


@torch.inference_mode()
def one_image(model,image,meta,*,raw300,amp=True):
    """Same frozen RGB forward, single encoder, untouched B and aux source baselines."""
    from mmcv.ops import nms
    h,w,oh,ow=img_domain(meta,image)
    q=model.query_head
    require(not model.training and type(q).__name__=='CoDeformDETRHead' and q.num_classes==12
            and len(model.roi_head)==len(model.bbox_head)==1 and q.transformer.num_co_heads==2
            and q.transformer.with_coord_feat and q.max_pos_coords==CAP,
            'only exact historical legacy Swin-B Co-Deformable DETR scope')
    out,q32=readout(q,lambda:q(model.extract_feat(image),[meta]),image,amp)
    logits,boxes,_,_,x=out
    def decode(v):
        return q.get_bboxes(logits,v,None,None,None,[meta],rescale=False,with_nms=False)[0]
    original=decode(boxes)
    fixed=decode(q32[None])
    require(torch.equal(original[1],fixed[1]) and torch.equal(original[0][:,-1],fixed[0][:,-1]),
            'Q32 changed native class/score roster')
    raw_xy_score,qid,raw_class=raw300(logits[-1,0],q32[0],(h,w))
    raw_base,qid_old,raw_cls_old=raw300(logits[-1,0],boxes[-1,0],(h,w))
    require(torch.equal(qid,qid_old) and torch.equal(raw_class,raw_cls_old)
            and torch.equal(raw_xy_score[:,4],raw_base[:,4]),'unchanged exact B WBF raw300 roster')
    with autocast(image,amp):
        proposals=model.rpn_head.simple_test_rpn(x,[meta])[0]
    fp=[v.float() for v in x]
    def keep(b,s,t):
        return nms(b,s,t)[1]
    nat_at,jat=atss(model,fp,meta,keep)
    nat_r,jr=roi(model,fp,proposals,meta,keep)
    A=one_inject(q,fp,meta,jat,head_idx=1,image=image,amp=amp)
    R=one_inject(q,fp,meta,jr,head_idx=0,image=image,amp=amp)
    return dict(Q_native=original,Q32=fixed,Q_native_raw300=(raw_base,qid_old,raw_cls_old),
                Q32_raw300=(raw_xy_score,qid,raw_class),q32_cxcywh=q32[0],
                query_logits=logits[-1,0],ATSS_native=nat_at,
                RoI_native=nat_r,J_ATSS=A,J_RoI=R,valid_and_original_hw=(h,w,oh,ow),
                batch_hw=tuple(meta['batch_input_shape']),
                fmap_hw=tuple(tuple(f.shape[-2:]) for f in fp),
                source_binding='RoI=0;ATSS=1;encoder=4;source_features=5')
