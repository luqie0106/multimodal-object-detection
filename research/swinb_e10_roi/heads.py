"""Paired native R/U RoI optimization. Backbone, proposals and original heads frozen."""
import copy
from dataclasses import dataclass
import random
import numpy as np
import torch
from bridge import require,native_rois,roi_features,exported_rows,strictzip

SEED=46
EPOCHS=2
UPDATES_PER_EPOCH=700
UPDATES=1400
WARM=100

def snapshot_frozen(model):
    return {k:(id(p),p._version) for k,p in model.named_parameters()}

def clone_original(roi):
    """Call before native model-level precision wrapping; no closure to frozen ROI loss."""
    require('loss' not in roi.bbox_head.__dict__,'clone original RoI before model precision wrappers')
    R=copy.deepcopy(roi.bbox_head).float()
    U=copy.deepcopy(roi.bbox_head).float()
    require(all(a==b and torch.equal(R.state_dict()[a],U.state_dict()[b]) for a,b in strictzip(R.state_dict(),U.state_dict())),
            'identical E10 RoI initialization')
    pa={p.data_ptr() for p in R.parameters()};pu={p.data_ptr() for p in U.parameters()}
    po={p.data_ptr() for p in roi.bbox_head.parameters()}
    require(not pa&pu and not pa&po and not pu&po,'training arms must not share any parameter storage')
    for q in (R,U):
        q.train()
        for v in q.parameters():v.requires_grad_(True)
    return dict(R=R,U=U)

def sample_native(roi,packet,menu,gt_xyxy,gt_label,seed):
    require(len(gt_xyxy)==len(gt_label) and gt_xyxy.ndim==2 and gt_xyxy.shape[1]==4,'same legal train sample')
    d=menu.boxes.device
    # Native RandomSampler uses torch.randperm on CPU, even with GPU proposals.
    # Match the same seed in both arms without altering any external RNG stream.
    nps=np.random.get_state();ps=random.getstate()
    with torch.no_grad(),torch.random.fork_rng(devices=[d.index or 0] if d.type=='cuda' else []):
        torch.random.default_generator.manual_seed(seed)
        if d.type=='cuda':torch.cuda.manual_seed(seed)
        np.random.seed(seed%(2**32));random.seed(seed)
        try:
            proposals=menu.boxes.detach().float()
            a=roi.bbox_assigner.assign(proposals,gt_xyxy,None,gt_label)
            b=roi.bbox_sampler.sample(a,proposals,gt_xyxy,gt_label,feats=list(packet.features))
            return b
        finally:
            np.random.set_state(nps);random.setstate(ps)

def grouped_optimizer(head):
    g={}
    for n,p in head.named_parameters():
        require(p.requires_grad and p.dtype==torch.float32,'FP32 live cloned parameter invariant')
        lr=1e-4 if n.startswith(('fc_cls.','fc_reg.')) else 2.5e-5
        wd=0. if (p.ndim<2 or n.endswith('.bias') or 'relative_position_bias_table' in n) else .05
        g.setdefault((lr,wd),[]).append(p)
    out=torch.optim.AdamW([dict(params=p,initial_lr=r,lr=r,weight_decay=w)
                            for (r,w),p in g.items()],betas=(.9,.999))
    require(not out.state,'new optimizer for each arm')
    return out

def warm(update):
    require(0<=update<UPDATES,'fixed 2×700 effective update horizon')
    return .10+.90*min(update,WARM-1)/(WARM-1)

def epoch_order(rows,ep):
    require(len(rows)==1400 and len({r['id'] for r in rows})==1400 and ep in (0,1),
            'same complete native Train1400 authority')
    ix=list(range(len(rows)));rng=random.Random(SEED+ep);rng.shuffle(ix)
    return [(rows[i],bool(rng.randrange(2))) for i in ix]

@dataclass
class Pair:
    model:object
    heads:dict

    def __post_init__(self):
        require(set(self.heads)=={'R','U'} and not self.model.training
             and not any(p.requires_grad for p in self.model.parameters()),'only two live clones')
        self.opts={k:grouped_optimizer(v) for k,v in self.heads.items()}
        self.boundary=snapshot_frozen(self.model)
        require(not {id(q) for q in self.model.parameters()} &
                {id(v) for opt in self.opts.values() for g in opt.param_groups for v in g['params']},
                'optimizer cannot touch parent detector')

    def micro(self,packet,gt,labels,slot):
        roi=self.model.roi_head[0]
        seed=SEED*1000003+slot
        audit={}
        for k,menu in strictzip(('R','U'),packet.menus):
            # Exact native assigner/sampler; GT proposals only if original cfg does.
            native=sample_native(roi,packet,menu,gt,labels,seed)
            r,features=roi_features(roi,packet,native.bboxes)
            require(features.dtype==torch.float32 and not features.requires_grad,'frozen visual readout')
            h=self.heads[k]
            with torch.autocast(features.device.type,enabled=False):
                c,d=h(features)
                t=h.get_targets([native],[gt],[labels],roi.train_cfg)
                loss=h.loss(c.float(),d.float(),r,*t)
                term=[v.mean() for n,v in loss.items() if n.startswith('loss_')]
                require(len(term)==2,'native cls + bbox losses only')
                obj=sum(term)/2
                require(obj.dtype==torch.float32 and bool(torch.isfinite(obj)),'finite native FP32 loss')
            obj.backward()
            audit[k]=dict(loss=float(obj.detach()*2),proposals=len(menu.boxes),
                          positive=len(native.pos_bboxes),negative=len(native.neg_bboxes),
                          gt_added=int(native.pos_is_gt.sum()))
        return audit

    def update(self,index,pair):
        require(len(pair)==2,'same batch1 accumulated twice in both arms')
        for opt in self.opts.values():
            for g in opt.param_groups:g['lr']=g['initial_lr']*warm(index)
            opt.zero_grad(set_to_none=True)
        audit=[]
        for j,x in enumerate(pair):
            packet,gt,labels=x() if callable(x) else x
            audit.append(self.micro(packet,gt,labels,2*index+j))
            del packet,gt,labels
        norms={}
        for k,h in self.heads.items():
            p=list(h.parameters())
            n=torch.nn.utils.clip_grad_norm_(p,.10,error_if_nonfinite=True)
            require(bool(torch.isfinite(n)) and (index or float(n)>0),'nonfinite or no real initial gradient')
            norms[k]=float(n)
        for opt in self.opts.values():opt.step()
        require(snapshot_frozen(self.model)==self.boundary and
                not any(x.grad is not None for x in self.model.parameters()),'frozen detector changed')
        return {'micro':audit,'grad_norm':norms,'update':index+1}

@torch.no_grad()
def decode_logits(roi,head,packet,r,c,b):
    """One score tensor, identical native NMS and two explicit capacities."""
    m=packet.meta
    with torch.autocast(c.device.type,enabled=False):
        det,labels=head.get_bboxes(r,c.float(),b.float(),m['img_shape'],m['scale_factor'],
                               rescale=False,cfg=roi.test_cfg)
        cfg=copy.deepcopy(roi.test_cfg);cfg.max_per_img=300
        p300,l300=head.get_bboxes(r,c.float(),b.float(),m['img_shape'],m['scale_factor'],rescale=False,cfg=cfg)
        require(torch.equal(det,p300[:len(det)]) and torch.equal(labels,l300[:len(labels)]),
                'same native sorting and ROI NMS prefix')
    from historical import np64_native
    return {'native':np64_native(det,labels,m),'pool':np64_native(p300,l300,m)}

@torch.no_grad()
def decoded(roi,head,packet,menu):
    r,x=roi_features(roi,packet,menu.boxes)
    with torch.autocast(x.device.type,enabled=False):
        c,b=head(x)
    return decode_logits(roi,head,packet,r,c,b)

@torch.no_grad()
def four_eval(pair,packet,q32rows):
    roi=pair.model.roi_head[0]
    r,u=packet.menus
    from historical import np64_native
    require(not packet.meta['flip'] and q32rows.shape==(300,7),'locked H600 orientation and exact old Q32 rows')
    return {'Q32':dict(native=np64_native(*packet.native_q32,packet.meta),pool=q32rows),
            'R_RPN':decoded(roi,pair.heads['R'],packet,r),
            'R_Mix':decoded(roi,pair.heads['R'],packet,u),
            'U_Mix':decoded(roi,pair.heads['U'],packet,u)}
