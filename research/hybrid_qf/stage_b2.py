"""Hybrid-QF B2: coherent ECDet encoder pairs and an independent add-only FDR arm."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.ops import box_convert, box_iou, generalized_box_iou

ROOT = Path.cwd().resolve()
OLD = ROOT/'runs/research/hybrid-qf-stage-b-20261218a/src'
QF = ROOT/'runs/research/qf-detr-20261217a/src'
sys.path[:0] = [str(OLD),str(QF)]
sys.path.append(str(ROOT/'runs/ops/r45-production-20261207/prodenv/lib/python3.10/site-packages'))
from stage_b import DevRows, QF_SHA

CAP = 96
ENC_POOL = 1200
PAIR_FLOOR = .40  # training assignment feasibility; not a deployment score filter
BINS = (.50,.75,.90,.95)
xyxy=lambda x:box_convert(x,'cxcywh','xyxy')


class ReserveHead(nn.Module):
    """Light FDR residual and a scalar, native-relative addition target."""
    def __init__(self, dim, bins):
        super().__init__()
        self.fdr = nn.Linear(dim,4*bins)
        self.useful = nn.Linear(dim,1)
        for h in (self.fdr,self.useful):
            nn.init.zeros_(h.weight)
            nn.init.zeros_(h.bias)

    def forward(self, outer, aux):
        from engine.edgecrafter.utils import weighting_function, distance2bbox
        # The producer is frozen; native integral/box transforms are FP32.
        with torch.autocast(device_type=aux['feature'].device.type,enabled=False):
            x=aux['feature'].float()
            z=aux['corners'].float()+self.fdr(x)
            ref=aux['fdr_ref'].float()
            project=weighting_function(outer.reg_max,outer.up.float(),outer.reg_scale.float())
            boxes=distance2bbox(ref,outer.integral(z,project),outer.reg_scale.float())
            return dict(pred_boxes=boxes,pred_corners=z,ref_points=ref,
                        up=outer.up.float(),reg_scale=outer.reg_scale.float(),
                        use_logits=self.useful(x).squeeze(-1))


@torch.no_grad()
def frozen_branches(model,image,guide=None):
    """Native output is complete first; additional decoder pass never replaces it."""
    if guide is None:
        return model(image),None
    from stage_b import CLASSES
    outer=model.decoder
    core=outer.decoder
    captures=[]
    def capture(m,a,k):
        captures.append((a,k))
    h=core.register_forward_pre_hook(capture,with_kwargs=True)
    try:
        native=model(image)
    finally:
        h.remove()
    (args,kwargs),=captures
    spatial,native_content,native_refs,memory,shapes=args[:5]
    if spatial is not None or kwargs['dn_meta'] is not None or outer.query_select_method!='default' or outer.learn_query_content:
        raise ValueError('not the verified frozen native ECDet query contract')
    # Pinned upstream _get_decoder_input uses masked memory, enc_score, the same
    # selected index for enc_bbox_head and anchor, and retains the corresponding
    # memory vector as content. Never replace that content with centre sampling.
    m=memory*outer.valid_mask.to(memory.dtype)
    enc=outer.enc_score_head(m)
    score, cls=enc[0].max(dim=-1)
    nat_top=score.topk(outer.num_queries).indices
    if not torch.equal(m[:,nat_top],native_content):
        raise ValueError('reference reproduction failed: native content identity')
    ref_check=outer.enc_bbox_head(m[:,nat_top])+outer.anchors[:,nat_top]
    if not torch.equal(ref_check,native_refs):
        raise ValueError('reference reproduction failed: native encoder reference')
    eligible=outer.valid_mask[0,:,0].clone()
    eligible[nat_top]=False
    pool=score.masked_fill(~eligible,-torch.inf).topk(min(ENC_POOL,int(eligible.sum()))).indices
    pool_centres=(outer.enc_bbox_head(m[:,pool])+outer.anchors[:,pool]).sigmoid()[0].float()
    # Frozen external proposals guide identity selection; no GT participates.
    if len(guide['boxes']):
        overlaps=box_iou(xyxy(guide['boxes']),xyxy(pool_centres))
        overlaps.masked_fill_(guide['classes'][:,None]!=cls[pool][None,:],-1.)
        order=guide['scores'].argsort(descending=True,stable=True)
        picked=[]
        used=torch.zeros(len(pool),dtype=torch.bool,device=pool.device)
        for row in order:
            vals=overlaps[row].masked_fill(used,-1.)
            val,j=vals.max(0)
            if val>0:
                j=int(j);picked.append(j);used[j]=True
            if len(picked)==CAP:
                break
        n_guided=len(picked)
        picked.extend(torch.nonzero(~used).flatten()[:CAP-len(picked)].tolist())
    else:
        picked=list(range(min(CAP,len(pool))));n_guided=0
    idx=pool[picked]
    if len(idx)==0 or not bool(eligible[idx].all()) or idx.unique().numel()!=len(idx):
        raise ValueError('no coherent aux reserve tokens')
    paired_content=m[:,idx]
    paired_ref=outer.enc_bbox_head(paired_content)+outer.anchors[:,idx]
    observed=[]
    def feature(_m,a,_out):
        observed.append(a[0])
    h=outer.dec_score_head[core.eval_idx].register_forward_hook(feature)
    try:
        extra=core(spatial,paired_content,paired_ref,*args[3:],**kwargs)
    finally:
        h.remove()
    (q,)=observed
    logits=extra[1][-1].float()
    if q.shape[:2]!=logits.shape[:2] or logits.shape[-1]!=CLASSES:
        raise ValueError('auxiliary feature/scorer identity')
    return native,dict(feature=q,boxes=extra[0][-1].float(),corners=extra[2][-1].float(),
                       fdr_ref=extra[3][-1].float(),logits=logits,encoder_ids=idx,
                       guide_selected=n_guided)


@torch.no_grad()
def matches(prior,labels,gt):
    """One-to-one, class-compatible, feasible GT. No forced distant positives."""
    if not len(gt['labels']):
        e=labels.new_empty(0,dtype=torch.long);return e,e
    sim=box_iou(xyxy(prior),xyxy(gt['boxes']))
    sim.masked_fill_(labels[:,None]!=gt['labels'][None,:],-1.)
    above=torch.nonzero(sim>=PAIR_FLOOR)
    preference=sim[above[:,0],above[:,1]].argsort(descending=True,stable=True)
    i,j=[],[]
    used_row=set();used_gt=set()
    for row,col in above[preference].tolist():
        if row not in used_row and col not in used_gt:
            i.append(row);j.append(col);used_row.add(row);used_gt.add(col)
    return labels.new_tensor(i,dtype=torch.long),labels.new_tensor(j,dtype=torch.long)


def supervise(head,outer,aux,gt,native_rows,criterion):
    output=head(outer,aux)
    labs=aux['logits'][0].argmax(-1)
    i,j=matches(aux['boxes'][0],labs,gt)
    z=output['pred_corners'].sum()*0.
    fgl=l1=giou=z
    ready=torch.zeros_like(output['use_logits'])
    rec=0;correct=0
    if len(i):
        p=output['pred_boxes'][0,i]
        target=gt['boxes'][j]
        if not bool((p[:,2:]>0).all()):
            raise ValueError('illegal FDR output in matched rows')
        criterion._clear_cache()
        fgl=criterion.loss_local(output,[gt],[(i,j)],len(i))['loss_fgl']
        l1=F.l1_loss(p,target,reduction='sum')/len(i)
        giou=(1-generalized_box_iou(xyxy(p),xyxy(target)).diagonal()).mean()
        with torch.no_grad():
            det=torch.as_tensor(native_rows,dtype=torch.float32,device=p.device).reshape(-1,6)
            if len(det):
                by=box_iou(xyxy(det[:,1:5]),xyxy(target))
                by.masked_fill_(det[:,0].long()[:,None]!=gt['labels'][j][None,:],0.)
                native_best=by.max(0).values
            else:
                native_best=p.new_zeros((len(i),))
            after=box_iou(xyxy(p),xyxy(target)).diagonal()
            cut=p.new_tensor(BINS)
            new_count=(after[:,None]>=cut).sum(1)
            native_count=(native_best[:,None]>=cut).sum(1)
            wins=new_count>native_count
            ready[0,i]=wins.to(ready.dtype)
            rec=int((wins & (native_count==0)).sum())
            correct=int((wins & (native_count>0)).sum())
    # Native classification remains frozen; this predicts the value of adding
    # the auxiliary row to the native set, not where to delete/overwrite rows.
    u=output['use_logits']
    point=F.binary_cross_entropy_with_logits(u,ready,reduction='none')
    pos=ready.bool(); neg=~pos
    use=(point[pos].mean() if bool(pos.any()) else point.sum()*0)
    use=use+(point[neg].mean() if bool(neg.any()) else point.sum()*0)
    total=5*l1+2*giou+.15*fgl+use
    return total,dict(fgl=fgl,l1=l1,giou=giou,usefulness=use,matches=len(i),new_recall=rec,strict_correction=correct),output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('smoke','train'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--steps',type=int,default=1)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    a=p.parse_args()
    if a.mode=='smoke' and (a.device!='cpu' or a.steps!=1):p.error('one real CPU smoke update')
    if a.device=='cpu' and os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        p.error('CUDA must be invisible')
    if a.device=='cuda':
        import fcntl
        lock=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
        fd=int(os.environ['MMD_GPU_LOCK_FD'])
        if not os.path.samestat(os.fstat(fd),lock.stat()):p.error('wrong CUDA lock')
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if a.steps<1: p.error('positive fixed update count')
    begin=time.monotonic();cpu=time.process_time()
    a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(20261218)
    import qf
    if qf.sha(Path(qf.__file__))!=QF_SHA:raise ValueError('source pin')
    rows=DevRows(qf)
    model,post,tf=qf.load(a.device)
    from engine.edgecrafter.criterion import ECCriterion
    from engine.edgecrafter.matcher import HungarianMatcher
    dummy=HungarianMatcher(dict(cost_class=2,cost_bbox=5,cost_giou=2),use_focal_loss=True)
    criterion=ECCriterion(dummy,{},['local'],num_classes=12,reg_max=model.decoder.reg_max)
    head=ReserveHead(model.decoder.hidden_dim,model.decoder.reg_max+1).to(a.device)
    opt=torch.optim.AdamW(head.parameters(),lr=3e-4,weight_decay=1e-4)
    keys=list(rows.frames)
    rng=torch.Generator().manual_seed(20261218)
    # Smoke is a positive-path mechanism check on legal Dev, not scoring.
    smoke=sorted(keys,key=lambda k:-len(rows.gt[rows.frames[k]['id']]))[:3]
    order=torch.randperm(len(keys),generator=rng).tolist()
    trace=[]
    updates=0
    for k0 in range(a.steps if a.mode=='train' else len(smoke)):
        if k0 and k0%len(keys)==0:order=torch.randperm(len(keys),generator=rng).tolist()
        k=keys[order[k0%len(keys)]] if a.mode=='train' else smoke[k0]
        f=rows.frames[k];gt=rows.truth(k,a.device)
        guide,_=rows.proposals(k,a.device)
        x=qf.tensor(f,tf,a.device)
        with torch.autocast(device_type=a.device,dtype=torch.bfloat16,enabled=a.device=='cuda'):
            native,aux=frozen_branches(model,x,guide)
        n=qf.post_rows(native,post,f,torch)
        opt.zero_grad(set_to_none=True)
        loss,info,pred=supervise(head,model.decoder,aux,gt,n,criterion)
        if a.mode=='smoke' and not info['matches']:
            print('no feasible association in counted smoke test frame',flush=True);continue
        init_parity=None
        if a.mode=='smoke':
            bare,_=frozen_branches(model,x)
            if not all(torch.equal(native[k],bare[k]) for k in ('pred_boxes','pred_logits')) or qf.post_rows(bare,post,f,torch)!=n:
                raise ValueError('original native output changed')
            if not torch.allclose(pred['pred_boxes'],aux['boxes'],atol=1e-6,rtol=0):
                raise ValueError('zero FDR residual changed native-pair aux seed')
            # Direct test: FGL alone has true gradient, not just L1 or GIoU.
            fgl_only=torch.autograd.grad(info['fgl'],head.fdr.weight,retain_graph=True)[0].norm()
            if not bool(fgl_only>0):raise ValueError('FGL inactive')
            init_parity=float(fgl_only)
        if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        if a.mode=='smoke':
            preserved=not any(t.grad is not None for t in model.parameters())
            fdr_gradient=float(head.fdr.weight.grad.norm())
            add_gradient=float(head.useful.weight.grad.norm())
            if not preserved or min(fdr_gradient,add_gradient)<=0:
                raise ValueError('inactive auxiliary gradient or parent not frozen')
        opt.step()
        updates+=1
        r={k:(float(v.detach()) if torch.is_tensor(v) else v) for k,v in info.items()}
        r.update(update=updates,loss=float(loss.detach()),grad=float(norm),
                 aux_queries=len(aux['encoder_ids']),native_rows=len(n),guided=aux['guide_selected'],
                 seconds=time.monotonic()-begin)
        if a.mode=='smoke':
            if not torch.count_nonzero(head.fdr.weight) or not torch.count_nonzero(head.useful.weight):
                raise ValueError('no effective adapter update')
            r.update(fgl_only_grad=init_parity,fdr_grad=fdr_gradient,add_grad=add_gradient,
                     native_exact=True,zero_fdr_seed_exact=True,both_heads_updated=True,gt=len(gt['labels']))
        trace.append(r)
        if a.mode=='smoke' or updates%20==0:print(json.dumps(r),flush=True)
        if a.mode=='smoke':break
    if updates!=a.steps:raise ValueError('did not complete required updates')
    torch.save(dict(head=head.state_dict(),steps=updates,parent=qf.PINS[qf.CK]),
               a.out/'head.pt')
    result=dict(mode=a.mode,device=a.device,trace=trace,train_scope='NRF B700 243 legal Dev images',
               parent=qf.PINS[qf.CK],qf_sha=QF_SHA,wall_s=time.monotonic()-begin,
               cpu_s=time.process_time()-cpu,n_parameters=sum(p.numel() for p in head.parameters()))
    (a.out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()

