"""One official B700 frame: native pair content-only substitution and assignment trace."""
import json
import os
from pathlib import Path
import statistics
import sys
import time

import torch
import torch.nn.functional as F
from torchvision.ops import box_convert,box_iou

ROOT=Path.cwd()
B=ROOT/'runs/research/hybrid-qf-stage-b-20261218a'
sys.path[:0]=[str(B/'src'),str(ROOT/'runs/research/qf-detr-20261217a/src')]
sys.path.append(str(ROOT/'runs/ops/r45-production-20261207/prodenv/lib/python3.10/site-packages'))
import qf
from stage_b import DevRows,VisualAdapter,valid_corners


@torch.no_grad()
def main(out):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise ValueError('CPU only')
    start=time.monotonic();cpu=time.process_time()
    bank=DevRows(qf)
    k=next(k for k in bank.frames if bank.truth(k,'cpu')['labels'].numel())
    f=bank.frames[k];gt=bank.truth(k,'cpu');x=qf.tensor(f,tf,'cpu')
    proposals,_=bank.proposals(k,'cpu')
    d=model.decoder
    captured=[]
    def collect(_m,args,kw):
        captured.append((args,kw))
    h=d.decoder.register_forward_pre_hook(collect,with_kwargs=True)
    try:native=model(x)
    finally:h.remove()
    (args,kw),=captured
    spatial,content,refs,mem,shapes=args[:5]
    native_ref=refs.sigmoid()[0]
    sampled=qf.sample_content(mem,shapes,d.valid_mask,native_ref,valid_corners(d,shapes,'cpu'))
    swapped=d.decoder(spatial,sampled,refs,*args[3:],**kw)
    cos=F.cosine_similarity(content,sampled,dim=-1)[0]
    cxy=lambda value:box_convert(value,'cxcywh','xyxy')
    box_overlap=box_iou(cxy(swapped[0][-1,0]),cxy(native['pred_boxes'][0])).diag()
    from engine.edgecrafter.matcher import HungarianMatcher
    match=HungarianMatcher(dict(cost_class=2,cost_bbox=5,cost_giou=2),use_focal_loss=True)
    pairs={}
    for arm,path in ('first_cpu_update',B/'smoke-a'/'last.pt'),('final486',B/'main'/'last.pt'):
        ck=torch.load(path,map_location='cpu',weights_only=True)
        head=VisualAdapter(d.hidden_dim).eval()
        head.load_state_dict(ck['adapter'],strict=True)
        p=head.refine(qf,d,captured[0],proposals)
        i,j=match(p,[gt])['indices'][0]
        old_io=box_iou(cxy(proposals['boxes'][i]),cxy(gt['boxes'][j])).diag().tolist()
        new_io=box_iou(cxy(p['pred_boxes'][0,i]),cxy(gt['boxes'][j])).diag().tolist()
        pairs[arm]=dict(matched=len(i),
            original_prior_cls_correct=int((proposals['classes'][i]==gt['labels'][j]).sum()),
            model_cls_correct=int((p['pred_logits'][0,i].argmax(1)==gt['labels'][j]).sum()),
            assigned_original_prior_iou=old_io,assigned_refined_iou=new_io,
            newly_matched_from_below_50=sum(a<.5<=b for a,b in zip(old_io,new_io)),
            assigned_from_below_50=sum(a<.5 for a in old_io))
    z=dict(scope='one official B700 Dev frame reused from CPU smoke; no evaluation claims',
           native_query_pairs=len(native_ref),exact_ref_unchanged=True,
           median_native_token_vs_center_cos=float(cos.median()),
           median_native_vs_substituted_final_iou=float(box_overlap.median()),
           native_final_same_argmax=int((native['pred_logits'][0].argmax(1)==swapped[1][-1,0].argmax(1)).sum()),
           native_final_iou_lt_50=int((box_overlap<.5).sum()),pair_probe=pairs,
           wall_s=time.monotonic()-start,cpu_s=time.process_time()-cpu)
    with out.open('x') as f:json.dump(z,f,indent=2)
    print(json.dumps(z),flush=True)


if __name__=='__main__':
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise ValueError('CPU only')
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    start_load=time.monotonic();cpu_load=time.process_time()
    model,_,tf=qf.load('cpu')
    print(json.dumps(dict(cpu_load_s=time.process_time()-cpu_load,wall_load_s=time.monotonic()-start_load)),flush=True)
    main(Path(sys.argv[1]))

