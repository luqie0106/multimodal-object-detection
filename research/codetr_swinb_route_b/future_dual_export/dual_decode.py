"""CPU-tested draft only: two readouts of one existing Co-Deformable forward.

Not imported by #146 and has no evaluation/GPU runner on its own.
"""
import torch

def raw300(logits, boxes, resized_hw):
    if logits.shape!=(300,12) or boxes.shape!=(300,4):
        raise ValueError('expected [300 queries,12 class logits] and sigmoid cxcywh')
    h,w=resized_hw
    if min(h,w)<=1:raise ValueError('invalid admitted resize frame')
    with torch.autocast(logits.device.type,enabled=False):
        cls=logits.float();b=boxes.float()
        if not bool(torch.isfinite(cls).all() and torch.isfinite(b).all()):
            raise ValueError('non-finite native evidence')
        if not bool(((b>=0)&(b<=1)).all()):raise ValueError('not decoder sigmoid boxes')
        s,ids=cls.sigmoid().reshape(-1).topk(300,sorted=True)
        if not bool((s>0).all()):raise ValueError('raw-native positive sigmoid row underflow')
        q,c=ids.div(12,rounding_mode='floor'),ids.remainder(12)
        x,y,bw,bh=b[q].unbind(-1)
        x0=((x-bw/2)*w).clamp(0,w);x1=((x+bw/2)*w).clamp(0,w)
        y0=((y-bh/2)*h).clamp(0,h);y1=((y+bh/2)*h).clamp(0,h)
        if not bool(((x1>x0)&(y1>y0)).all()):
            raise ValueError('degenerate final candidate: no hidden dropping or arbitrary padding')
        norm=torch.stack(((x0+x1)/(2*w),(y0+y1)/(2*h),(x1-x0)/w,(y1-y0)/h,s),dim=1)
        return norm,q,c

def from_existing_outputs(head,outputs,meta):
    if len(meta)!=1 or len(outputs)!=5 or not head.loss_cls.use_sigmoid or head.num_classes!=12:
        raise ValueError('expected sole original flattened sigmoid query readout')
    if head.test_cfg.get('nms') is not None or head.test_cfg.get('max_per_img')!=100 or head.test_cfg.get('score_thr',0)!=0:
        raise ValueError('different locked native100 contract')
    # Preserve exactly the live original head/precision/ties; same invocation
    # consumes precomputed outputs without calling head.forward a second time.
    native=head.get_bboxes(*outputs,meta,rescale=False,with_nms=False)[0]
    b,q,c=raw300(outputs[0][-1,0],outputs[1][-1,0],meta[0]['img_shape'][:2])
    return dict(native100=native,raw300_fp32=(b,q,c))
