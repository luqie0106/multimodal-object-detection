"""Frozen B2 guidance-only H229 continuation helpers; no launch/scoring on import.

The calling frozen service supplies the same-authority NRF and B2 modules and
handles original GPU lease, receipt deadlines, verified hashes and H229 frame set.
"""
from __future__ import annotations

DENSE_SHA = "3bf95f4ecb9bbb246d15d86327c722045d16b6c7e49a269c677162f46303669c"
OLD_B2_SHA = "42c813e597f86e528c8e65feacc4adc4c6bdf3b469cec8edeca7ee7996ad0c98"
OLD_QF_SHA = "7d04d5ace72937646ef5ff43c8e89c787a544c17795c795a788204de56a35400"
GUIDE_POOLS = ('E','R','D')
ADD_WEIGHT = 2.

def geometry_guide(rows, device):
    """Exact guide geometry operations of DevRows.proposals; no fake query IDs."""
    import torch
    from torchvision.ops import batched_nms, box_convert
    from ensemble_boxes import weighted_boxes_fusion
    assert set(rows)==set(GUIDE_POOLS)
    streams=[]
    for kind in GUIDE_POOLS:
        r=torch.as_tensor(rows[kind],dtype=torch.float64,device='cpu').float()
        assert r.ndim==2 and r.shape[1]==6 and torch.isfinite(r).all()
        cls=r[:,0].long()
        b=box_convert(r[:,1:5], 'cxcywh','xyxy').clamp(0.,1.)
        valid=(r[:,5]>=.001)&(b[:,2:]>b[:,:2]).all(1)
        ii=valid.nonzero().flatten()
        ix=ii[batched_nms(b[valid].float(),r[valid,5].float(),cls[valid],.70)[:100]]
        streams.append((b[ix],r[ix,5],cls[ix]))
    boxes,conf,labels=weighted_boxes_fusion(
        *[[a[i].numpy() for a in streams] for i in range(3)],weights=[2.,4.,4.],iou_thr=.75,skip_box_thr=.001)
    raw,rr,rl=[],[],[]
    seen=set()
    for i in range(max(map(lambda a:len(a[0]),streams),default=0)):
        for b,s,c in streams:
            if i>=len(b):continue
            key=(int(c[i]),*(round(float(v),6) for v in b[i]))
            if key in seen:continue
            seen.add(key);raw.append(b[i].tolist());rr.append(float(s[i]));rl.append(int(c[i]))
            if len(raw)==64:break
        if len(raw)==64:break
    n=min(len(boxes),64)
    # B2.frozen_branches consumes only these three keys, never the old lineage IDs.
    return dict(boxes=box_convert(torch.tensor(boxes[:n].tolist()+raw,dtype=torch.float32,device=device).reshape(-1,4),'xyxy','cxcywh'),
                classes=torch.tensor(labels[:n].tolist()+rl,dtype=torch.long,device=device),
                scores=torch.tensor(conf[:n].tolist()+rr,dtype=torch.float32,device=device))

def native_deim_geometry(ex, frames, device='cuda'):
    """Yield original NRF D_A FP32 post rows only; caller must handle GPU lease."""
    import torch
    from pathlib import Path
    assert device=='cuda'
    ids=list(frames)  # retained receipt witnesses first, then sealed missing IDs
    model,post,cap,dl=ex.loader('D','H',ids,device)
    cap.attach()
    with torch.inference_mode(),torch.autocast(device_type=device,enabled=False):
        for x,y in dl:
            image_id=int(y[0]['image_id'])
            f=frames[image_id]; W,H=f['width'],f['height']
            assert tuple(y[0]['orig_size'].tolist())==(W,H)
            raw=model(x.to(device)); h=cap.get(raw)
            out=post(raw,torch.tensor([[W,H]],device=device))[0]
            # Same producer and physical geometry conversion; no persistent visual feature.
            rows=ex.gather(raw,out,h,(W,H),post,'D')['rows']
            yield Path(f['file_name']).stem,rows.tolist()

def guidance_only(qf,b2,eval_b2,model,post,tf,frame,guide,expected_native,device='cuda'):
    """Original B2 NATIVE/GUIDANCE producer only; never loads/trains a learned head."""
    import torch
    assert qf.PINS[qf.CK]==DENSE_SHA and device=='cuda'
    with torch.no_grad():
        x=qf.tensor(frame,tf,device)
        with torch.autocast(device_type=device,dtype=torch.bfloat16):
            native,aux=b2.frozen_branches(model,x,guide)
        n=qf.post_rows(native,post,frame,torch)
        # JSON restores tuples as lists; verify class, geometry, score and ordinals.
        assert list(map(list,n))==list(map(list,expected_native)), 'Dense native H600 parity'
        reserve=eval_b2.prediction_rows(qf,post,frame,aux['boxes'],aux['logits'])
        g=eval_b2.union(n,reserve)
    assert len(n)<=100 and len(g)<=100
    return dict(NATIVE=n,GUIDANCE=g),dict(kept_native_reserve_rows=len(reserve),encoder_ids=aux['encoder_ids'].detach().cpu().tolist(),
                                         guide_selected=aux['guide_selected'])

def checked_pool_arms(native, guidance, prior_n, prior_g, target, orig_h371):
    """Seal an exact full-H600 join before any evaluation truth is opened."""
    assert len(target)==600 and len(orig_h371)==371 and orig_h371<=target
    missing=target-orig_h371
    assert len(missing)==229 and native.keys()==guidance.keys()==missing
    assert prior_n.keys()==prior_g.keys()==orig_h371
    return dict(NATIVE={**prior_n,**native},GUIDANCE={**prior_g,**guidance})
