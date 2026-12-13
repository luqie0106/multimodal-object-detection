"""Read-only sidecar for pinned C4 Final100 pre-deploy eval, FP32 b1. No GPU entry point."""
import torch

def observe(head, forward, s, arrays):
    """Call once in place of model(x); keep native postprocessor and legacy TopK fields untouched."""
    from engine.deim.dfine_utils import distance2bbox
    dec=head.decoder
    assert not head.training and dec.eval_idx==5 and not hasattr(dec,'project')
    hs=[]; fdr=[]; refs=[]
    def hidden(module, args, y): hs.append(y.detach())
    def integral(module, args, y): fdr.append((args[0].detach(),args[1].detach(),y.detach()))
    def anchor(module, args, y): refs.append(y[4].detach())
    handles=[layer.register_forward_hook(hidden) for layer in dec.layers[3:6]]
    handles += [head.integral.register_forward_hook(integral), dec.register_forward_hook(anchor)]
    try:
        o=forward()
    finally:
        for handle in handles: handle.remove()
    assert len(hs)==3 and len(fdr)==6 and len(refs)==1 and refs[0].shape==(1,300,4)
    boxes=[]; raw=[]; logits=[]; corners=[]
    for i,(h,(c,p,d)) in enumerate(zip(hs,fdr[3:]),3):
        boxes.append(distance2bbox(refs[0],d,head.reg_scale))
        raw.append(head.dec_score_head[i](h))
        logits.append(dec.lqe_layers[i](raw[-1],c))
        corners.append(c.reshape(1,300,4,-1))
    assert torch.equal(boxes[-1],o['pred_boxes']) and torch.equal(logits[-1],o['pred_logits'])
    for k,seq in (('_boxes',boxes),('_raw_logits',raw),('_all_logits',logits),('_all_corners',corners)):
        arrays[s+k]=torch.cat(seq,0).detach().cpu().numpy()
    arrays[s+'_ref_initial']=refs[0][0].cpu().numpy()
    if 'support' not in arrays:
        arrays['support']=p.flatten().cpu().numpy()
        arrays['reg_scale']=head.reg_scale.detach().flatten().cpu().numpy()
    return o
