"""Execute exact registered v5 encoder/main decoder/both aux decoders on synthetic feature tensors."""
import inspect,json,os,pathlib
import torch
from torch import nn
import fit,freeze,fused_msda
def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(7102)
    import cv2
    cv2.setNumThreads(1)
    cfg=fit.deps()
    from mmdet.registry import MODELS
    tc=cfg.model.query_head.transformer
    assert cfg.model.query_head.num_query==900 and tc.encoder.with_cp==6 and tc.num_co_heads==2
    tc.encoder.with_cp=-1  # keep v4 real non-reentrant wrapper below, not FairScale
    tc.as_two_stage=True;tc.two_stage_num_proposals=900;tc.with_pos_coord=True
    tx=MODELS.build(tc)
    assert type(tx).__name__=='CoDinoTransformer' and len(tx.encoder.layers)==6 and len(tx.decoder.layers)==6
    actual=pathlib.Path(inspect.getsourcefile(type(tx))).resolve()
    assert actual==fit.HERE/'mmdetection/projects/CO-DETR/codetr/transformer.py'
    aa=[]
    import functools,weakref
    for l in tx.encoder.layers:
        l.forward=functools.partial(freeze._recomputed_call,weakref.ref(l),type(l).forward)
        l._mmd_cpu_region_trace=aa
    tx.init_weights()
    hw=((28,32),(14,16),(7,8),(4,4),(2,2))
    xs=[torch.randn(1,256,h,w,requires_grad=True) for h,w in hw]
    ms=[torch.zeros(1,h,w,dtype=torch.bool) for h,w in hw];ps=[torch.randn_like(x) for x in xs]
    dn_label=torch.randn(1,2,256)
    dn_xy=torch.randn(1,2,4)
    dn_mask=torch.zeros(902,902,dtype=torch.bool);dn_mask[2:,:2]=True
    cs=nn.ModuleList(nn.Linear(256,12) for _ in range(7))
    rs=nn.ModuleList(nn.Linear(256,4) for _ in range(7))
    with torch.autocast('cpu',dtype=torch.bfloat16):
        head=tx(xs,ms,None,ps,dn_label,dn_xy,dn_mask,reg_branches=rs,cls_branches=cs)
        aux0=tx.forward_aux(xs,ms,None,ps,torch.full((1,17,4),.45),head_idx=0,reg_branches=rs,cls_branches=cs)
        aux1=tx.forward_aux(xs,ms,None,ps,torch.full((1,13,4),.51),head_idx=1,reg_branches=rs,cls_branches=cs)
        assert head[0].shape==(6,902,1,256) and aux0[0].shape==(6,17,1,256) and aux1[0].shape==(6,13,1,256)
        loss=sum(a.float().square().mean() for a in (head[0],head[1],head[2],head[3],head[4],
                                                       aux0[0],aux0[1],aux1[0],aux1[1]))
    assert torch.isfinite(loss)
    loss.backward()
    for layer in (tx.encoder.layers[0],tx.decoder.layers[0],tx.aux_pos_trans[0],tx.aux_pos_trans[1]):
        grads=[p.grad for p in layer.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads) and any(g.abs().sum()>0 for g in grads)
    assert len(aa)==12 and all(z==(True,'torch.bfloat16') for z in aa)
    assert all(torch.isfinite(x.grad).all() and x.grad.abs().sum()>0 for x in xs)
    counts=dict(fused_msda.COUNTS)
    assert counts.get('cpu_reference')==30 and counts.get('layout_new')==1 and counts.get('layout_hits')==2
    assert not counts.get('fused_forward') and not counts.get('fused_backward')
    assert not torch.cuda.is_initialized()
    fit.save(fit.HERE/'transformer-cpu.json',dict(status='PASS_CPU_SYNTHETIC_REAL_TRANSFORMER',
        transformer_overlay=str(actual.relative_to(fit.HERE)),regular_queries=900,fixture_dn_queries=2,
        second_path_aux0_queries=17,second_path_aux1_queries=13,levels=hw,
        cpu_real_encoder_decoder_aux=True,all_five_feature_level_backward=True,
        encoder_checkpoint_forward_recompute=aa,dispatch=counts,cuda_initialized=False,native_cubin_executed=False,
        no_dataset_access=True,no_optimizer_step=True))
if __name__=='__main__':main()
