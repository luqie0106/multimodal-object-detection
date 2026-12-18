"""Freeze the original Swin-L in place; keep native Co-DINO topology/state keys."""
import functools,weakref
import torch
from torch.utils.checkpoint import checkpoint
import fit

TRAIN_PATHS={
    'neck':'neck.',
    'encoder':'query_head.transformer.encoder.',
    'decoder':'query_head.transformer.decoder.',
    'query_heads':'query_head.cls_branches.',
    'rpn':'rpn_head.',
    'roi':'roi_head.',
    'atss':'bbox_head.',
}
def tensor_leaves(x):
    if isinstance(x,torch.Tensor): yield x
    elif isinstance(x,(list,tuple)):
        for a in x: yield from tensor_leaves(a)
    elif isinstance(x,dict):
        for a in x.values(): yield from tensor_leaves(a)

def _backbone_call(ref,original,*args,**kwargs):
    b=ref()
    assert b is not None and not b.training
    dev=args[0].device.type
    assert dev in ('cpu','cuda')
    with torch.no_grad(),torch.autocast(dev,dtype=torch.bfloat16,cache_enabled=False):
        y=original(b,*args,**kwargs)
    assert not any(t.requires_grad or t.grad_fn is not None for t in tensor_leaves(y))
    return y

def _mode_call(ref,original,training=True):
    m=ref()
    assert m is not None
    r=original(m,training)
    m.backbone.eval()
    return r

def _recomputed_call(ref,original,*args,**kwargs):
    m=ref()
    assert m is not None
    def fn(*a,**kw):
        trace=getattr(m,'_mmd_cpu_region_trace',None)
        if trace is not None:
            d=next(tensor_leaves(a)).device.type
            trace.append((torch.is_autocast_enabled(d),str(torch.get_autocast_dtype(d))))
        return original(m,*a,**kw)
    if not torch.is_grad_enabled():return fn(*args,**kwargs)
    # PyTorch's non-reentrant implementation retains this device's autocast
    # dtype and restores CPU/device RNG when recomputing; no CPU activation spill.
    return checkpoint(fn,*args,use_reentrant=False,preserve_rng_state=True,**kwargs)

def build(expected):
    c=fit.deps()
    assert c.model.query_head.transformer.encoder.with_cp==6
    # Disable old FairScale wrapper, not any layer. Apply the equivalent
    # checkpoint regions with the native torch implementation after loading.
    c.model.query_head.transformer.encoder.with_cp=-1
    m,ident=fit.init(torch,c,expected)
    b=m.backbone
    bb_orig=type(b).forward
    assert type(b).__name__=='SwinTransformer' and getattr(b,'_mmd_frozen',False) is False
    assert any(p.requires_grad for p in b.parameters())
    b.requires_grad_(False)
    for p in b.parameters():p.grad=None
    b.eval()
    # Keep state_dict keys and optimizer paths; no shadow module or weight cache.
    b.forward=functools.partial(_backbone_call,weakref.ref(b),bb_orig)
    b._mmd_frozen=True
    m.train=functools.partial(_mode_call,weakref.ref(m),type(m).train)
    enc=m.query_head.transformer.encoder
    assert len(enc.layers)==6
    for layer in enc.layers:
        assert layer.forward.__func__ is type(layer).forward
        layer.forward=functools.partial(_recomputed_call,weakref.ref(layer),type(layer).forward)
    assert all(p.requires_grad==not_backbone for n,p in m.named_parameters()
               for not_backbone in [not n.startswith('backbone.')])
    m.train()
    return m,ident

def opt_groups(m):
    pp=list(m.named_parameters())
    bb={id(p) for n,p in pp if n.startswith('backbone.')}
    q=[p for n,p in pp if not n.startswith('backbone.') and p.requires_grad]
    assert q and not (bb & {id(p) for p in q})
    assert all(p.dtype==torch.float32 for p in q)
    assert len(q)==len({id(p) for p in q})
    return q

def signature(m):
    return [(n,id(t),t._version,str(t.dtype),tuple(t.shape))
            for n,t in list(m.backbone.named_parameters())+list(m.backbone.named_buffers())]

def check_immutable(m,before):
    assert signature(m)==before, 'Swin parameter/buffer object, dtype or tensor version changed'
    assert all(not x.training for x in m.backbone.modules())
    assert all(p.grad is None and not p.requires_grad for p in m.backbone.parameters())

def group_grad(m):
    params=dict(m.named_parameters())
    out={}
    for component,prefix in TRAIN_PATHS.items():
        pp=[(n,p) for n,p in params.items() if n.startswith(prefix) and p.grad is not None]
        assert pp, ('no gradient path',component)
        sq=torch.stack([p.grad.detach().norm().square() for _,p in pp])
        assert bool(sq.isfinite().all())
        rank=int(sq.argmax())
        val=float(sq.sum().sqrt())
        assert val>0., ('zero gradient group',component)
        out[component]=dict(count=len(pp),norm=val,witness_param=pp[rank][0])
    return out

def install_precision_checks(device):
    """No-grad matcher instrumentation; FP32 already provided by fit.safe_loss."""
    from mmdet.models.task_modules.assigners.hungarian_assigner import HungarianAssigner
    original=HungarianAssigner.assign
    seen=[]
    @functools.wraps(original)
    def guarded(self,pred_instances,gt_instances,*a,**kw):
        observed={k:str(v.dtype) for k,v in pred_instances.items()
                  if isinstance(v,torch.Tensor) and v.is_floating_point()}
        assert observed and all(dt=='torch.float32' for dt in observed.values()), observed
        assert not torch.is_autocast_enabled(device),'Hungarian ran under AMP'
        seen.append(observed)
        return original(self,pred_instances,gt_instances,*a,**kw)
    HungarianAssigner.assign=guarded
    return seen

def sizes(m):
    p={n:(p.numel(),p.numel()*p.element_size()) for n,p in m.named_parameters()}
    b=[x for n,x in p.items() if n.startswith('backbone.')]
    t=[x for n,x in p.items() if not n.startswith('backbone.')]
    return dict(backbone_parameters=sum(a for a,_ in b),backbone_param_bytes=sum(a for _,a in b),
                backbone_buffers_bytes=sum(t.numel()*t.element_size() for t in m.backbone.buffers()),
                trainable_parameters=sum(a for a,_ in t),trainable_param_bytes=sum(a for _,a in t),
                trainable_param_tensors=len(t),
                adamw_fp32_moment_bytes_analytical=2*sum(a for _,a in t),
                frozen_grad_and_two_moments_saved_bytes_analytical=3*sum(a for _,a in b))
