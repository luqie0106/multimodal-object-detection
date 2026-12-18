"""Exact Swin-B trainability and LR contracts; no GPU entry or scheduling."""
import contextlib
import functools
from collections import Counter
import torch
from torch.utils.checkpoint import checkpoint

PROFILES={"last_stage":(3,), "last_two":(2,3), "full":(0,1,2,3)}
REINIT_HEAD=("query_head.cls_branches.", "roi_head.0.bbox_head.fc_cls.",
             "roi_head.0.bbox_head.fc_reg.", "bbox_head.0.atss_cls.")
BASE_LR=2.5e-5
HEAD_LR=1e-4
STAGE_LR=(1.25e-6,2.5e-6,5e-6,1e-5)


def prefix_stage(n):
    if n.startswith(("patch_embed.","pos_drop.")):
        return 0
    if n.startswith("layers."):
        return int(n.split(".")[1])
    if n.startswith(("norm1.","norm2.","norm3.")):
        return int(n.split(".")[0][-1])
    raise ValueError("Unexpected parameter in exact pinned Swin-B: "+n)


def scope(n, profile):
    if not n.startswith("backbone."):
        if n.startswith(REINIT_HEAD):
            return "new_class_heads", HEAD_LR
        return "inherited_detector", BASE_LR
    k=prefix_stage(n.removeprefix("backbone."))
    return (f"swin_stage{k}",STAGE_LR[k]) if k in PROFILES[profile] else (None,0.)


def set_profile(model, profile):
    active=PROFILES[profile]
    b=model.backbone
    if b.ape or b.frozen_stages!=-1 or tuple(len(t.blocks) for t in b.layers)!=(2,2,18,2):
        raise ValueError("not the pinned original Swin-B stage contract")
    if hasattr(model,"_route_b_transfer_profile"):
        raise RuntimeError("Refuse to stack a second profile onto a live model")
    model._route_b_transfer_profile=profile
    for n,p in model.named_parameters():
        p.requires_grad_(scope(n,profile)[0] is not None)
        if not p.requires_grad:
            p.grad=None

    counts=Counter()
    def install(block,key):
        original=block.forward
        @functools.wraps(original)
        def run(x,mask):
            assert block.training and torch.is_grad_enabled()
            H,W=block.H,block.W
            def fn(x,mask):
                counts[key]+=1
                if (block.H,block.W)!=(H,W):
                    raise RuntimeError("Native Swin shape changed before checkpoint replay")
                return original(x,mask)
            return checkpoint(fn,x,mask,use_reentrant=False,preserve_rng_state=True)
        # Evaluation/no-grad executes the same original block once.
        @functools.wraps(original)
        def forward(x,mask):
            return run(x,mask) if block.training and torch.is_grad_enabled() else original(x,mask)
        block.forward=forward

    for k in active:
        if b.layers[k].use_checkpoint:
            raise ValueError("Refuse to nest native reentrant checkpointing")
        for j,block in enumerate(b.layers[k].blocks):
            install(block,f"L{k}.{j}")
    tr=model.train
    @functools.wraps(tr)
    def train(mode=True):
        tr(mode)
        b.eval()
        if mode:
            if 0 in active:
                b.patch_embed.train(True)
                b.pos_drop.train(True)
            for k in active:
                b.layers[k].train(True)
                if k!=0:
                    getattr(b,f"norm{k}").train(True)
        return model
    model.train=train
    f=b.forward
    @functools.wraps(f)
    def forward(image):
        with torch.autocast(image.device.type,dtype=torch.bfloat16,cache_enabled=False):
            out=f(image)
        if torch.is_grad_enabled() and model.training:
            expect=tuple(k>=min(active) for k in (1,2,3))
            if tuple(x.requires_grad for x in out)!=expect:
                raise ValueError("frozen/trainable Swin feature boundary moved")
        return out
    b.forward=forward
    model.train()
    return counts


def plan(model, profile):
    counts=Counter()
    num=Counter()
    groups={}
    for name,p in model.named_parameters():
        tag,lr=scope(name,profile)
        key="frozen" if tag is None else tag
        counts[key]+=p.numel()
        num[key]+=1
        if p.dtype!=torch.float32:
            raise TypeError("all parameters must retain FP32 master storage")
        if tag is None:
            continue
        # Original architecture's scalar/bias/norm/relative positional tables
        # are not subject to generic weight decay. Dose is otherwise fixed.
        wd=0.0 if (p.ndim<2 or name.endswith(".bias") or "relative_position_bias_table" in name) else .05
        g=groups.setdefault((tag,lr,wd),[])
        g.append(p)
    total=sum(v for k,v in counts.items() if k!="frozen")
    tensor_n=sum(v for k,v in num.items() if k!="frozen")
    memory=dict(parameter_storage_bytes=4*sum(counts.values()),trainable_parameters=total,
        fp32_gradient_upper_bytes=4*total,adamw_fp32_moment_bytes=8*total,
        adamw_fused_scalar_steps_upper_bytes=4*tensor_n,
        fp32_model_buffers_bytes=sum(p.numel()*p.element_size() for p in model.buffers()),
        activation_and_allocator_bytes=None,parameter_count=dict(counts),parameter_tensors=dict(num),
        lr_and_decay=[dict(group=t,lr=lr,weight_decay=wd,parameters=sum(p.numel() for p in a),tensors=len(a))
                      for (t,lr,wd),a in groups.items()])
    return groups,memory


def optimizer(model,profile,*,fused):
    groups,memory=plan(model,profile)
    picked=[dict(params=p,lr=lr,initial_lr=lr,weight_decay=wd,name=tag)
            for (tag,lr,wd),p in groups.items()]
    actual={id(p) for group in picked for p in group["params"]}
    if actual != {id(p) for p in model.parameters() if p.requires_grad}:
        raise ValueError("optimizer and live scope disagree")
    opt=torch.optim.AdamW(picked,betas=(.9,.999),fused=fused)
    assert not opt.state
    return opt,memory


def rate(update, total, warmup=350):
    import math
    if not (0<=update<total) or total<=warmup:
        raise ValueError("outside full training clock")
    if update<warmup:
        return .02+.98*(update/warmup)
    z=(update-warmup)/(total-warmup-1)
    return .10+.90*(1+math.cos(math.pi*z))*.5
