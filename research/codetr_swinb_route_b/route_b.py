"""Co-Deformable-DETR native Swin-B isolated transfer, not a scheduler/trainer."""
import base64
import contextlib
import copy
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import cv2
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

import ops

WEIGHT_SHA = "56b80502c1b57cd8ffe272c66fb005158d4a25243102dd1a4396d98d5af7b2ba"
WEIGHT_SIZE = 507000751
UPSTREAM = "26653521e47157fdd819e764b4bb949057ea9f3b"
ANN_SHA = "c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694"
CONFIG = "projects/configs/co_deformable_detr/co_deformable_detr_swin_base_3x_coco.py"
BASE = "projects/configs/co_deformable_detr/co_deformable_detr_r50_1x_coco.py"
CLASSES = 12
SIZES = (192, 1024)
TRAIN_PATHS = {
    "neck": "neck.", "encoder": "query_head.transformer.encoder.",
    "decoder": "query_head.transformer.decoder.", "query_cls": "query_head.cls_branches.",
    "query_box": "query_head.reg_branches.", "rpn": "rpn_head.",
    "roi": "roi_head.", "atss": "bbox_head.",
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            x = f.read(1 << 20)
            if not x:
                return h.hexdigest()
            h.update(x)


def verify_source(source):
    def git(*a):
        return subprocess.check_output(["git", "-C", str(source), *a], text=True).strip()
    if git("rev-parse", "HEAD") != UPSTREAM or git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("route B requires the exact upstream tracked source")
    return {x: sha(source / x) for x in (CONFIG, BASE, "LICENSE")}


def seed_everywhere(seed=46):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def read_state(weight):
    digest = sha(weight)
    if weight.stat().st_size != WEIGHT_SIZE or digest != WEIGHT_SHA:
        raise ValueError("official Swin-B detector checkpoint identity failure")
    # Trust only tensors and primitive metadata, not arbitrary pickle code.
    try:
        raw = torch.load(weight, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError as e:
        if "mmap can only" not in str(e):
            raise
        raw = torch.load(weight, map_location="cpu", weights_only=True)
    if not isinstance(raw, dict) or "state_dict" not in raw:
        raise ValueError("Unexpected official checkpoint packing")
    x = raw["state_dict"]
    if not x or any(not isinstance(t, torch.Tensor) for t in x.values()):
        raise ValueError("Unexpected official detector state")
    return x


def known_class_change(key):
    if key.startswith("query_head.cls_branches.") and key.endswith((".weight", ".bias")):
        return (80, CLASSES)
    if key.startswith("bbox_head.0.atss_cls.") and key.endswith((".weight", ".bias")):
        return (80, CLASSES)
    if key.startswith("roi_head.0.bbox_head.fc_cls.") and key.endswith((".weight", ".bias")):
        return (81, CLASSES+1)
    if key.startswith("roi_head.0.bbox_head.fc_reg.") and key.endswith((".weight", ".bias")):
        return (4*80, 4*CLASSES)
    return (None, None)


def strict_transfer(model, raw):
    state = model.state_dict()
    missing, extra = state.keys()-raw.keys(), raw.keys()-state.keys()
    if missing or extra:
        raise ValueError(("checkpoint keys are not an exact set", sorted(missing), sorted(extra)))
    loaded, reset = [], {}
    for k, t in state.items():
        s = raw[k]
        if s.shape == t.shape:
            if s.dtype != t.dtype:
                raise ValueError((k, "unapproved state dtype drift", s.dtype, t.dtype))
            state[k] = s
            loaded.append(k)
        else:
            old, new = known_class_change(k)
            if not s.ndim or not t.ndim or (s.shape[0], t.shape[0]) != (old, new) or s.shape[1:] != t.shape[1:] or s.dtype != t.dtype:
                raise ValueError((k, "unapproved checkpoint mismatch", list(s.shape), list(t.shape)))
            reset[k] = [list(s.shape), list(t.shape)]
    if len(reset) != 20 or not (any(k.startswith("query_head.cls_branches.") for k in reset) and
            any(k.startswith("roi_head.0.bbox_head.fc_cls.") for k in reset) and
            any(k.startswith("roi_head.0.bbox_head.fc_reg.") for k in reset) and
            any(k.startswith("bbox_head.0.atss_cls.") for k in reset)):
        raise ValueError("12-class reset did not cover all explicitly dependent heads")
    model.load_state_dict(state, strict=True)
    if any(not torch.equal(v, raw[k]) for k, v in model.state_dict().items() if k not in reset):
        raise ValueError("inherited parameters/buffers not exactly inherited")
    return dict(weights_sha256=WEIGHT_SHA, weights_bytes=WEIGHT_SIZE,
                loaded=len(loaded), class_dependent_reset=reset, missing=[], extra=[],
                inherited_groups=sorted({k.split(".")[0] for k in loaded}))


def floating_to_fp32(x):
    if isinstance(x, torch.Tensor):
        return x.float() if x.is_floating_point() else x
    if isinstance(x, (tuple,list)):
        return type(x)(floating_to_fp32(y) for y in x)
    if isinstance(x, dict):
        # Preserve MMCV ConfigDict and attribute-access semantics; the first
        # CPU proposal run caught this legacy API distinction.
        z = copy.copy(x)
        for k,y in x.items():
            z[k] = floating_to_fp32(y)
        return z
    return x


def pin_precision(model):
    from mmdet.core.bbox.assigners.hungarian_assigner import HungarianAssigner
    # MMCV's old decorators key on fp16_enabled and don't recognize external
    # CPU/CUDA BF16 autocast. Harden the exact legacy entry boundaries only.
    def fp32_call(fn):
        @functools.wraps(fn)
        def inner(*a, **kw):
            dev = next(model.parameters()).device.type
            with torch.autocast(dev, enabled=False):
                return fn(*floating_to_fp32(a), **floating_to_fp32(kw))
        return inner

    replaced = []
    for path, obj, names in (
        ("query", model.query_head, ("loss", "loss_aux", "get_bboxes")),
        ("rpn", model.rpn_head, ("loss", "get_bboxes")),
        ("roi", model.roi_head[0].bbox_head, ("loss",)),
        ("atss", model.bbox_head[0], ("loss",)),
    ):
        for k in names:
            f = getattr(obj, k)
            setattr(obj, k, fp32_call(f))
            replaced.append(path+"."+k)
    calls = []
    assigner = model.query_head.assigner
    if not isinstance(assigner, HungarianAssigner):
        raise TypeError("not the original DETR assignment")
    assign = assigner.assign
    @functools.wraps(assign)
    def validate(bbox_pred, cls_pred, gt_bboxes, *a, **kw):
        dev = bbox_pred.device.type
        if torch.is_autocast_enabled(dev) or any(x.dtype != torch.float32 for x in (bbox_pred, cls_pred, gt_bboxes)):
            raise TypeError("Hungarian costs not FP32")
        calls.append((len(bbox_pred), len(gt_bboxes)))
        return assign(bbox_pred, cls_pred, gt_bboxes, *a, **kw)
    assigner.assign = validate
    ops.rpn_float32_boundary()
    return replaced, calls


def build(source, weight, gpu_backend=None):
    manifest = verify_source(source)
    sys.path.insert(0, str(source))
    ops.install(gpu_backend)
    from mmcv import Config
    import projects.models
    from mmdet.models import build_detector
    c = Config.fromfile(str(source / CONFIG))
    m = c.model
    assert m.backbone.type == "SwinTransformerV1" and m.backbone.embed_dim == 128
    assert m.backbone.depths == [2,2,18,2] and m.backbone.num_heads == [4,8,16,32]
    assert m.backbone.window_size == 12 and m.backbone.out_indices == (1,2,3)
    assert m.neck.num_outs == 4 and m.query_head.num_query == 300
    assert m.query_head.transformer.encoder.num_layers == m.query_head.transformer.decoder.num_layers == 6
    assert len(m.roi_head) == len(m.bbox_head) == 1 and m.rpn_head.type == "RPNHead"
    m.backbone.pretrained = None  # full detector checkpoint supersedes classification parent
    m.query_head.num_classes = CLASSES
    m.roi_head[0].bbox_head.num_classes = CLASSES
    m.bbox_head[0].num_classes = CLASSES
    raw = read_state(weight)
    model = build_detector(m)
    model.init_weights()
    receipt = strict_transfer(model, raw)
    del raw
    assert model.with_pos_coord and model.with_query_head and model.with_rpn and model.with_roi_head
    if gpu_backend is not None:
        ops.bind_gpu_layout(model.query_head.transformer)
    return model, receipt, manifest


def freeze_profile(model, route):
    if route not in ("frozen", "last-stage"):
        raise ValueError("unknown transfer option")
    b = model.backbone
    b.requires_grad_(False)
    counts = {}

    def paired_recompute(block):
        orig = block.forward
        name = f"stage3-block{len(counts)}"
        counts[name] = 0
        @functools.wraps(orig)
        def staged(x, mask):
            H, W = block.H, block.W
            def body(x, mask):
                counts[name] += 1
                if (block.H, block.W) != (H, W):
                    raise RuntimeError("Swin native shape changed before backward replay")
                return orig(x, mask)
            return checkpoint(body, x, mask, use_reentrant=False, preserve_rng_state=True)
        block.forward = staged

    if route == "last-stage":
        b.layers[3].requires_grad_(True)
        b.norm3.requires_grad_(True)
        assert not b.layers[3].use_checkpoint  # no nesting of the upstream reentrant wrapper
        for block in b.layers[3].blocks:
            paired_recompute(block)

    tr = model.train
    @functools.wraps(tr)
    def train(mode=True):
        tr(mode)
        b.eval()
        if mode and route == "last-stage":
            b.layers[3].train(True)
            b.norm3.train(True)
        return model
    model.train = train
    f = b.forward
    def forward(x):
        guard = torch.no_grad() if route == "frozen" else contextlib.nullcontext()
        with guard, torch.autocast(x.device.type, dtype=torch.bfloat16, cache_enabled=False):
            y = f(x)
        if route == "frozen" and any(t.requires_grad or t.grad_fn is not None for t in y):
            raise ValueError("frozen Swin retained autograd")
        if route == "last-stage" and torch.is_grad_enabled() and b.layers[3].training:
            assert not y[0].requires_grad and not y[1].requires_grad and y[2].requires_grad
        return y
    b.forward = forward
    model.train()
    return counts


def snapshot(model, frozen_only):
    x = []
    for n, p in model.backbone.named_parameters():
        if not frozen_only or not p.requires_grad:
            # Tensor counters do not catch illicit .data writes; include bytes.
            x.append((n,id(p),p._version,hashlib.sha256(p.detach().cpu().numpy()).hexdigest()))
    for n, p in model.backbone.named_buffers():
        x.append((n,id(p),p._version,hashlib.sha256(p.detach().cpu().numpy()).hexdigest()))
    return x


def grad_groups(model, route):
    path = TRAIN_PATHS.copy()
    if route == "last-stage":
        path.update(last_stage="backbone.layers.3.", last_output_norm="backbone.norm3.")
    found, watch = {}, {}
    for group, pref in path.items():
        pp = [(n,p) for n,p in model.named_parameters() if n.startswith(pref) and p.grad is not None]
        if not pp:
            raise RuntimeError(("no real gradient path", group))
        norms = torch.stack([q.grad.detach().float().norm() for n,q in pp])
        if not torch.isfinite(norms).all() or not (norms != 0).any():
            raise FloatingPointError(("dead or nonfinite gradient", group))
        n,q = pp[int(norms.argmax())]
        found[group] = dict(norm=float(norms.norm()), tensors=len(pp))
        watch[group] = (q, q.detach().clone())
    return found, watch


def witness(p, area, device="cpu"):
    if area not in SIZES:
        raise ValueError("only measured reduced CPU fixture and native 1024-scale contract")
    data = p if isinstance(p,dict) else json.loads(Path(p).read_bytes())
    if data["annotation_sha256"] != ANN_SHA or data["data"] != "MMD fixed Train1400":
        raise ValueError("non-authorized annotation")
    bb = base64.b64decode(data["base64"], validate=True)
    if hashlib.sha256(bb).hexdigest() != data["image_sha256"]:
        raise ValueError("Train1400 image provenance changed")
    x = cv2.imdecode(np.frombuffer(bb, dtype=np.uint8),cv2.IMREAD_COLOR)
    oh, ow = x.shape[:2]
    assert (ow,oh) == (data["width"],data["height"])
    scale = math.sqrt((area*area)/(ow*oh))
    w,h = round(ow*scale),round(oh*scale)
    x = cv2.resize(x,(w,h),interpolation=cv2.INTER_LINEAR)
    # Match original config's ImageNet RGB normalization and Pad divisor 1.
    avg = np.array([123.675,116.28,103.53], np.float32)
    std = np.array([58.395,57.12,57.375], np.float32)
    x = (x[:,:,::-1].astype(np.float32)-avg)/std
    b, l = [], []
    for cat, (xx,yy,ww,hh) in data["labels"]:
        row = [max(0,xx)*w/ow,max(0,yy)*h/oh,min(ow,xx+ww)*w/ow,min(oh,yy+hh)*h/oh]
        if row[0]<row[2] and row[1]<row[3]:
            if not 0 <= cat < CLASSES:
                raise ValueError("label out of range")
            b.append(row);l.append(cat)
    assert b
    meta = dict(img_shape=(h,w,3),ori_shape=(oh,ow,3),pad_shape=(h,w,3),
                batch_input_shape=(h,w),scale_factor=np.array([w/ow,h/oh,w/ow,h/oh],np.float32),
                flip=False,flip_direction=None)
    return (torch.as_tensor(x.transpose(2,0,1).copy(), device=device)[None], [meta],
            [torch.tensor(b,dtype=torch.float32,device=device)],[torch.tensor(l,device=device)])


def extract_levels(m, data):
    img, meta = data[:2]
    with torch.no_grad(), torch.autocast(img.device.type,dtype=torch.bfloat16):
        x=m.extract_feat(img,meta)
    h,w=img.shape[-2:]
    expected=[(math.ceil(h/i),math.ceil(w/i)) for i in (8,16,32,64)]
    if [tuple(t.shape[-2:]) for t in x] != expected:
        raise ValueError("four-level native stride geometry changed")
    return [{"stride":s,"shape":list(t.shape),"dtype":str(t.dtype)}
            for s,t in zip((8,16,32,64),x)]


def update(m,data,route,opt):
    img,meta,b,l=data
    opt.zero_grad(set_to_none=True)
    with torch.autocast(img.device.type,dtype=torch.bfloat16):
        loss=m.forward_train(img,copy.deepcopy(meta),b,l)
    assert {"loss_cls_aux0","loss_cls_aux1","loss_rpn_cls","loss_rpn_bbox"} <= loss.keys()
    z,_ = m._parse_losses(loss)
    if z.dtype != torch.float32 or not torch.isfinite(z):
        raise FloatingPointError("loss not a finite FP32 scalar")
    z.backward()
    grads, watched=grad_groups(m,route)
    if any(p.grad is not None for p in m.backbone.parameters() if not p.requires_grad):
        raise RuntimeError("unexpected frozen gradient")
    opt.step()
    changed={g:not torch.equal(p,x) for g,(p,x) in watched.items()}
    if not all(changed.values()):
        raise ValueError("optimizer update was not effective for all components")
    return dict(loss=float(z.detach()),loss_keys=sorted(loss),gradients=grads,update=changed)
