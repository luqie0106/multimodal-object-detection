"""Pinned MMCV 1.5.0 CPU reference/optional fused identical operator boundary."""
from collections import Counter
from importlib import import_module
from importlib.util import spec_from_loader
from types import ModuleType
import functools
import inspect
import sys
import textwrap

import torch
from torchvision import ops as tv

CALLS = Counter()
_GPU = None
_REFERENCE = None


def _validate(value, shapes, starts, locations, weights):
    if value.ndim != 4 or shapes.ndim != 2 or shapes.shape[-1] != 2:
        raise ValueError("native MSDA value/layout")
    b, s, h, c = value.shape
    if locations.ndim != 6 or locations.shape[0] != b or locations.shape[2] != h or locations.shape[3] != len(shapes) or locations.shape[-1] != 2:
        raise ValueError("native MSDA sampling contract")
    if locations.shape[:-1] != weights.shape:
        raise ValueError("native MSDA attention shape")
    levels = shapes.prod(1) if not value.is_cuda else None
    if not value.is_cuda and starts is not None and (starts.shape != levels.shape or not torch.equal(starts, torch.cat((levels.new_zeros(1), levels.cumsum(0)[:-1])))):
        raise ValueError("incorrect native level starts")
    if not value.is_cuda and int(levels.sum()) != s:
        raise ValueError("incorrect native length")


def _apply(value, shapes, starts, locations, weights, step):
    _validate(value, shapes, starts, locations, weights)
    with torch.autocast(value.device.type, enabled=False):
        if value.is_cuda:
            if _GPU is None:
                raise RuntimeError("Route B CUDA requires the separately qualified fused MSDA backend")
            CALLS["msda_cuda_fused"] += 1
            ans = _GPU.apply(value.float(), shapes, starts, locations.float(), weights.float(), step)
        else:
            CALLS["msda_cpu_reference"] += 1
            ans = _REFERENCE(value.float(), shapes, locations.float(), weights.float())
        return ans.contiguous().to(value.dtype)


class MSDA:
    apply = staticmethod(_apply)


def msda_reference(value, value_spatial_shapes, sampling_locations, attention_weights):
    if value.is_cuda:
        raise RuntimeError("Unexpected fallback from Route B fused CUDA MSDA")
    return _apply(value, value_spatial_shapes, None, sampling_locations, attention_weights, 64)


def roi(x, boxes, output_size, spatial_scale=1., sampling_ratio=0, pool_mode="avg", aligned=True):
    if pool_mode != "avg":
        raise NotImplementedError("Unsupported non-avg RoIAlign")
    CALLS["roi_align"] += 1
    with torch.autocast(x.device.type, enabled=False):
        return tv.roi_align(x.float(), boxes.float(), output_size, spatial_scale, sampling_ratio, aligned).to(x.dtype)


def _roi_forward(self, input, rois):
    return roi(input, rois, self.output_size, self.spatial_scale, self.sampling_ratio, self.pool_mode, self.aligned)


def nms(boxes, scores, iou_threshold, offset):
    CALLS["nms"] += 1
    with torch.autocast(boxes.device.type, enabled=False):
        b = boxes.float()
        if offset == 1:
            b = b.clone()
            b[:, 2:4] += 1.
        elif offset != 0:
            raise ValueError("Invalid MMCV NMS offset")
        return tv.nms(b, scores.float(), iou_threshold)


@torch.no_grad()
def _focal(inp, tgt, weight, out, gamma, alpha, backwards):
    # MMCV sigmoid focal CUDA formula, background target equals C.
    if inp.ndim != 2 or tgt.shape != inp.shape[:1] or tgt.dtype != torch.long:
        raise ValueError("unexpected focal input")
    with torch.autocast(inp.device.type, enabled=False):
        x = inp.float() if inp.dtype != torch.float64 else inp
        p = x.sigmoid()
        q = 1-p
        lo = torch.finfo(torch.float32).tiny
        lp, lq = p.clamp_min(lo).log(), q.clamp_min(lo).log()
        match = tgt[:, None].eq(torch.arange(x.size(1), device=x.device)[None, :])
        if backwards:
            pos = -alpha*q.pow(gamma)*(q-gamma*p*lp)
            neg = -(1-alpha)*p.pow(gamma)*(gamma*q*lq-p)
        else:
            pos = -alpha*q.pow(gamma)*lp
            neg = -(1-alpha)*p.pow(gamma)*lq
        v = torch.where(match, pos, neg)
        if weight.numel():
            if weight.shape != (inp.size(1),) or not bool(((tgt >= 0)&(tgt < inp.size(1))).all()):
                raise ValueError("MMCV weighted focal outside defined domain")
            v.mul_(weight.index_select(0,tgt).to(x.dtype)[:,None])
        out.copy_(v)


def focal_forward(input, target, weight, output, gamma, alpha):
    CALLS["focal_forward"] += 1
    return _focal(input, target, weight, output, gamma, alpha, False)


def focal_backward(input, target, weight, grad_input, gamma, alpha):
    CALLS["focal_backward"] += 1
    return _focal(input, target, weight, grad_input, gamma, alpha, True)


def install(gpu_module=None):
    global _GPU, _REFERENCE
    import mmcv
    if mmcv.__version__ != "1.5.0":
        raise RuntimeError("MMCV native API version drift")
    if gpu_module is not None:
        _GPU = import_module(gpu_module)
        if not callable(getattr(_GPU, "apply", None)):
            raise ValueError("Expected fused_msda.apply, not an unverified shim")
    if _REFERENCE is not None:
        return

    class DeferredOps(ModuleType):
        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            def unavailable(*a, **kw):
                raise NotImplementedError("Unadmitted legacy MMCV op execution: " + name)
            return unavailable

    if "mmcv._ext" in sys.modules:
        raise RuntimeError("Unexpected preloaded legacy binary extension")
    stub = DeferredOps("mmcv._ext")
    stub.__spec__ = spec_from_loader(stub.__name__, loader=None)
    stub.nms = nms
    stub.sigmoid_focal_loss_forward = focal_forward
    stub.sigmoid_focal_loss_backward = focal_backward
    sys.modules[stub.__name__] = stub
    import mmcv.ops as ops
    ms = import_module("mmcv.ops.multi_scale_deform_attn")
    _REFERENCE = ms.multi_scale_deformable_attn_pytorch
    ms.MultiScaleDeformableAttnFunction = ops.MultiScaleDeformableAttnFunction = MSDA
    ms.multi_scale_deformable_attn_pytorch = ops.multi_scale_deformable_attn_pytorch = msda_reference
    rs = import_module("mmcv.ops.roi_align")
    rs.RoIAlign.forward = _roi_forward
    rs.roi_align = ops.roi_align = roi


def rpn_float32_boundary():
    rpn = import_module("mmdet.models.dense_heads.rpn_head")
    original = rpn.batched_nms
    @functools.wraps(original)
    def fp32(boxes, scores, *a, **kw):
        CALLS["rpn_nms_fp32_boundary"] += 1
        with torch.autocast(boxes.device.type, enabled=False):
            return original(boxes.float(), scores.float(), *a, **kw)
    rpn.batched_nms = fp32


_NATIVE_LAYOUT = """spatial_shapes = torch.as_tensor(
        spatial_shapes, dtype=torch.long, device=feat_flatten.device)
    level_start_index = torch.cat((spatial_shapes.new_zeros(
        (1, )), spatial_shapes.prod(1).cumsum(0)[:-1]))"""
_FUSED_LAYOUT = """spatial_shapes, level_start_index = _route_b_layout(
        tuple(spatial_shapes), feat_flatten.device)"""


def bind_gpu_layout(transformer):
    """Rebind the two pinned native metadata constructors, no graph math changes.

    Native mlvl_feats loops already produce the exact host shape tuple. CUDA
    registration must occur there rather than .tolist() on GPU inside MSDA.
    CPU path remains the original methods. No model/operator fallback.
    """
    if _GPU is None or not callable(getattr(_GPU, "layout", None)):
        raise ValueError("Need the verified fused MSDA layout+apply interface")
    cls = type(transformer)
    for method in ("forward", "forward_aux"):
        f = getattr(cls, method)
        s = textwrap.dedent(inspect.getsource(f))
        if s.count(_NATIVE_LAYOUT) != 1:
            raise ValueError("Native metadata construction is not the pinned two-site contract")
        namespace = dict(f.__globals__, _route_b_layout=_GPU.layout)
        exec(compile(s.replace(_NATIVE_LAYOUT, _FUSED_LAYOUT),
                     inspect.getsourcefile(f), "exec"), namespace)
        setattr(transformer, method, namespace[method].__get__(transformer, cls))
