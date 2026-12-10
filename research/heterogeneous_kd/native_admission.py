#!/usr/bin/env python3
"""Bounded native DEIMv2 + heterogeneous response-KD engineering admission.

This is a two-arm, two-logical-update smoke on the same two Train1400 images.
It does not train a parent. All detector outputs are native DEIM outputs and
the existing MAL/FGL/DDF criterion is preserved under NativeCriterionWithKD.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import resource
import socket
import sys
import time

ROOT = Path("/home/luqie/projects/mmd")
TRAIN_JSON = ROOT / "runs/data/mmd-r11-coco/train.json"
FINAL60 = ROOT / "runs/ops/rpsb-train-20261208/rgb-60/final-ema.pth"
FINAL60_SHA = "20c9039fcb23301f96a09cf732021dc6320163c7b8f7eaf26fae11874b4077e1"
TRAIN_JSON_SHA = "c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694"
CLASSES = ["person", "boat", "animal", "seat", "sign", "bicycle", "car",
           "ball", "light", "garbage can", "uav", "tricycle"]
SOURCE_SHA = "cb9ad7c72b25ab22388c30631ded5a2ffaf54e897bdd421777d3a482923e5a9e"
SEED = 20261209
RESP = None


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def proc_memory() -> dict:
    out = {"max_rss_platform_units": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    try:
        rel = next(x.split("::", 1)[1] for x in Path("/proc/self/cgroup").read_text().splitlines()
                   if x.startswith("0::"))
        cgroup = Path("/sys/fs/cgroup") / rel.lstrip("/")
        for k in ("memory.current", "memory.peak", "memory.swap.current", "memory.max", "memory.swap.max"):
            p = cgroup / k
            if p.is_file(): out[k] = p.read_text().strip()
    except (OSError, StopIteration):
        pass
    return out


def cpu_contract() -> dict:
    import torch
    if sha(TRAIN_JSON) != TRAIN_JSON_SHA:
        raise ValueError("Fixed Train1400 COCO manifest SHA mismatch")
    data = json.loads(TRAIN_JSON.read_text())
    names = [x["file_name"] for x in data["images"]]
    expected = ["shuming_1344_00000167.png", "003299.png", "shuming_1116_00000046.png",
                "001075.png", "002996.png", "000013_023_00000001.png",
                "000013_040_suppl_00000333.png", "000003_035_00000001.png"]
    if len(names) != 1400 or names[:8] != expected:
        raise ValueError("Train1400 manifest/order differs from the admitted teacher views")
    ids = {Path(n).name: i for i, n in enumerate(names)}
    return {"train_json": str(TRAIN_JSON), "train_json_sha256": TRAIN_JSON_SHA,
            "train_images": len(names), "first8": names[:8], "filename_to_index": ids}


def memory_preflight() -> dict:
    values={}
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(("MemAvailable:","SwapFree:")):
            k,v,*_=line.split();values[k.rstrip(":").lower()+"_kib"]=int(v)
    psi=Path("/proc/pressure/memory").read_text().splitlines()
    some=next(x for x in psi if x.startswith("some "))
    avg10=float(next(x.split("=",1)[1] for x in some.split() if x.startswith("avg10=")))
    if values.get("memavailable_kib",0)<6*1024*1024 or avg10>1:
        raise RuntimeError(f"memory gate failed: {values}, {psi}")
    return {"meminfo":values,"memory_psi":psi,"required_memavailable_kib":6*1024*1024,"psi_avg10_max":1.0}


def load_shared_teacher_cache(path: Path, expected_names: list[str], expected_sha: str, canonical_uint8):
    import numpy as np
    path = Path(path).resolve(strict=True)
    if sha(path) != expected_sha:
        raise ValueError(f"Teacher cache SHA mismatch: {path}")
    with np.load(path, allow_pickle=False) as z:
        required = {"class_logits", "class_probabilities", "boxes_cxcywh", "query_id",
                    "image_names", "canonical_rgb_sha256"}
        if not required <= set(z.files):
            raise ValueError(f"Shared-view cache fields missing: {sorted(required-set(z.files))}")
        rows = {k: z[k].copy() for k in required}
    n = len(expected_names)
    if rows["image_names"].tolist() != expected_names:
        raise ValueError("Teacher image names/order differ from fixed Train1400 slice")
    if rows["class_logits"].shape != (n, 300, 12) or rows["class_probabilities"].shape != (n, 300, 12):
        raise ValueError("Teacher responses must preserve 300x12 class logits/probabilities")
    if rows["boxes_cxcywh"].shape != (n, 300, 4) or rows["query_id"].shape != (n, 300):
        raise ValueError("Teacher query/box shapes differ")
    if not np.array_equal(rows["query_id"], np.broadcast_to(np.arange(300), (n, 300))):
        raise ValueError("Teacher query ids are not the native ordinal contract")
    if canonical_uint8.shape != (n, 1024, 1024, 3) or canonical_uint8.dtype != np.uint8:
        raise ValueError("Expected separate canonical PIL-bilinear RGB uint8 views")
    actual_hashes = [hashlib.sha256(x.tobytes()).hexdigest() for x in canonical_uint8]
    if actual_hashes != rows["canonical_rgb_sha256"].tolist():
        raise ValueError("Canonical RGB pixel SHA mismatch inside teacher cache")
    if not np.isfinite(rows["class_logits"]).all() or not np.isfinite(rows["class_probabilities"]).all():
        raise ValueError("Teacher response cache contains nonfinite values")
    if not np.isfinite(rows["boxes_cxcywh"]).all():
        raise ValueError("Teacher boxes contain nonfinite values")
    if not np.allclose(1/(1+np.exp(-rows["class_logits"])), rows["class_probabilities"], atol=1e-6, rtol=1e-6):
        raise ValueError("Saved teacher probabilities do not match logits")
    return rows, {"path": str(path), "sha256": expected_sha, "bytes": path.stat().st_size,
                  "query_contract": "native ordinal 0..299", "response": "raw class logits + sigmoid probabilities",
                  "box_contract": "native cxcywh normalized on exact saved canonical RGB view"}


def no_sanitize_nonfinite(criterion, torch):
    """Reject nonfinite inputs before pinned DEIM's final nan_to_num cleanup."""
    original = torch.nan_to_num
    calls = {"count": 0}
    def checked(x, *args, **kwargs):
        if torch.is_tensor(x) and x.is_floating_point():
            calls["count"] += 1
            if not torch.isfinite(x).all():
                raise FloatingPointError("native criterion attempted to sanitize a nonfinite loss")
        return original(x, *args, **kwargs)
    torch.nan_to_num = checked
    return calls, original


def tree_fp32(x, torch):
    if torch.is_tensor(x): return x.float() if x.is_floating_point() else x
    if isinstance(x, dict): return {k: tree_fp32(v, torch) for k, v in x.items()}
    if isinstance(x, list): return [tree_fp32(v, torch) for v in x]
    if isinstance(x, tuple): return tuple(tree_fp32(v, torch) for v in x)
    return x


def require_finite_tree(x, torch, path="output"):
    """Reject nonfinite values in actual forward outputs, including nested aux/DN data."""
    if torch.is_tensor(x):
        if x.is_floating_point() and not torch.isfinite(x).all():
            raise FloatingPointError(f"nonfinite floating output at {path}")
        return
    if isinstance(x, dict):
        for key, value in x.items():
            require_finite_tree(value, torch, f"{path}.{key}")
    elif isinstance(x, (list, tuple)):
        for index, value in enumerate(x):
            require_finite_tree(value, torch, f"{path}[{index}]")


def state_sha(state: dict) -> str:
    import torch
    h = hashlib.sha256()
    for k in sorted(state):
        v = state[k]
        h.update(k.encode())
        if torch.is_tensor(v):
            t = v.detach().cpu().contiguous()
            h.update(str(tuple(t.shape)).encode()); h.update(str(t.dtype).encode())
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        else:
            h.update(repr(v).encode())
    return h.hexdigest()


def object_digest(value, torch) -> str:
    """Hash state recursively without keeping multiple full model copies in RAM."""
    h=hashlib.sha256()
    def visit(x,path):
        h.update(path.encode()+b"\0")
        if torch.is_tensor(x):
            t=x.detach().cpu().contiguous()
            h.update(str(tuple(t.shape)).encode());h.update(str(t.dtype).encode())
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(x,dict):
            for k in sorted(x,key=lambda y:repr(y)):visit(x[k],path+"."+repr(k))
        elif isinstance(x,(list,tuple)):
            for i,y in enumerate(x):visit(y,path+f"[{i}]")
        else:h.update(repr(x).encode())
    visit(value,"root")
    return h.hexdigest()


def capture_rng(torch, np):
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all()}


def restore_rng(state, torch, np):
    random.setstate(state["python"]); np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"]); torch.cuda.set_rng_state_all(state["torch_cuda"])


def snapshot_bn(model, torch):
    return {n: v.detach().cpu().clone() for n, v in model.state_dict().items()
            if any(x in n for x in ("running_mean", "running_var", "num_batches_tracked"))}


def finite_losses(losses, torch):
    bad = {k: float(v.detach().float().item()) for k, v in losses.items()
           if torch.is_tensor(v) and not torch.isfinite(v).all()}
    if bad: raise FloatingPointError(f"nonfinite raw loss components before criterion sanitize: {bad}")
    return {k: float(v.detach().float().item()) for k, v in losses.items() if torch.is_tensor(v)}


def build_train_data(out: Path):
    """Use the admitted RPSB source registration/config path; no Train iterator."""
    import argparse
    import torch
    import research.rpsb_train as T
    import research.rpsb_detect_admission as base
    loader, dataset, ctx = T.build_data(ROOT, out, argparse.Namespace(workers=0, smoke_images=0))
    del loader
    # T.build_data verifies/stages the pinned DEIM archive and registers engine.
    from engine.core import YAMLConfig
    cfg = YAMLConfig(str(ROOT / base.CONFIG_REL))
    cfg.yaml_cfg = deepcopy(ctx["config"])
    for key in list(cfg.__dict__):
        if not key.startswith("_") and key in ctx["config"]:
            setattr(cfg, key, deepcopy(ctx["config"][key]))
    cfg.tuning = cfg.resume = None
    return T, base, cfg, dataset, ctx


def image_and_target(dataset, image_name, common_uint8, torch):
    """Load GT with existing deterministic RGB/IR Resize/ConvertBoxes transforms."""
    from PIL import Image
    import numpy as np
    names = {}
    for index, image_id in enumerate(dataset.native.ids):
        rec = dataset.native.coco.loadImgs(image_id)[0]
        names[Path(rec["file_name"]).name] = index
    if image_name not in names: raise ValueError(f"Train image not found: {image_name}")
    image, target = dataset.native.load_item(names[image_name])
    image, target, _ = dataset.crop_transforms(image, target, dataset.native)
    tensor = image.as_subclass(torch.Tensor) if hasattr(image, "as_subclass") else image
    if tuple(tensor.shape) != (6, 1024, 1024): raise ValueError(f"Expected six-channel native transform, got {tensor.shape}")
    native_rgb = (tensor[:3].float().clamp(0,1)*255).round().byte().permute(1,2,0).contiguous().cpu().numpy()
    if not np.array_equal(native_rgb, common_uint8):
        max_delta = int(np.abs(native_rgb.astype("int16")-common_uint8.astype("int16")).max())
        mismatch = int(np.count_nonzero(native_rgb != common_uint8))
        raise ValueError(f"Native student view differs from cached teacher canonical view: pixels={mismatch}, max_delta={max_delta}")
    return tensor[:3].float().contiguous().unsqueeze(0), target


def make_optimizer(model, torch):
    norm_ids=set()
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm) or "norm" in type(module).__name__.lower():
            norm_ids.update(id(p) for p in module.parameters(recurse=False))
    decay, no_decay=[],[]
    for name,p in model.named_parameters():
        if not p.requires_grad: continue
        if id(p) in norm_ids or name.endswith(".bias"):
            no_decay.append(p)
        else:
            decay.append(p)
    groups=[{"params":decay,"lr":1e-5,"weight_decay":1.25e-4},
            {"params":no_decay,"lr":1e-5,"weight_decay":0.0}]
    opt=torch.optim.AdamW(groups,lr=1e-5,betas=(.9,.999),eps=1e-8)
    expected={id(p) for p in model.parameters() if p.requires_grad}
    actual=[id(p) for g in opt.param_groups for p in g["params"]]
    if len(actual)!=len(set(actual)) or set(actual)!=expected:
        raise RuntimeError("AdamW groups do not cover every trainable parameter exactly once")
    return opt,{"trainable_parameters":sum(p.numel() for g in groups for p in g["params"]),
                "decay_parameters":sum(p.numel() for p in decay),"no_decay_parameters":sum(p.numel() for p in no_decay),
                "lr":1e-5,"weight_decay":1.25e-4,"no_decay_norm_bias":True}


def train_update(model, criterion, optimizer, ema, batch, teacher_targets, *, with_kd, step, torch,
                 device=None, precision="bf16", gradient_diagnostics=True, update_guard=None):
    """The shared native optimizer step used by bounded admission and formal fitting.

    ``precision='fp32'`` exists only for CPU execution-path checks. Formal GPU
    runs must use the default BF16 autocast and have already passed the BF16
    runtime check in the caller.
    """
    import numpy as np
    from contextlib import nullcontext
    from _mmd_native_kd_response import NativeCriterionWithKD
    device = torch.device("cuda") if device is None else torch.device(device)
    if precision not in ("bf16", "fp32"):
        raise ValueError(f"Unsupported training precision: {precision}")
    if precision == "bf16" and device.type != "cuda":
        raise ValueError("BF16 formal path requires CUDA")
    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm): module.eval()
    model.detector.backbone.dinov3.eval()
    rgb=torch.cat([x[0] for x in batch],0).to(device, non_blocking=False)
    targets=[x[1] for x in batch]
    targets=[{k:(v.to(device) if torch.is_tensor(v) else v) for k,v in t.items()} for t in targets]
    optimizer.zero_grad(set_to_none=True)
    start=time.monotonic()
    autocast = (torch.autocast(device_type="cuda",dtype=torch.bfloat16)
                if precision == "bf16" else nullcontext())
    with autocast:
        autocast_active = torch.is_autocast_enabled("cuda") if device.type == "cuda" else False
        outputs=model(rgb,None,targets)
    prediction_dtypes = {k: str(outputs[k].dtype) for k in ("pred_logits", "pred_boxes")}
    if precision == "bf16" and (not autocast_active or outputs["pred_logits"].dtype != torch.bfloat16):
        raise RuntimeError(f"BF16 runtime contract failed: {prediction_dtypes}")
    require_finite_tree(outputs, torch)
    outputs=tree_fp32(outputs,torch)
    for key in ("pred_logits", "pred_boxes"):
        if key not in outputs:
            raise RuntimeError(f"missing native prediction field: {key}")
    finite_guard_calls, original_nan_to_num = no_sanitize_nonfinite(criterion,torch)
    try:
        if with_kd:
            wrapper=NativeCriterionWithKD(criterion,geometry_weight=.25,response_weight=.1,quality_weight=.1)
            loss_dict=wrapper(outputs,targets,teacher_targets,epoch=99,step=step,global_step=step,epoch_step=700)
            detail=wrapper.last_detail
        else:
            criterion._clear_cache()
            loss_dict=criterion(outputs,targets,epoch=99,step=step,global_step=step,epoch_step=700)
            detail=[]
    finally:
        torch.nan_to_num=original_nan_to_num
    if any(v.is_floating_point() and v.dtype != torch.float32 for v in loss_dict.values()):
        raise RuntimeError("Criterion losses must be FP32")
    raw=finite_losses(loss_dict,torch)
    native={k:v for k,v in raw.items() if not k.startswith("kd_")}
    kd={k:v for k,v in raw.items() if k.startswith("kd_")}
    loss=sum(loss_dict.values())
    if not torch.isfinite(loss): raise FloatingPointError("nonfinite total loss")
    named=list(model.named_parameters())
    score_params=[p for n,p in named if p.requires_grad and "dec_score_head" in n]
    box_params=[p for n,p in named if p.requires_grad and ("dec_bbox_head" in n or "bbox_embed" in n)]
    shared_params=score_params or box_params
    if not shared_params: raise RuntimeError("No shared decoder score/box gradient probe parameter found")
    param=shared_params[0]
    name=next(n for n,p in named if p is param)
    native_loss=sum(v for k,v in loss_dict.items() if not k.startswith("kd_"))
    kd_loss=sum(v for k,v in loss_dict.items() if k.startswith("kd_")) if kd else loss*0
    def gradient_pair(parameters):
        ng=torch.autograd.grad(native_loss,parameters,retain_graph=True,allow_unused=True)
        kg=torch.autograd.grad(kd_loss,parameters,retain_graph=True,allow_unused=True)
        ns=ks=dot=0.0;used=0
        for ngrad,kgrad in zip(ng,kg):
            if ngrad is not None and not torch.isfinite(ngrad).all():raise FloatingPointError("native parameter gradient nonfinite")
            if kgrad is not None and not torch.isfinite(kgrad).all():raise FloatingPointError("KD parameter gradient nonfinite")
            if ngrad is not None:ns+=float(ngrad.detach().float().square().sum())
            if kgrad is not None:ks+=float(kgrad.detach().float().square().sum())
            if ngrad is not None and kgrad is not None:dot+=float((ngrad.detach().float()*kgrad.detach().float()).sum())
            used+=int(ngrad is not None or kgrad is not None)
        nn=math.sqrt(ns);kn=math.sqrt(ks)
        return {"native_norm":nn,"kd_norm":kn,"dot":dot,"cosine":dot/max(nn*kn,1e-30),"parameter_tensors_used":used}
    score_grad=gradient_pair(score_params) if gradient_diagnostics and score_params else None
    box_grad=gradient_pair(box_params) if gradient_diagnostics and box_params else None
    selected_group=score_grad or box_grad
    nnorm=(selected_group["native_norm"] if selected_group else None)
    knorm=(selected_group["kd_norm"] if selected_group else None)
    dot=(selected_group["dot"] if selected_group else None)
    loss.backward()
    gnorm=torch.nn.utils.clip_grad_norm_(model.parameters(),.1,error_if_nonfinite=True)
    if not torch.isfinite(gnorm): raise FloatingPointError("nonfinite clipped gradient norm")
    before=param.detach().float().clone()
    if update_guard is not None:
        update_guard()
    optimizer.step()
    ema.update(model)
    delta=float((param.detach().float()-before).abs().max())
    if device.type == "cuda": torch.cuda.synchronize(device)
    return {"logical_step":step,"prediction_dtypes":prediction_dtypes,
            "autocast_bf16_active":autocast_active,"criterion_loss_dtypes":sorted({str(v.dtype) for v in loss_dict.values()}),
            "grad_scaler_enabled":False,"losses":raw,"native_loss_sum":float(native_loss.detach()),
            "kd_loss_sum":float(kd_loss.detach()),"kd_detail":detail,"gradient_norm_before_clip":float(gnorm),
            "gradient_probe_parameter":name,"native_parameter_gradient_norm":nnorm,
            "kd_parameter_gradient_norm":knorm,"native_kd_parameter_gradient_dot":dot,
            "native_kd_parameter_gradient_cosine":selected_group["cosine"] if selected_group else None,
            "score_head_gradient_pair":score_grad,"box_head_gradient_pair":box_grad,
            "optimizer_step_executed":True,"parameter_delta":delta,"ema_updates":int(ema.updates),
            "seconds_forward_loss_backward_step_sync":time.monotonic()-start,
            "criterion_nonfinite_sanitizer_guard_calls":finite_guard_calls["count"],
            "gpu_memory_allocated_mib":torch.cuda.max_memory_allocated(device)/2**20 if device.type == "cuda" else None,
            "gpu_memory_reserved_mib":torch.cuda.max_memory_reserved(device)/2**20 if device.type == "cuda" else None}


def clone_to_cpu(x, torch):
    if torch.is_tensor(x): return x.detach().cpu().clone()
    if isinstance(x, dict): return {k:clone_to_cpu(v,torch) for k,v in x.items()}
    if isinstance(x, list): return [clone_to_cpu(v,torch) for v in x]
    if isinstance(x, tuple): return tuple(clone_to_cpu(v,torch) for v in x)
    return x


def compare_state(a,b,torch,path="root"):
    if torch.is_tensor(a) and torch.is_tensor(b):
        aa=a.detach().cpu();bb=b.detach().cpu()
        same=aa.shape==bb.shape and torch.equal(aa,bb)
        return {"path":path,"exact":bool(same),"max_abs":float((aa.float()-bb.float()).abs().max())
                if aa.shape==bb.shape and aa.numel() and aa.is_floating_point() else None}
    if isinstance(a,dict) and isinstance(b,dict):
        if a.keys()!=b.keys():return {"path":path,"exact":False,"reason":"keys"}
        children=[compare_state(a[k],b[k],torch,f"{path}.{k}") for k in a]
        return {"path":path,"exact":all(x["exact"] for x in children),"children":children}
    if isinstance(a,(list,tuple)) and isinstance(b,type(a)) and len(a)==len(b):
        children=[compare_state(x,y,torch,f"{path}[{i}]") for i,(x,y) in enumerate(zip(a,b))]
        return {"path":path,"exact":all(x["exact"] for x in children),"children":children}
    return {"path":path,"exact":a==b}


def main():
    global RESP
    ap=argparse.ArgumentParser()
    ap.add_argument("--run",type=Path,required=True)
    ap.add_argument("--lt-cache",type=Path,required=True);ap.add_argument("--lt-sha",required=True)
    ap.add_argument("--c4-cache",type=Path,required=True);ap.add_argument("--c4-sha",required=True)
    ap.add_argument("--canonical-view",type=Path,required=True);ap.add_argument("--canonical-sha",required=True)
    ap.add_argument("--response",type=Path,required=True)
    ap.add_argument("--max-gpu-seconds",type=float,default=60)
    args=ap.parse_args()
    if sys.platform!="linux" or socket.gethostname()!="luqie-TX-linux": raise RuntimeError("TX Linux only")
    run=args.run.resolve()
    if run.exists(): raise FileExistsError(f"refuse existing attempt: {run}")
    if args.max_gpu_seconds<=0 or args.max_gpu_seconds>60: raise ValueError("GPU budget is capped at 60 sec")
    run.mkdir(parents=True)
    os.environ["CUDA_VISIBLE_DEVICES"]="0"
    os.environ["OMP_NUM_THREADS"]="1";os.environ["MKL_NUM_THREADS"]="1";os.environ["OPENBLAS_NUM_THREADS"]="1"
    resource={"manifest":cpu_contract(),"memory":memory_preflight()};started=time.monotonic()
    import numpy as np
    import torch
    spec=importlib.util.spec_from_file_location("_mmd_native_kd_response",args.response.resolve(strict=True))
    RESP=importlib.util.module_from_spec(spec);sys.modules[spec.name]=RESP;spec.loader.exec_module(RESP)
    response_sha=sha(args.response)
    if not hasattr(RESP,"NativeCriterionWithKD") or not hasattr(RESP,"build_targets"):
        raise RuntimeError("Pinned response KD interface incomplete")
    if torch.cuda.is_initialized(): raise RuntimeError("CUDA initialized before admission preflight")
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(SEED);random.seed(SEED);np.random.seed(SEED)
    train_data=build_train_data(run/"data_setup")
    T,base,cfg,dataset,ctx=train_data
    tx_git_head=os.popen(f"git -C {ROOT} rev-parse HEAD").read().strip()
    import research.rpsb_detect_admission as base_module
    source_archive=ROOT/base_module.SOURCE_ARCHIVE_REL
    if sha(source_archive)!=base_module.EXPECTED_SOURCE_ARCHIVE_SHA256:
        raise RuntimeError("Pinned DEIMv2 source archive SHA mismatch")
    input_data=json.loads(TRAIN_JSON.read_text());images=input_data["images"][:2]
    names=[x["file_name"] for x in images]
    if sha(args.canonical_view)!=args.canonical_sha:raise ValueError("Shared canonical RGB file SHA mismatch")
    with args.canonical_view.open("rb") as f: canonical_uint8=np.load(f,allow_pickle=False)
    lt,ltmeta=load_shared_teacher_cache(args.lt_cache,names,args.lt_sha,canonical_uint8)
    c4,c4meta=load_shared_teacher_cache(args.c4_cache,names,args.c4_sha,canonical_uint8)
    lt_image_hashes=lt["canonical_rgb_sha256"].tolist();c4_image_hashes=c4["canonical_rgb_sha256"].tolist()
    if lt_image_hashes!=c4_image_hashes: raise ValueError("LT and C4 cache pixels are not the same canonical RGB view")
    batches=[];teacher_targets_by_image=[];view_hash=[];gt_counts=[]
    from _mmd_native_kd_response import cxcywh_to_xyxy, build_targets
    for i,name in enumerate(names):
        image,target=image_and_target(dataset,name,canonical_uint8[i],torch)
        labels=target["labels"].long().cpu();gt=cxcywh_to_xyxy(target["boxes"].float().cpu())
        teachers=[]
        for family,rows in (("LT-DETR",lt),("C4-DEIM-D-FINE",c4)):
            probs=torch.from_numpy(rows["class_probabilities"][i]).float();boxes=cxcywh_to_xyxy(torch.from_numpy(rows["boxes_cxcywh"][i]).float()).clamp(0,1)
            good=(boxes[:,2]>boxes[:,0])&(boxes[:,3]>boxes[:,1]);ids=torch.arange(300)[good]
            teachers.append({"family":family,"boxes":boxes[good],"labels":probs[good].argmax(-1),
                "scores":probs[good].max(-1).values,"class_probs":probs[good],"instance_ids":ids.tolist()})
        accepted=build_targets(gt,labels,teachers)
        teacher_targets_by_image.append(accepted);batches.append((image,target));gt_counts.append(len(labels));view_hash.append(hashlib.sha256(canonical_uint8[i].tobytes()).hexdigest())
    # Finish source/image/teacher/GT contract before creating the CUDA context.
    if torch.cuda.is_initialized(): raise RuntimeError("CPU view/GT parity stage unexpectedly initialized CUDA")
    torch.cuda.set_device(0)
    free,total=torch.cuda.mem_get_info()
    if free<6*1024**3: raise RuntimeError(f"GPU busy: free={free/2**20:.1f}MiB")
    gpu={"name":torch.cuda.get_device_name(0),"free_before_mib":free/2**20,"total_mib":total/2**20}
    provenance={"run":str(run),"root_checkout_observed":{"head":tx_git_head},
        "deimv2_source_archive_sha256":base_module.EXPECTED_SOURCE_ARCHIVE_SHA256,
        "student":"DEIMv2-X RGB-only Final60 EMA","student_sha256":FINAL60_SHA,"final60_sha256_verified":sha(FINAL60)==FINAL60_SHA,
        "teachers":{"LT":ltmeta,"C4":c4meta},"train_manifest_sha256":TRAIN_JSON_SHA,
        "images":names,"canonical_rgb_sha256":view_hash,"gt_counts":gt_counts,
        "preprocess":"PIL/torchvision bilinear square1024; each student loader RGB tensor byte-equal to cached common view",
        "supervision":"Train1400 only; H600 and Test1000 forbidden","candidate_rows":"two teacher native query arrays only",
        "precision":"BF16 forward, FP32 outputs/losses","physical_batch":2,"accumulation":1,
        "optim":{"type":"AdamW fresh per arm","lr":1e-5,"weight_decay":1.25e-4,"norm_bias_decay":0,"clip_norm":.1},
        "ema":{"initialized_from_mother":True,"updates_at_start":0,"decay":.999,"warmups":200,"successful_steps_only":True},
        "criterion_epoch":99,"kd_weights":{"geometry":.25,"class_conditional":.1,"quality_floor":.1},
        "codes":{"response_sha256":response_sha,
                 "script_sha256":sha(__file__)}}
    (run/"provenance.json").write_text(json.dumps(provenance,indent=2,allow_nan=False)+"\n")
    # Import helper dependencies after source registration, then load the exact EMA.
    from engine.optim.ema import ModelEMA
    # Reuse RPSB's pinned strict source/config/model builder; do not init from C3 output.
    device=torch.device("cuda")
    model_cpu,detector,trunk=None,None,None
    torch.manual_seed(SEED)
    model,detector,bridge,trunk=T.make_model(torch,ROOT,cfg,"rgb",device)
    if bridge is not None: raise RuntimeError("Expected RGB-only parent, got bridge")
    if sha(FINAL60)!=FINAL60_SHA: raise RuntimeError("Final60 checkpoint SHA changed")
    state=torch.load(FINAL60,map_location="cpu",weights_only=False)
    if state.get("identity") is None or state.get("ema",{}).get("updates")!=42000: raise ValueError("Final60 EMA identity/update count invalid")
    result=model.load_state_dict(state["ema"]["module"],strict=True)
    if result.missing_keys or result.unexpected_keys: raise RuntimeError("Final60 strict load failed")
    T.rebind_trunk(model);del state
    mother_digest=base.tensor_digest(model)
    # Frozen trunk; all other native trainable modules, including BN affine, are identical in both arms.
    for p in model.detector.backbone.dinov3.parameters(): p.requires_grad_(False)
    if any(p.requires_grad for p in model.detector.backbone.dinov3.parameters()): raise RuntimeError("DINO trunk not frozen")
    frozen_nontrunk=[n for n,p in model.named_parameters()
                     if p.requires_grad is False and not n.startswith("detector.backbone.dinov3.")]
    native_frozen_supports={"detector.decoder.up","detector.decoder.reg_scale"}
    unexpected_frozen=set(frozen_nontrunk)-native_frozen_supports
    if unexpected_frozen: raise RuntimeError(f"Unexpected frozen non-trunk parameters: {sorted(unexpected_frozen)[:20]}")
    for m in model.modules():
        if isinstance(m,torch.nn.modules.batchnorm._BatchNorm):m.eval()
    criterion=cfg.criterion.to(device).train()
    # One native output tests the exact zero-KD criterion equality before any update.
    parity_start=time.monotonic()
    first=torch.cat([x[0] for x in batches],0).cuda();first_targets=[{k:(v.cuda() if torch.is_tensor(v) else v) for k,v in t.items()} for _,t in batches]
    model.train()
    for m in model.modules():
        if isinstance(m,torch.nn.modules.batchnorm._BatchNorm):m.eval()
    trunk.eval()
    with torch.autocast("cuda",dtype=torch.bfloat16): native_outputs=model(first,None,first_targets)
    native_outputs=tree_fp32(native_outputs,torch)
    calls,orig_nan= no_sanitize_nonfinite(criterion,torch)
    try:
        rng=torch.cuda.get_rng_state_all();criterion._clear_cache();native0=criterion(native_outputs,first_targets,epoch=99,step=0,global_step=0,epoch_step=700)
        vals0=finite_losses(native0,torch)
        criterion._clear_cache();torch.cuda.set_rng_state_all(rng)
        from _mmd_native_kd_response import NativeCriterionWithKD
        off=NativeCriterionWithKD(criterion,0.,0.,0.)
        off0=off(native_outputs,first_targets,[teacher_targets_by_image[0],teacher_targets_by_image[1]],epoch=99,step=0,global_step=0,epoch_step=700)
        vals_off=finite_losses(off0,torch)
    finally: torch.nan_to_num=orig_nan
    parity={"same_keys":list(vals0)==list(vals_off),"per_component_exact":{},"nan_to_num_calls":calls["count"]}
    for k in vals0:
        parity["per_component_exact"][k]=vals_off.get(k)==vals0[k]
    parity["passed"]=all(parity["per_component_exact"].values()) and parity["same_keys"]
    if not parity["passed"]: raise RuntimeError(f"Zero-KD native criterion equality failed: {parity}")
    torch.cuda.synchronize();gpu_seconds=time.monotonic()-parity_start
    del native_outputs,first,first_targets,off0,native0,vals0,vals_off
    model.to("cpu")
    torch.cuda.synchronize();torch.cuda.empty_cache()
    # Prepare independent identical base models from the verified mother state.
    arms=[]
    for arm in ("ordinary", "kd"):
        if time.monotonic()-started>180: raise TimeoutError("wall cap 180 sec reached")
        torch.cuda.reset_peak_memory_stats();torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED);np.random.seed(SEED);random.seed(SEED)
        work=deepcopy(model)
        T.rebind_trunk(work)
        work.to(device);work.train();
        for m in work.modules():
            if isinstance(m,torch.nn.modules.batchnorm._BatchNorm):m.eval()
        work.detector.backbone.dinov3.eval()
        ema=ModelEMA(work,decay=.999,warmups=200)
        ema.module.load_state_dict(work.state_dict(),strict=True);ema.updates=0
        if base.tensor_digest(ema.module)!=base.tensor_digest(work):raise RuntimeError("EMA start differs from mother")
        optimizer,optinfo=make_optimizer(work,torch)
        if optimizer.state:raise RuntimeError("Optimizer state was not fresh")
        # Freeze a local criterion state for each arm.
        c=cfg.criterion.to(device).train()
        is_kd=arm=="kd";updates=[]
        torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED);np.random.seed(SEED);random.seed(SEED)
        resume_path=run/f"{arm}-resume-step1.pth"
        resume_compare=None
        logical_indices=[0,0]
        for s in range(2):
            if is_kd: tt=[teacher_targets_by_image[0],teacher_targets_by_image[1]]
            else: tt=[]
            reports=train_update(work,c,optimizer,ema,batches,tt,with_kd=is_kd,step=s,torch=torch)
            updates.append(reports)
            gpu_seconds+=reports["seconds_forward_loss_backward_step_sync"]
            if gpu_seconds>args.max_gpu_seconds:raise TimeoutError(f"GPU seconds>{args.max_gpu_seconds}")
            if is_kd and s==0:
                checkpoint={"model":work.state_dict(),"ema":ema.state_dict(),
                    "optimizer":optimizer.state_dict(),"rng":capture_rng(torch,np),
                    "ema_updates":int(ema.updates),
                    "logical_cursor":1,"identity":{"mother_sha256":FINAL60_SHA,"lt_sha256":args.lt_sha,"c4_sha256":args.c4_sha,
                    "response_sha256":response_sha}}
                torch.save(checkpoint,resume_path)
                del checkpoint
            elif is_kd and s==1:
                uninterrupted={"model":object_digest(work.state_dict(),torch),"ema":object_digest(ema.state_dict(),torch),
                    "optimizer":object_digest(optimizer.state_dict(),torch),"ema_updates":int(ema.updates)}
                saved=torch.load(resume_path,map_location="cpu",weights_only=False)
                if saved["logical_cursor"]!=1 or saved["identity"]["mother_sha256"]!=FINAL60_SHA:
                    raise RuntimeError("Resume identity/cursor mismatch")
                work.load_state_dict(saved["model"],strict=True);ema.load_state_dict(saved["ema"],strict=True)
                ema.updates=int(saved["ema_updates"])
                optimizer.load_state_dict(saved["optimizer"]);restore_rng(saved["rng"],torch,np)
                del saved
                import gc;gc.collect()
                replay=train_update(work,c,optimizer,ema,batches,tt,with_kd=True,step=1,torch=torch)
                gpu_seconds+=replay["seconds_forward_loss_backward_step_sync"]
                if gpu_seconds>args.max_gpu_seconds:raise TimeoutError(f"GPU seconds>{args.max_gpu_seconds}")
                resumed={"model":object_digest(work.state_dict(),torch),"ema":object_digest(ema.state_dict(),torch),
                    "optimizer":object_digest(optimizer.state_dict(),torch),"ema_updates":int(ema.updates)}
                resume_compare={k:{"uninterrupted_sha256":uninterrupted[k],"resumed_sha256":resumed[k],
                                   "exact":uninterrupted[k]==resumed[k]} for k in ("model","ema","optimizer")}
                resume_compare["ema_updates_equal"]=uninterrupted["ema_updates"]==resumed["ema_updates"]
                resume_compare["logical_steps"]="step 2 replayed once after restoring step-1 state/RNG; duplicate replay is engineering comparison"
        buffers_after=snapshot_bn(work,torch)
        bn_equal=all(torch.equal(v,snapshot_bn(model,torch).get(k)) for k,v in buffers_after.items())
        arm_result={"arm":arm,"optimizer":optinfo,"updates":updates,
                    "ema_updates":int(ema.updates),"bn_buffers_equal_mother":bn_equal,
                    "trunk_digest_unchanged":base.tensor_digest(work.detector.backbone.dinov3)==base.tensor_digest(model.detector.backbone.dinov3),
                    "model_changed":base.tensor_digest(work)!=mother_digest,
                    "logical_batches":logical_indices,"batch_reused":True,
                    "resume_comparison":resume_compare if is_kd else None,
                    "resume_checkpoint_sha256":sha(resume_path) if is_kd else None,
                    "peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
                    "peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20}
        arms.append(arm_result)
        del optimizer,ema,c,work;torch.cuda.synchronize();torch.cuda.empty_cache()
    kd_arm=next(a for a in arms if a["arm"]=="kd")
    resume_exact=(kd_arm["resume_comparison"] is not None and
        all(kd_arm["resume_comparison"][k]["exact"] for k in ("model","ema","optimizer")) and
        kd_arm["resume_comparison"]["ema_updates_equal"])
    bn_ok=all(a["bn_buffers_equal_mother"] for a in arms)
    trunk_ok=all(a["trunk_digest_unchanged"] for a in arms)
    changed=all(a["model_changed"] and a["ema_updates"]==2 for a in arms)
    useful_kd=any(u["kd_loss_sum"]!=0 and (u["kd_parameter_gradient_norm"] or 0)>0 for u in kd_arm["updates"])
    status=("failed" if not (parity["passed"] and bn_ok and trunk_ok and changed) else
            "partial_resume_mismatch" if not resume_exact else "passed_engineering" if useful_kd else "passed_engineering_noop")
    report={"status":status,"admission_passed":status=="passed_engineering",
        "scope":"real DEIMv2-X native criterion and two-arm two-logical-update engineering admission; no efficacy claim",
        "host":socket.gethostname(),"torch":torch.__version__,"device":gpu,"resource_preflight":resource,
        "provenance":provenance,"zero_kd_native_loss_parity":parity,"arms":arms,
        "gpu_tracked_seconds":gpu_seconds,"wall_seconds":time.monotonic()-started,
        "cuda_initialized":True,"no_test_reads":True,"no_h600_supervision":True,
        "checkpoint_saved":True,"resume_replay":"KD arm saved after logical step 1 and replayed the same logical step 2 after restoring model/EMA/AdamW/RNG",
        "resume_exact":resume_exact,"bn_buffers_unchanged":bn_ok,"frozen_trunk_unchanged":trunk_ok,
        "immutable_native_fdr_support_parameters":frozen_nontrunk,
        "model_and_ema_updated":changed,"useful_kd_gradient_observed":useful_kd,
        "unique_shared_view_images":len(names),"actual_optimizer_steps_by_arm":{"ordinary":2,"kd_unique":2,"kd_duplicate_replay_for_restore_comparison":1},
        "export_inference_score_archive_handoff":"NOT RUN; no efficacy or full-chain claim"}
    (run/"receipt.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"status":report["status"],"run":str(run),"gpu_seconds":gpu_seconds,"wall_seconds":report["wall_seconds"]}))


if __name__=="__main__":
    main()
