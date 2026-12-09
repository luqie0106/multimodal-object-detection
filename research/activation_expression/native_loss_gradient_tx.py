"""One CPU-only native DEIM loss gradient probe for the Final60 RGB EMA.

No optimizer/EMA step. Only the bounded GELU bypass scalar and its local input
are differentiable; all model weights/BN buffers stay frozen and DINO remains
in eval mode. One fixed Train1400 image is loaded through the admitted loader.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import resource
import socket
import sys
import time


PROJECT = Path("/home/luqie/projects/mmd")
RUN = PROJECT / "runs/ops/rpsb-train-20261208/rgb-60"
CHECKPOINT = RUN / "final-ema.pth"
OUT = Path(os.environ.get(
    "MMD_ACTIVATION_OUTPUT_DIR",
    "/home/luqie/projects/mmd/runs/research/activation_expression_20261209/native-loss-grad-attempt01",
))
SEED = 20261209
LOSS_EPOCH = 99
MAX_ALPHA = 0.05


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def proc_memory() -> dict:
    result = {"max_rss_platform_units": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(("VmRSS:", "VmHWM:")):
                key, value = line.split(":", 1)
                result[key] = value.strip()
    except OSError:
        pass
    try:
        relative = next(line.split("::", 1)[1] for line in Path("/proc/self/cgroup").read_text().splitlines()
                        if line.startswith("0::"))
        cgroup = Path("/sys/fs/cgroup") / relative.lstrip("/")
        for key in ("memory.current", "memory.peak", "memory.swap.current", "memory.max", "memory.swap.max"):
            path = cgroup / key
            if path.is_file():
                result[key] = path.read_text().strip()
    except (OSError, StopIteration):
        pass
    return result


def tree_tensors(value, path="root"):
    import torch
    if torch.is_tensor(value):
        yield path, value
    elif isinstance(value, dict):
        for key in sorted(value):
            yield from tree_tensors(value[key], f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from tree_tensors(item, f"{path}[{index}]")


def compare_outputs(reference, observed) -> dict:
    import torch
    a = dict(tree_tensors(reference))
    b = dict(tree_tensors(observed))
    if a.keys() != b.keys():
        return {"exact": False, "same_tensor_paths": False,
                "reference_tensors": len(a), "observed_tensors": len(b), "max_abs": None}
    max_abs = 0.0
    equal = True
    elements = 0
    for key in a:
        if a[key].shape != b[key].shape or a[key].dtype != b[key].dtype:
            return {"exact": False, "same_tensor_paths": True, "shape_or_dtype_mismatch": key,
                    "reference_tensors": len(a), "observed_tensors": len(b), "max_abs": None}
        elements += int(a[key].numel())
        equal = equal and torch.equal(a[key], b[key])
        if a[key].is_floating_point() and a[key].numel():
            max_abs = max(max_abs, float((a[key].float() - b[key].float()).abs().max()))
    return {"exact": bool(equal), "same_tensor_paths": True, "tensor_count": len(a),
            "element_count": elements, "max_abs": max_abs}


def tensor_summary(value) -> dict:
    x = value.detach().float()
    return {"shape": list(value.shape), "norm_l2": float(x.norm()),
            "rms": float(x.square().mean().sqrt()), "mean": float(x.mean()),
            "max_abs": float(x.abs().max()),
            "fraction_abs_below_1e-6": float((x.abs() < 1e-6).float().mean())}


class ResidualGELU:
    """Factory-created module wrapper; alpha=0 preserves the native GELU output."""

    @staticmethod
    def create(torch, nn, base_gelu):
        class _ResidualGELU(nn.Module):
            def __init__(self, base):
                super().__init__()
                self.base = base
                self.raw_theta = nn.Parameter(torch.zeros((), dtype=torch.float32))
                self.last_input = None
                self.last_stats = None

            @property
            def alpha(self):
                return MAX_ALPHA * torch.tanh(self.raw_theta)

            def forward(self, x):
                if torch.is_grad_enabled() and not x.requires_grad:
                    x = x.detach().requires_grad_(True)
                self.last_input = x
                base = self.base(x)
                leak = self.alpha * x
                output = base + leak
                self.last_stats = {
                    "input": tensor_summary(x),
                    "native_gelu_output": tensor_summary(base),
                    "linear_leak_term": tensor_summary(leak),
                    "activation_output": tensor_summary(output),
                    "alpha": float(self.alpha.detach()),
                }
                return output

        return _ResidualGELU(base_gelu)


def main() -> None:
    if sys.platform != "linux" or socket.gethostname() != "luqie-TX-linux":
        raise RuntimeError("Numerical loss-gradient probe is restricted to the TX Linux host")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    started = time.monotonic()
    if OUT.exists():
        raise FileExistsError(f"Refusing to reuse native loss output directory: {OUT}")
    OUT.mkdir(parents=True)
    sys.path.insert(0, str(PROJECT))

    import torch
    import torch.nn as nn
    import research.rpsb_detect_admission as base
    import research.rpsb_train as T

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA initialized in a CPU-only loss-gradient probe")

    loader, dataset, ctx = T.build_data(PROJECT, OUT, argparse.Namespace(workers=0, smoke_images=0))
    del loader
    from engine.core import YAMLConfig
    cfg = YAMLConfig(str(PROJECT / base.CONFIG_REL))
    cfg.yaml_cfg = deepcopy(ctx["config"])
    for key in list(cfg.__dict__):
        if not key.startswith("_") and key in ctx["config"]:
            setattr(cfg, key, deepcopy(ctx["config"][key]))
    cfg.tuning = cfg.resume = None

    model, detector, bridge, trunk = T.make_model(torch, PROJECT, cfg, "rgb", torch.device("cpu"))
    if bridge is not None:
        raise RuntimeError("Expected RGB-only Final60 model")
    receipt = json.loads((RUN / "complete.json").read_text(encoding="utf-8"))
    if (receipt.get("status") != "complete" or receipt.get("exit_code") != 0
            or receipt.get("arm") != "rgb" or receipt.get("epochs") != 60
            or receipt.get("ema_updates") != 42000
            or sha256_file(CHECKPOINT) != receipt.get("final_ema_sha256")):
        raise RuntimeError("Final60 completion receipt or EMA SHA failed")
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    if int(state["ema"]["updates"]) != int(receipt["ema_updates"]):
        raise RuntimeError("EMA update count differs from the formal receipt")
    loaded = model.load_state_dict(state["ema"]["module"], strict=True)
    if loaded.missing_keys or loaded.unexpected_keys:
        raise RuntimeError("Final60 EMA did not load strictly")
    T.rebind_trunk(model)
    del state

    first_id = int(dataset.native.ids[0])
    image_record = dataset.native.coco.loadImgs(first_id)[0]
    image, target = dataset.native.load_item(0)
    image, target, _ = dataset.crop_transforms(image, target, dataset.native)
    image_tensor = image.as_subclass(torch.Tensor) if hasattr(image, "as_subclass") else image
    if tuple(image_tensor.shape) != (6, 1024, 1024):
        raise RuntimeError(f"Expected admitted 6x1024 input, got {tuple(image_tensor.shape)}")
    if first_id != 2 or image_record["file_name"] != "00000008.jpg":
        raise RuntimeError("Fixed first Train1400 sample differs from the activation profile")
    target = {k: v for k, v in target.items() if k not in ("ir",)}
    gt_count = int(target["labels"].numel())
    if gt_count != 9:
        raise RuntimeError(f"Fixed first sample GT count differs from Train1400 receipt: {gt_count}")
    rgb = image_tensor[:3].float().contiguous().unsqueeze(0)
    targets = [target]

    # Match native loss output structure while freezing all BN buffers and the
    # DINO trunk. No optimizer or EMA object is constructed or stepped.
    model.train()
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()
    model.detector.backbone.dinov3.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None
    criterion = cfg.criterion.to(torch.device("cpu")).train()

    layer = model.detector.encoder.encoder[0].layers[0]
    activation = layer.activation
    if not isinstance(activation, nn.GELU):
        raise RuntimeError(f"Expected native GELU at {type(activation).__name__}")
    layer_output_stats = []
    linear2 = layer.linear2
    def linear2_hook(_module, _inputs, output):
        layer_output_stats.append(tensor_summary(output))
    handle = linear2.register_forward_hook(linear2_hook)

    import numpy as np
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    rng_state = {"python": random.getstate(), "numpy": np.random.get_state(),
                 "torch": torch.get_rng_state()}
    torch.manual_seed(SEED)
    with torch.no_grad():
        original_outputs = model(rgb, None, targets)
    original_output_stats = layer_output_stats.pop()

    wrapper = ResidualGELU.create(torch, nn, activation)
    layer.activation = wrapper
    wrapper.raw_theta.requires_grad_(True)
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if trainable != ["detector.encoder.encoder.0.layers.0.activation.raw_theta"]:
        raise RuntimeError(f"Unexpected trainable parameters: {trainable}")

    random.setstate(rng_state["python"])
    np.random.set_state(rng_state["numpy"])
    torch.set_rng_state(rng_state["torch"])
    candidate_outputs = model(rgb, None, targets)
    parity = compare_outputs(original_outputs, candidate_outputs)
    del original_outputs
    candidate_linear2_stats = layer_output_stats.pop()
    losses = criterion(candidate_outputs, targets, epoch=LOSS_EPOCH)
    loss_tensors = {name: value for name, value in losses.items() if torch.is_tensor(value)}
    if not loss_tensors:
        raise RuntimeError(f"Native criterion returned no tensor losses: {list(losses)}")
    total = torch.stack([value.reshape(()) for value in loss_tensors.values()]).sum()
    total.backward()
    alpha_grad = wrapper.raw_theta.grad
    input_grad = wrapper.last_input.grad
    result = {
        "schema": "mmd-deimv2-gelu-native-loss-gradient-v1",
        "host": socket.gethostname(),
        "device": "cpu",
        "torch": torch.__version__,
        "torch_threads": {"intraop": torch.get_num_threads(), "interop": torch.get_num_interop_threads()},
        "cuda_initialized": torch.cuda.is_initialized(),
        "model": "RPSB RGB-only Final60 EMA",
        "checkpoint_sha256": sha256_file(CHECKPOINT),
        "source_commit": "f005f50ce565e63f6c298feccb51901a98c3d035",
        "sample": {"dataset_index": 0, "image_id": first_id, "file_name": image_record["file_name"],
                   "gt_count": gt_count, "input_tensor_sha256": hashlib.sha256(rgb.numpy().tobytes()).hexdigest()},
        "native_criterion_epoch": LOSS_EPOCH,
        "native_loss_components": {name: float(value.detach()) for name, value in loss_tensors.items()},
        "native_total_loss_sum": float(total.detach()),
        "alpha_parameter": {"parameter_path": trainable[0], "max_abs": MAX_ALPHA,
                            "theta_initial": 0.0, "alpha_initial": float(wrapper.alpha.detach()),
                            "gradient": float(alpha_grad) if alpha_grad is not None else None,
                            "gradient_finite": bool(alpha_grad is not None and torch.isfinite(alpha_grad)),
                            "gradient_nonzero": bool(alpha_grad is not None and alpha_grad.abs() > 0)},
        "pre_gelu_input_native_loss_gradient": tensor_summary(input_grad) if input_grad is not None else None,
        "gelu_output_and_leak_at_alpha_zero": wrapper.last_stats,
        "transformer_ffn_linear2_contribution": {"original_gelu": original_output_stats,
                                                  "residual_gelu_alpha0": candidate_linear2_stats},
        "full_model_alpha0_output_parity": parity,
        "trainable_parameters": trainable,
        "batchnorm_modules_eval": True,
        "dino_trunk_eval": not model.detector.backbone.dinov3.training,
        "optimizer_steps": 0,
        "ema_updates": 0,
        "checkpoint_saved": False,
        "memory": proc_memory(),
        "elapsed_seconds": time.monotonic() - started,
        "scope_note": "One fixed Train1400 image, native DEIM criterion, theta gradient only; no model/BN/optimizer update. This does not estimate AP or training benefit.",
    }
    handle.remove()
    path = OUT / "native-loss-gradient.json"
    path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
