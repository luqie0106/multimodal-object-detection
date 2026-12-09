"""Bounded, CPU-only activation profile of the existing RPSB RGB Final60 EMA.

This imports the staged official DEIMv2 source and the existing RPSB model
loader. It reads exactly the first two entries in the frozen Train1400 COCO
annotation, runs one 1024x1024 FP32 inference per image, and retains only small
deterministic samples from selected pre-activation tensors.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import argparse
from copy import deepcopy
import platform
import resource
import socket
import sys
import time
from pathlib import Path


PROJECT = Path("/home/luqie/projects/mmd")
RUN = PROJECT / "runs/ops/rpsb-train-20261208/rgb-60"
SOURCE = RUN / "source/DEIMv2-f005f50ce565e63f6c298feccb51901a98c3d035"
CHECKPOINT = RUN / "final-ema.pth"
OUT = Path(os.environ.get("MMD_ACTIVATION_OUTPUT_DIR",
                         "/home/luqie/projects/mmd/runs/research/activation_expression_20261209/profile-attempt01"))
MAX_SAMPLES_PER_MODULE_PER_IMAGE = 4096


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def proc_memory() -> dict:
    result = {}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(("VmRSS:", "VmHWM:")):
                key, value = line.split(":", 1)
                result[key] = value.strip()
    except OSError:
        pass
    try:
        cgroup = Path("/proc/self/cgroup").read_text().splitlines()
        relative = next(line.split("::", 1)[1] for line in cgroup if line.startswith("0::"))
        base = Path("/sys/fs/cgroup") / relative.lstrip("/")
        for key in ("memory.current", "memory.peak", "memory.swap.current", "memory.max", "memory.swap.max"):
            value = base / key
            if value.is_file():
                result[key] = value.read_text().strip()
    except (OSError, StopIteration):
        pass
    return result


def sampled(tensor, torch, seed: int):
    flat = tensor.detach().reshape(-1)
    count = int(flat.numel())
    if not count:
        return None, 0
    if count <= MAX_SAMPLES_PER_MODULE_PER_IMAGE:
        values = flat.to(dtype=torch.float32).clone()
    else:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        indices = torch.randint(count, (MAX_SAMPLES_PER_MODULE_PER_IMAGE,), generator=generator)
        values = flat.index_select(0, indices).to(dtype=torch.float32)
    return values, count


def full_gelu_stream(tensor, torch) -> dict:
    """Exact element/channel counts with chunked temporary storage for one GELU tensor."""
    matrix = tensor.detach().reshape(-1, tensor.shape[-1]).float()
    rows, channels = matrix.shape
    sum_x = torch.zeros(channels, dtype=torch.float64)
    count_x_lt_m3 = torch.zeros(channels, dtype=torch.float64)
    count_x_lt_m5 = torch.zeros(channels, dtype=torch.float64)
    sum_abs_deriv = torch.zeros(channels, dtype=torch.float64)
    count_abs_deriv_lt_001 = torch.zeros(channels, dtype=torch.float64)
    all_count = rows * channels
    all_x_lt_m3 = 0
    all_x_lt_m5 = 0
    all_x_gt_p5 = 0
    all_abs_deriv_lt_001 = 0
    all_x_sum = 0.0
    all_abs_deriv_sum = 0.0
    all_min = float("inf")
    all_max = float("-inf")
    with torch.no_grad():
        for start in range(0, rows, 64):
            x = matrix[start:start + 64]
            deriv = 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0))) + \
                x * torch.exp(-0.5 * x.square()) / math.sqrt(2.0 * math.pi)
            abs_deriv = deriv.abs()
            sum_x += x.sum(dim=0, dtype=torch.float64)
            count_x_lt_m3 += (x < -3).sum(dim=0, dtype=torch.float64)
            count_x_lt_m5 += (x < -5).sum(dim=0, dtype=torch.float64)
            sum_abs_deriv += abs_deriv.sum(dim=0, dtype=torch.float64)
            count_abs_deriv_lt_001 += (abs_deriv < 0.01).sum(dim=0, dtype=torch.float64)
            all_x_sum += float(x.sum(dtype=torch.float64))
            all_abs_deriv_sum += float(abs_deriv.sum(dtype=torch.float64))
            all_x_lt_m3 += int((x < -3).sum())
            all_x_lt_m5 += int((x < -5).sum())
            all_x_gt_p5 += int((x > 5).sum())
            all_abs_deriv_lt_001 += int((abs_deriv < 0.01).sum())
            all_min = min(all_min, float(x.min()))
            all_max = max(all_max, float(x.max()))
    denom = float(rows)
    per_channel = []
    for channel in range(channels):
        per_channel.append({
            "channel": channel,
            "mean_input": float(sum_x[channel] / denom),
            "fraction_input_below_minus3": float(count_x_lt_m3[channel] / denom),
            "fraction_input_below_minus5": float(count_x_lt_m5[channel] / denom),
            "mean_abs_analytic_derivative": float(sum_abs_deriv[channel] / denom),
            "fraction_abs_analytic_derivative_below_0_01": float(count_abs_deriv_lt_001[channel] / denom),
        })
    def channel_quantiles(key):
        values = torch.tensor([row[key] for row in per_channel], dtype=torch.float32)
        return [float(x) for x in torch.quantile(values, torch.tensor([0.01, 0.05, 0.5, 0.95, 0.99]))]
    return {
        "sampling": "full tensor streamed in 64-row chunks; exact for all input elements and channels",
        "input_shape": list(tensor.shape),
        "total_elements": all_count,
        "channels": channels,
        "rows_per_channel": rows,
        "input_min": all_min,
        "input_max": all_max,
        "input_mean": all_x_sum / all_count,
        "input_fraction_below_minus3": all_x_lt_m3 / all_count,
        "input_fraction_below_minus5": all_x_lt_m5 / all_count,
        "input_fraction_above_plus5": all_x_gt_p5 / all_count,
        "analytic_abs_derivative_mean": all_abs_deriv_sum / all_count,
        "analytic_abs_derivative_fraction_below_0_01": all_abs_deriv_lt_001 / all_count,
        "channels_with_at_least_90pct_abs_derivative_below_0_01": sum(
            row["fraction_abs_analytic_derivative_below_0_01"] >= 0.9 for row in per_channel),
        "per_channel_quantiles_q01_q05_q50_q95_q99": {
            key: channel_quantiles(key) for key in (
                "mean_input", "fraction_input_below_minus3", "mean_abs_analytic_derivative",
                "fraction_abs_analytic_derivative_below_0_01")
        },
        "per_channel": per_channel,
        "claim_boundary": "exact descriptive input and analytic derivative counts for these two tensors; not gradient or AP evidence",
    }


def group_for(name: str, module, nn) -> tuple[str, str] | None:
    if name.endswith(".mlp.w1") and ".backbone.dinov3.blocks." in name:
        return "dino_backbone_swiglu_gate_silu", "silu"
    if name.endswith(".swish_ffn.w12") and ".decoder.decoder.layers." in name:
        return "decoder_swiglu_gate_silu", "silu"
    if isinstance(module, nn.SiLU):
        if ".encoder." in name:
            return "hybrid_encoder_fpn_pan_silu", "silu"
        if ".decoder." in name:
            return "decoder_box_query_lqe_silu", "silu"
        return "other_module_silu", "silu"
    if isinstance(module, nn.GELU):
        if ".encoder." in name:
            return "hybrid_encoder_transformer_gelu", "gelu"
        if ".backbone." in name:
            return "dino_adapter_spatial_prior_gelu", "gelu"
        return "other_module_gelu", "gelu"
    return None


def summarize(chunks, kind, torch):
    values = torch.cat(chunks) if chunks else torch.empty(0, dtype=torch.float32)
    if values.numel() == 0:
        return None
    if kind == "silu":
        sigmoid = torch.sigmoid(values)
        deriv = sigmoid + values * sigmoid * (1.0 - sigmoid)
    else:
        deriv = 0.5 * (1.0 + torch.erf(values / math.sqrt(2.0))) + \
            values * torch.exp(-0.5 * values.square()) / math.sqrt(2.0 * math.pi)
    q = torch.tensor([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99], dtype=torch.float32)
    dq = torch.tensor([0.01, 0.05, 0.5, 0.95, 0.99], dtype=torch.float32)
    quantiles = torch.quantile(values, q)
    dquantiles = torch.quantile(deriv.abs(), dq)
    return {
        "sample_count": int(values.numel()),
        "input_quantiles_q01_q05_q25_q50_q75_q95_q99": [float(x) for x in quantiles],
        "input_fraction_below_minus5": float((values < -5).float().mean()),
        "input_fraction_below_minus3": float((values < -3).float().mean()),
        "input_fraction_above_plus5": float((values > 5).float().mean()),
        "analytic_abs_derivative_mean": float(deriv.abs().mean()),
        "analytic_abs_derivative_quantiles_q01_q05_q50_q95_q99": [float(x) for x in dquantiles],
        "analytic_abs_derivative_fraction_below_0_01": float((deriv.abs() < 0.01).float().mean()),
        "claim_boundary": "descriptive sampled inputs and analytic derivative; not a measured gradient or proof of AP bottleneck",
    }


def main() -> None:
    if sys.platform != "linux" or socket.gethostname() != "luqie-TX-linux":
        raise RuntimeError("Numerical profile is restricted to the TX Linux host")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    started = time.monotonic()
    report = {
        "schema": "mmd-deimv2-activation-profile-v1",
        "host_scope": "tx Linux CPU only",
        "device": "cpu",
        "image_size": [1024, 1024],
        "image_count": 2,
        "source_commit": "f005f50ce565e63f6c298feccb51901a98c3d035",
        "model_name": "RPSB RGB-only Final60 EMA",
        "model_checkpoint_path": str(CHECKPOINT),
        "model_checkpoint_sha256": "20c9039fcb23301f96a09cf732021dc6320163c7b8f7eaf26fae11874b4077e1",
        "activation_sampling_contract": "per-module and per-image SHA256-seeded uniform random index sampling with replacement; the HybridEncoder transformer GELU tensor is additionally counted across every input element and channel in row chunks",
        "retained_activation_input_samples_per_module_per_image": MAX_SAMPLES_PER_MODULE_PER_IMAGE,
        "gradient_or_feature_cache_saved": False,
        "cuda_initialized": False,
        "mem_before_model": proc_memory(),
        "groups": {},
    }

    sys.path.insert(0, str(PROJECT))
    import torch
    import torch.nn as nn
    import research.rpsb_detect_admission as base
    import research.rpsb_train as T

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    report["torch"] = torch.__version__
    report["torch_threads"] = {"intraop": torch.get_num_threads(), "interop": torch.get_num_interop_threads()}
    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA initialized in a CPU-only profile")

    if not (PROJECT / base.SOURCE_REL).is_dir() or not CHECKPOINT.is_file():
        raise FileNotFoundError("Expected pinned DEIMv2 source and Final60 EMA are absent")
    if OUT.exists():
        raise FileExistsError(f"Refusing to reuse profile output directory: {OUT}")
    OUT.mkdir(parents=True)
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
        raise RuntimeError("Expected the RGB-only model arm to have no IR bridge")
    receipt = json.loads((RUN / "complete.json").read_text(encoding="utf-8"))
    if (receipt.get("status") != "complete" or receipt.get("exit_code") != 0
            or receipt.get("arm") != "rgb" or receipt.get("epochs") != 60
            or receipt.get("ema_updates") != 42000
            or sha256_file(CHECKPOINT) != receipt.get("final_ema_sha256")):
        raise RuntimeError("RGB Final60 completion receipt or EMA SHA failed")
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    if int(state["ema"]["updates"]) != int(receipt["ema_updates"]):
        raise RuntimeError("Final60 EMA update count differs from receipt")
    load = model.load_state_dict(state["ema"]["module"], strict=True)
    if load.missing_keys or load.unexpected_keys:
        raise RuntimeError("Final60 EMA did not load strictly")
    T.rebind_trunk(model)
    del state
    model.eval()
    if any(parameter.device.type != "cpu" for parameter in model.parameters()):
        raise RuntimeError("Model parameters are not all on CPU")
    report["mem_after_model_load"] = proc_memory()
    records = []
    for index in range(2):
        image_id = int(dataset.native.ids[index])
        item = dataset.native.coco.loadImgs(image_id)[0]
        image, target = dataset.native.load_item(index)
        image, target, _ = dataset.crop_transforms(image, target, dataset.native)
        full = image.as_subclass(torch.Tensor) if hasattr(image, "as_subclass") else image
        if tuple(full.shape) != (6, 1024, 1024):
            raise RuntimeError(f"Admitted transforms did not produce 6x1024x1024: {tuple(full.shape)}")
        image_root = base.project_path(ctx["config"]["train_dataloader"]["dataset"]["img_folder"], PROJECT)
        path = image_root / item["file_name"]
        image_bytes_sha = sha256_file(path)
        rgb = full[:3].float().contiguous().unsqueeze(0)
        records.append({"id": image_id, "file_name": item["file_name"], "sha256": image_bytes_sha,
                        "tensor_sha256": hashlib.sha256(full[:3].float().contiguous().numpy().tobytes()).hexdigest(),
                        "rgb": rgb})
    report["effective_config_sha256"] = sha256_file(PROJECT / base.CONFIG_REL)
    report["data_annotation_sha256"] = ctx["audit"]["annotation_sha256"]
    report["data_manifest"] = ctx["audit"]
    report["images"] = [{k: v for k, v in row.items() if k != "rgb"} for row in records]
    report["input_note"] = "First two native Train1400 COCO records through the existing admitted RPSB Compose resize/convert/StackIR path; RGB plane only is sent to the RGB-only Final60 wrapper, which applies ImageNet normalization. Labels are not passed to the detector."

    module_records = {}
    hooks = []
    full_gelu_by_image = {}
    active_image_index = -1

    def add_sample(name, group, kind, value):
        seed_data = f"{group}:{name}:{active_image_index}".encode("utf-8")
        seed = int.from_bytes(hashlib.sha256(seed_data).digest()[:4], "little") & 0x7FFFFFFF
        values, n = sampled(value, torch, seed)
        if values is None:
            return
        entry = module_records.setdefault(group, {"kind": kind, "modules": {}, "chunks": []})
        mod = entry["modules"].setdefault(name, {"calls": 0, "numel_total": 0, "samples_total": 0})
        mod["calls"] += 1
        mod["numel_total"] += n
        mod["samples_total"] += int(values.numel())
        entry["chunks"].append(values)

    for name, module in model.named_modules():
        selected = group_for(name, module, nn)
        if selected is None:
            continue
        group, kind = selected
        if name.endswith(".mlp.w1") or name.endswith(".swish_ffn.w12"):
            def linear_hook(mod, inputs, output, path=name, grp=group, activation=kind):
                first_gate = output.chunk(2, dim=-1)[0] if path.endswith(".w12") else output
                add_sample(path + ".gate_preactivation", grp, activation, first_gate)
            hooks.append(module.register_forward_hook(linear_hook))
        else:
            def activation_hook(mod, inputs, path=name, grp=group, activation=kind):
                add_sample(path + ".input", grp, activation, inputs[0])
                if grp == "hybrid_encoder_transformer_gelu":
                    full_gelu_by_image[str(active_image_index)] = full_gelu_stream(inputs[0], torch)
            hooks.append(module.register_forward_pre_hook(activation_hook))

    if not hooks:
        raise RuntimeError("No selected SiLU/GELU modules found")
    try:
        with torch.inference_mode():
            for image_index, row in enumerate(records):
                active_image_index = image_index
                output = model(row["rgb"], None)
                del output
    finally:
        for hook in hooks:
            hook.remove()

    report["module_counts"] = {
        group: {"module_count": len(values["modules"]), "modules": values["modules"]}
        for group, values in module_records.items()
    }
    for group, values in module_records.items():
        report["groups"][group] = summarize(values["chunks"], values["kind"], torch)
    report["full_hybrid_encoder_gelu_by_image"] = full_gelu_by_image
    report["mem_after_forward"] = proc_memory()
    report["process_peak_rss_platform_units"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report["elapsed_seconds"] = time.monotonic() - started
    report["limitations"] = [
        "Only two fixed whole-image RGB samples; no view across all Train1400 distribution.",
        "Analytic pointwise derivatives are not backpropagated gradients.",
        "FP32 CPU profile does not establish BF16 numerical behavior or RTX 5050 throughput.",
        "This is a diagnostic only and cannot support activation or recipe selection on its own.",
    ]
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
