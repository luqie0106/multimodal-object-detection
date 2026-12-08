#!/usr/bin/env python3
"""Bounded CPU autopsy for the formal RPSB Final60 EMA.

Runs only on Tianxuan, reuses the pinned Train1400/R38 environment, never
initializes CUDA or performs training. Outputs compact parameter/feature
summaries; model/data artifacts remain on the host.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import time


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, path)


def tensor_stats(t):
    x = t.detach().float()
    return {"shape": list(x.shape), "dtype": str(t.dtype), "norm_l2": float(x.norm()),
            "mean": float(x.mean()), "std": float(x.std(unbiased=False)),
            "min": float(x.min()), "max": float(x.max()),
            "abs_mean": float(x.abs().mean()), "abs_max": float(x.abs().max())}


def tensor_delta_summary(reference, observed):
    a, b = reference.detach().float(), observed.detach().float()
    d = b - a
    reference_norm = float(a.norm())
    return {"reference_l2": reference_norm, "observed_l2": float(b.norm()),
            "delta_l2": float(d.norm()), "delta_rms": float(d.square().mean().sqrt()),
            "relative_to_reference_l2": float(d.norm()) / max(reference_norm, 1e-30),
            "max_abs": float(d.abs().max())}


def compare_tensors(before, after):
    a, b = before.detach().float(), after.detach().float()
    d = b - a
    an, dn = float(a.norm()), float(d.norm())
    return {"init": tensor_stats(before), "final": tensor_stats(after),
            "delta_l2": dn, "relative_delta_l2": dn / an if an > 1e-20 else None,
            "relative_delta_defined": an > 1e-20,
            "delta_mean_abs": float(d.abs().mean()), "delta_max_abs": float(d.abs().max()),
            "changed_values": int((d != 0).sum()), "numel": int(d.numel())}


def resource_snapshot():
    out = {"max_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
           "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None}
    try:
        mem = {}
        for row in Path("/proc/meminfo").read_text().splitlines():
            k, v = row.split(":", 1)
            if k in ("MemAvailable", "MemFree", "SwapFree"):
                mem[k] = int(v.strip().split()[0])
        out["memory_kib"] = mem
    except OSError:
        pass
    return out


def prepare(root: Path, out: Path):
    import torch
    sys.path.insert(0, str(root))
    import research.rpsb_detect_admission as base
    import research.rpsb_train as T

    # Match the exact trainer import/data-init order before seeding the model.
    loader, dataset, ctx = T.build_data(root, out, argparse.Namespace(workers=0, smoke_images=0))
    from engine.core import YAMLConfig, create
    torch.manual_seed(4702)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    cfg = YAMLConfig(str(root / base.CONFIG_REL))
    cfg.yaml_cfg = copy.deepcopy(ctx["config"])
    for key in list(cfg.__dict__):
        if not key.startswith("_") and key in ctx["config"]:
            setattr(cfg, key, copy.deepcopy(ctx["config"][key]))
    cfg.tuning = cfg.resume = None
    model, detector, bridge, trunk = T.make_model(torch, root, cfg, "rpsb", torch.device("cpu"))
    if bridge is None or bridge.semantic.trunk is not detector.backbone.dinov3:
        raise RuntimeError("RPSB bridge did not bind to the admitted RGB mother trunk")
    return torch, base, T, cfg, model, detector, bridge, trunk, loader, dataset, ctx


def initial_final_parameter_report(torch, root, base, T, model, bridge):
    run = root / "runs/ops/rpsb-train-20261208/rpsb-60"
    receipt = json.loads((run / "complete.json").read_text())
    if receipt.get("exit_code") != 0 or receipt.get("epochs") != 60 or receipt.get("run_iter") != 42000:
        raise RuntimeError("Formal RPSB completion receipt failed its 60 epoch/42000 update contract")
    ema_path = run / "final-ema.pth"
    if sha256(ema_path) != receipt["final_ema_sha256"]:
        raise RuntimeError("Formal Final60 EMA SHA differs from complete.json")

    # Save the deterministic, pre-update bridge parameters before loading the
    # fixed EMA. torch.manual_seed(4702), model construction and optimizer setup
    # order reproduce the formal trainer's initial state.
    initial = {name: p.detach().cpu().clone() for name, p in bridge.named_parameters()}
    final = torch.load(ema_path, map_location="cpu", weights_only=False)
    if int(final["ema"]["updates"]) != receipt["ema_updates"]:
        raise RuntimeError("Final EMA update count differs from complete.json")
    load = model.load_state_dict(final["ema"]["module"], strict=True)
    if load.missing_keys or load.unexpected_keys:
        raise RuntimeError("Final EMA did not load strictly")
    T.rebind_trunk(model)
    model.eval()

    groups: dict[str, dict[str, object]] = {}
    for name, parameter in bridge.named_parameters():
        if name.startswith("semantic.ir_patch_embed."):
            group = "ir_patch_embed"
        elif name.startswith("semantic_projection."):
            group = "semantic_projection." + name.split(".")[1]
        else:
            group = "fusion." + ".".join(name.split(".")[1:-1])
        groups.setdefault(group, {})[name.rsplit(".", 1)[-1]] = compare_tensors(initial[name], parameter)
    # Directly prove the copied patch-embed initialization equals the C3 EMA
    # mother patch embedding before any RPSB update.
    mother_ck = torch.load(root / base.CHECKPOINT_REL, map_location="cpu", weights_only=False)
    mother_state = mother_ck["ema"]["module"]
    patch_checks = {}
    for name, before in initial.items():
        if name.startswith("semantic.ir_patch_embed."):
            suffix = name.removeprefix("semantic.ir_patch_embed.")
            parent_key = "backbone.dinov3.patch_embed." + suffix
            patch_checks[suffix] = compare_tensors(mother_state[parent_key], before)
    del mother_ck, mother_state, final

    recipes = json.loads((run / "recipe.json").read_text())
    epoch_trace = []
    for i in range(1, 61):
        row = json.loads((run / f"epoch-{i:03}.json").read_text())
        epoch_trace.append({"epoch": i, "lr_first": row["lr_first"], "lr_last": row["lr_last"],
                            "grad_norm": row["grad_norm"]})
    updates = [json.loads(s) for s in (run / "updates.jsonl").read_text().splitlines() if s]
    patch_hist, proj_hist = {}, {}
    for i, row in enumerate(updates):
        epoch = int(row["e"]) + 1
        patch_hist[str(epoch)] = patch_hist.get(str(epoch), 0) + int(row.get("patch_nz", 0) > 0)
        proj_hist[str(epoch)] = proj_hist.get(str(epoch), 0) + int(row.get("proj_nz", 0) > 0)
    rpsb_source_hashes = receipt["identity"]["sources"]
    observed_hashes = {name: sha256(root / name) for name in rpsb_source_hashes}
    if observed_hashes != rpsb_source_hashes:
        raise RuntimeError("Current source hashes differ from the formal training identity")

    export = root / "runs/ops/rpsb-train-20261208/post-rpsb/current/export"
    export_modes = {}
    banks = {}
    for mode in ("real", "off", "zero_keepmask", "shuffle_keepmask"):
        directory = export / mode
        report = json.loads((directory / "report.json").read_text())
        path = directory / "candidates.json.gz"
        if report["ir_mode"] != mode or report["final_ema_sha256"] != receipt["final_ema_sha256"]:
            raise RuntimeError(f"Ablation export receipt/cache identity mismatch for {mode}")
        if report["images"] != 600 or sha256(path) != report["candidate_sha256"]:
            raise RuntimeError(f"Ablation export file receipt mismatch for {mode}")
        with gzip.open(path, "rt", encoding="utf-8") as f:
            banks[mode] = json.load(f)
        export_modes[mode] = {"path": str(path), "sha256": sha256(path),
                              "report_mode": report["ir_mode"], "images": report["images"],
                              "ema_sha256": report["final_ema_sha256"],
                              "candidate_contract": report["candidate_contract"]}
    compare_cache = {}
    for left, right in (("real", "off"), ("real", "zero_keepmask"), ("real", "shuffle_keepmask"),
                        ("zero_keepmask", "off"), ("shuffle_keepmask", "off")):
        stems = sorted(set(banks[left]) & set(banks[right]))
        exact = sum(banks[left][s] == banks[right][s] for s in stems)
        max_abs = 0.0
        differing_rows = 0
        for stem in stems:
            a, b = banks[left][stem], banks[right][stem]
            if len(a) != len(b):
                differing_rows += 1
            for ar, br in zip(a, b):
                if ar != br:
                    differing_rows += 1
                if len(ar) == len(br):
                    max_abs = max(max_abs, *(abs(float(x) - float(y)) for x, y in zip(ar, br)))
        compare_cache[f"{left}:{right}"] = {"common_images": len(stems), "exact_equal_images": exact,
                                             "images_with_any_difference": len(stems) - exact,
                                             "differing_prediction_pairs_or_lengths": differing_rows,
                                             "max_abs_common_row_value_diff": max_abs}
    score = json.loads((root / "runs/ops/rpsb-train-20261208/post-rpsb/current/score/score.json").read_text())
    selected_metrics = {k: score["metrics"].get(k) for k in ("rpsb_real/nms70", "rpsb_off/nms70",
                                                               "rpsb_zero_keepmask/nms70", "rpsb_shuffle_keepmask/nms70")}
    return {"complete": receipt, "final_ema_sha256": sha256(ema_path),
            "mother_checkpoint_sha256": sha256(root / base.CHECKPOINT_REL),
            "parameter_initial_final": groups, "patch_embed_initial_equals_mother": patch_checks,
            "recipe_optimizer_groups": recipes["optimizer_groups"], "ir_patch_groups": recipes["ir_patch_groups"],
            "schedule": {"recipe": recipes["schedule"], "c3_flat_cosine": recipes["c3_flat_cosine"],
                         "epoch_lr_trace": epoch_trace},
            "gradient_log": {"logged_fields": ["patch_nz", "proj_nz", "whole_model_grad_norm"],
                             "steps": len(updates), "patch_nonzero_steps": sum(patch_hist.values()),
                             "projection_nonzero_steps": sum(proj_hist.values()),
                             "patch_nonzero_by_epoch": patch_hist, "projection_nonzero_by_epoch": proj_hist,
                             "module_gradient_magnitude_history": "not logged; cannot reconstruct from updates.jsonl"},
            "source_hashes_verified": observed_hashes,
            "existing_h600_ablation_exports": export_modes,
            "existing_h600_cached_prediction_comparison": compare_cache,
            "existing_h600_nms70_metrics": selected_metrics,
            "resources": resource_snapshot()}


def load_final_ema_for_forward(torch, root, T, model):
    run = root / "runs/ops/rpsb-train-20261208/rpsb-60"
    receipt = json.loads((run / "complete.json").read_text())
    ema_path = run / "final-ema.pth"
    actual_sha = sha256(ema_path)
    if (receipt.get("status") != "complete" or receipt.get("exit_code") != 0
            or receipt.get("arm") != "rpsb" or receipt.get("epochs") != 60
            or receipt.get("run_iter") != 42000 or actual_sha != receipt.get("final_ema_sha256")):
        raise RuntimeError("Forward diagnosis Final60 EMA receipt or SHA validation failed")
    state = torch.load(ema_path, map_location="cpu", weights_only=False)
    if int(state["ema"]["updates"]) != int(receipt["ema_updates"]):
        raise RuntimeError("Forward diagnosis EMA update count differs from complete.json")
    loaded = model.load_state_dict(state["ema"]["module"], strict=True)
    if loaded.missing_keys or loaded.unexpected_keys:
        raise RuntimeError("Forward diagnosis Final60 EMA did not load strictly")
    T.rebind_trunk(model)
    model.eval()
    return {"path": str(ema_path), "sha256": actual_sha,
            "complete_sha256": sha256(run / "complete.json"),
            "ema_updates": int(state["ema"]["updates"]), "strict_load": True}


def quantile_samples(torch, dataset, count=24):
    import numpy as np
    ids = list(dataset.native.ids)
    ann_rows = {int(im["id"]): im for im in dataset.native.coco.dataset["images"]}
    has_gt = set()
    for ann in dataset.native.coco.dataset["annotations"]:
        if int(ann.get("iscrowd", 0)) == 0:
            has_gt.add(int(ann["image_id"]))
    eligible = [i for i, image_id in enumerate(ids) if int(image_id) in has_gt]
    if not eligible:
        raise RuntimeError("Train1400 has no images with ground-truth objects")
    # Measure only a small deterministic evenly spaced subset, then pick three
    # examples across observed validity ratios. This does not read H600.
    positions = np.linspace(0, len(eligible) - 1, min(count, len(eligible)), dtype=int)
    probed = []
    for pos in sorted(set(int(x) for x in positions)):
        index = eligible[pos]
        image, target = dataset.native.load_item(index)
        ir = np.asarray(target["ir"], dtype=np.uint8)
        valid_ratio = float((ir.astype(np.float32).mean(axis=2) > 8).mean())
        image_id = int(ids[index])
        rows = [a for a in dataset.native.coco.dataset["annotations"] if int(a["image_id"]) == image_id]
        probed.append({"index": index, "image_id": image_id,
                       "name": ann_rows[image_id]["file_name"], "valid_ratio": valid_ratio,
                       "gt_count": len(rows)})
    probed.sort(key=lambda x: x["valid_ratio"])
    selected = []
    for q in (0.15, 0.85):
        item = probed[round(q * (len(probed) - 1))]
        if item["index"] not in {s["index"] for s in selected}:
            selected.append(item)
    # If validity is constant, add the middle of the annotation order to keep
    # two scenes represented. Deduplicate by stable index.
    if len(selected) < 2:
        item = probed[len(probed) // 2]
        if item["index"] not in {s["index"] for s in selected}:
            selected.append(item)
    samples = []
    for item in selected:
        image, target = dataset.native.load_item(item["index"])
        image, target, _ = dataset.crop_transforms(image, target, dataset.native)
        x = image.as_subclass(torch.Tensor) if hasattr(image, "as_subclass") else image
        if tuple(x.shape) != (6, 1024, 1024):
            raise RuntimeError(f"Train sample did not become 6x1024x1024: {item['name']} {tuple(x.shape)}")
        samples.append({**item, "x": x.float().contiguous(),
                        "input_tensor_sha256": hashlib.sha256(x.float().contiguous().numpy().tobytes()).hexdigest(),
                        "orig_size": [int(v) for v in target["orig_size"].tolist()] if "orig_size" in target else None,
                        "gt_after_resize": int(len(target["labels"]))})
    return samples, probed


def layer_stats_for_fusion(torch, fuse, f_rgb, f_ir, valid, semantic_projection_bias=None, fixed_gate=None):
    import torch.nn.functional as F
    batch, _, h, w = f_rgb.shape
    joint = torch.cat((fuse.rgb_red(f_rgb), f_ir), dim=1)
    offsets_raw = fuse.offset(joint)
    offsets = torch.tanh(offsets_raw).view(batch, fuse.points, 2, h, w) * fuse.limit
    weights_raw = fuse.weight(joint)
    weights = torch.softmax(weights_raw, dim=1)
    gate_raw = fuse.gate(joint)
    learned_gate = torch.sigmoid(gate_raw)
    gate = learned_gate if fixed_gate is None else torch.full_like(learned_gate, float(fixed_gate))
    ys, xs = torch.meshgrid(torch.arange(h, device=f_rgb.device), torch.arange(w, device=f_rgb.device), indexing="ij")
    base = torch.stack((xs, ys), dim=-1).float()
    sampled = torch.zeros_like(f_ir)
    sampled_unmasked = torch.zeros_like(f_ir)
    sampled_semantic_bias = torch.zeros_like(f_ir)
    valid_mass = torch.zeros((batch, 1, h, w), dtype=f_ir.dtype)
    stride = round(80 / fuse.limit)
    point_stats = []
    for k in range(fuse.points):
        pos = base[None] + offsets[:, k].permute(0, 2, 3, 1)
        grid = torch.stack((2 * pos[..., 0] / max(w - 1, 1) - 1,
                            2 * pos[..., 1] / max(h - 1, 1) - 1), dim=-1)
        vk = F.grid_sample(valid.to(f_ir.dtype), grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        fmap = F.grid_sample(f_ir, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        wk = weights[:, k:k + 1]
        sampled += wk * vk * fmap
        sampled_unmasked += wk * fmap
        if semantic_projection_bias is not None:
            sampled_semantic_bias += wk * vk * F.grid_sample(
                semantic_projection_bias, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        valid_mass += wk * vk
        delta_px = offsets[:, k].float() * stride
        point_stats.append({"weight_mean": float(wk.mean()), "weight_std": float(wk.std(unbiased=False)),
                            "offset_x_px_mean": float(delta_px[:, 0].mean()),
                            "offset_y_px_mean": float(delta_px[:, 1].mean()),
                            "offset_x_px_std": float(delta_px[:, 0].std(unbiased=False)),
                            "offset_y_px_std": float(delta_px[:, 1].std(unbiased=False)),
                            "offset_abs_px_p95": float(torch.quantile(delta_px.abs().flatten(), .95)),
                            "offset_abs_px_max": float(delta_px.abs().max()),
                            "valid_sample_mean": float(vk.mean())})
    content = F.conv2d(sampled, fuse.proj.weight, bias=None)
    content_unmasked = F.conv2d(sampled_unmasked, fuse.proj.weight, bias=None)
    semantic_bias_content = F.conv2d(sampled_semantic_bias, fuse.proj.weight, bias=None)
    bias = fuse.proj.bias.view(1, -1, 1, 1) * valid_mass
    residual = (content + bias) * gate
    entropy = -(weights.clamp_min(1e-12) * weights.clamp_min(1e-12).log()).sum(1)
    def norm(x): return float(x.float().norm())
    gate_spatial = F.adaptive_avg_pool2d(gate.float(), (8, 8))[0, 0]
    weight_spatial = F.adaptive_avg_pool2d(weights.float(), (8, 8))[0]
    offset_spatial = F.adaptive_avg_pool2d(offsets.float().reshape(batch, fuse.points * 2, h, w), (8, 8))[0]
    valid_spatial = F.adaptive_avg_pool2d(valid.float(), (8, 8))[0, 0]
    return (f_rgb + residual, {"limit_feature_cells": fuse.limit, "max_shift_input_px": fuse.limit * stride,
                              "align_corners": True, "grid_sample_padding": "zeros", "stride": stride,
                              "offset_points": point_stats,
                              "weight_entropy_mean": float(entropy.mean()), "weight_entropy_max": float(entropy.max()),
                              "gate": {"learned_mean": float(learned_gate.mean()),
                                       "learned_std": float(learned_gate.std(unbiased=False)),
                                       "learned_min": float(learned_gate.min()), "learned_max": float(learned_gate.max()),
                                       "used_mean": float(gate.mean()), "used_std": float(gate.std(unbiased=False)),
                                       "used_min": float(gate.min()), "used_max": float(gate.max()),
                                       "used_fraction_le_0_01": float((gate <= .01).float().mean()),
                                       "used_fraction_ge_0_99": float((gate >= .99).float().mean()),
                                       "forced_value": fixed_gate},
                              "valid_mass": tensor_stats(valid_mass),
                              "rgb_feature_norm": norm(f_rgb), "residual_norm": norm(residual),
                              "semantic_projection_weight_term_norm": norm((content - semantic_bias_content) * gate),
                              "semantic_projection_bias_term_norm": norm(semantic_bias_content * gate),
                              "final_projection_bias_term_norm": norm(bias * gate),
                              "combined_projection_terms_norm": norm(content * gate),
                              "content_without_validity_norm": norm(content_unmasked * gate),
                              "mask_suppression_norm": norm((content_unmasked - content) * gate),
                              "residual_to_rgb_norm_ratio": norm(residual) / max(norm(f_rgb), 1e-30),
                              "final_projection_bias_to_weight_term_norm_ratio": norm(bias) / max(norm(content), 1e-30),
                              "output_rgb_relative_change": norm(residual) / max(norm(f_rgb), 1e-30),
                              "gate_spatial_8x8": gate_spatial.tolist(),
                              "weight_spatial_8x8_by_point": [weight_spatial[k].tolist() for k in range(fuse.points)],
                              "offset_x_px_spatial_8x8_by_point": [offset_spatial[2 * k].mul(stride).tolist() for k in range(fuse.points)],
                              "offset_y_px_spatial_8x8_by_point": [offset_spatial[2 * k + 1].mul(stride).tolist() for k in range(fuse.points)],
                              "valid_spatial_8x8": valid_spatial.tolist()},
           {"joint": joint, "offsets_raw": offsets_raw, "weights_raw": weights_raw,
            "gate_raw": gate_raw, "sampled": sampled, "valid_mass": valid_mass,
            "content": content, "bias": bias, "gate": gate, "learned_gate": learned_gate})


def _feature_forward_impl(torch, root, model, bridge, loader, dataset, out):
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", "-1") or torch.cuda.is_initialized():
        raise RuntimeError("Feature diagnosis must stay CPU-only")
    mem_available_kib = resource_snapshot().get("memory_kib", {}).get("MemAvailable", 0)
    if mem_available_kib < 2.5 * 1024 * 1024:
        raise RuntimeError(f"MemAvailable below 2.5 GiB before CPU feature forward: {mem_available_kib} KiB")
    samples, probed = quantile_samples(torch, dataset, count=24)
    device = torch.device("cpu")
    mean = torch.tensor((.485, .456, .406), device=device).view(1, 3, 1, 1)
    std = torch.tensor((.229, .224, .225), device=device).view(1, 3, 1, 1)

    # The frozen semantic trunk is evaluated once for each real IR, plus once
    # for a constant-zero IR input. All modes then reuse exactly those semantic
    # maps, matching the inference ablation's data substitutions.
    semantic_cache = {}
    inputs = {s["name"]: s["x"][None, 3:] for s in samples}
    zero = torch.zeros_like(next(iter(inputs.values())))
    with torch.inference_mode():
        for key, ir in [*((name, value) for name, value in inputs.items()), ("zero", zero)]:
            norm_ir = (ir - mean) / std
            semantic_cache[key] = bridge.semantic(norm_ir)
    semantic_stats = {key: [tensor_stats(x) for x in values] for key, values in semantic_cache.items()}
    write_json(out / "semantic_cache_summary.json", semantic_stats)

    mode_summary = {}
    pred_cache = {}
    parity_checked = False
    for sample in samples:
        name = sample["name"]
        x = sample["x"][None]
        rgb = x[:, :3]
        ir = x[:, 3:]
        valid = (ir.mean(1, keepdim=True) > 8 / 255).to(ir.dtype)
        rgb_features = model.rgb_features(rgb)
        mode_summary[name] = {"sample": {k: v for k, v in sample.items() if k != "x"},
                              "input": {"rgb": tensor_stats(rgb), "ir": tensor_stats(ir),
                                        "valid_ratio": float(valid.mean()),
                                        "rgb_feature_maps": [tensor_stats(f) for f in rgb_features]},
                              "semantic": {}, "modes": {}}
        for key in (name, "zero"):
            mode_summary[name]["semantic"][key] = semantic_stats[key]
        other = next((s["name"] for s in samples if s["name"] != name), name)
        mode_summary[name]["semantic"]["shuffle_source"] = other
        mode_summary[name]["semantic"]["real_vs_zero"] = [compare_tensors(z, r) for z, r in zip(semantic_cache["zero"], semantic_cache[name])]
        mode_summary[name]["semantic"]["real_vs_shuffle"] = [compare_tensors(semantic_cache[other][i], semantic_cache[name][i]) for i in range(3)] if other != name else None
        projected = {}
        projected_bias = {}
        projection_decomposition = {}
        for mode, sem_key in (("real", name), ("zero_keepmask", "zero"), ("shuffle_keepmask", other)):
            projected[mode], projected_bias[mode], projection_decomposition[mode] = [], [], []
            for layer, semantic_feature in zip(bridge.semantic_projection, semantic_cache[sem_key]):
                weight_term = torch.nn.functional.conv2d(semantic_feature, layer.weight, bias=None)
                bias_map = layer.bias.view(1, -1, 1, 1).expand_as(weight_term)
                output = layer(semantic_feature)
                if not torch.allclose(output, weight_term + bias_map, rtol=1e-5, atol=1e-6):
                    raise RuntimeError("semantic_projection weight+bias decomposition does not reproduce layer output")
                projected[mode].append(output)
                projected_bias[mode].append(bias_map)
                projection_decomposition[mode].append({"weight_term": tensor_stats(weight_term),
                                                       "bias_term": tensor_stats(bias_map),
                                                       "output": tensor_stats(output),
                                                       "bias_to_weight_norm_ratio": float(bias_map.norm() / weight_term.norm().clamp_min(1e-30))})
            mode_summary[name]["modes"][mode] = {"projected_ir": [tensor_stats(f) for f in projected[mode]],
                                                   "semantic_projection_decomposition": projection_decomposition[mode],
                                                   "ir_projected_vs_rgb": [compare_tensors(rgb_features[i], projected[mode][i]) for i in range(3)]}
        mode_summary[name]["modes"]["off"] = {"projected_ir": None, "ir_projected_vs_rgb": None}
        for mode in ("zero_keepmask", "shuffle_keepmask"):
            mode_summary[name]["modes"][mode]["semantic_projection_delta_vs_real"] = [
                tensor_delta_summary(projected["real"][i], projected[mode][i]) for i in range(3)]

        fused_cache = {}
        for mode in ("real", "zero_keepmask", "shuffle_keepmask", "off"):
            feat_out, per_scale = [], []
            if mode == "off":
                feat_out = list(rgb_features)
            else:
                for i, (rgb_f, ir_f, fuse) in enumerate(zip(rgb_features, projected[mode], bridge.fusion)):
                    valid_scale = torch.nn.functional.interpolate(valid, size=rgb_f.shape[-2:], mode="area")
                    f, stats, _parts = layer_stats_for_fusion(torch, fuse, rgb_f, ir_f, valid_scale,
                                                              projected_bias[mode][i])
                    if not parity_checked and mode == "real":
                        reference = fuse(rgb_f, ir_f, valid_scale)
                        max_error = float((reference - f).abs().max())
                        stats["manual_formula_reference_max_abs"] = max_error
                        if max_error > 1e-5:
                            raise RuntimeError(f"Manual fusion decomposition differs from module forward by {max_error}")
                        parity_checked = True
                    feat_out.append(f)
                    per_scale.append(stats)
            raw = model.detector.decoder(model.detector.encoder(feat_out), None)
            logits, boxes = raw["pred_logits"].detach().float(), raw["pred_boxes"].detach().float()
            pred_cache[(name, mode)] = {"logits": logits, "boxes": boxes}
            fused_cache[mode] = feat_out
            mode_summary[name]["modes"][mode]["fusion_scales"] = per_scale if mode != "off" else None
            mode_summary[name]["modes"][mode]["predictions"] = {"logits": tensor_stats(logits), "boxes": tensor_stats(boxes)}

        base_pred = pred_cache[(name, "off")]
        for mode in ("real", "zero_keepmask", "shuffle_keepmask"):
            got = pred_cache[(name, mode)]
            ld = got["logits"] - base_pred["logits"]
            bd = got["boxes"] - base_pred["boxes"]
            cls0 = base_pred["logits"].argmax(-1)
            cls1 = got["logits"].argmax(-1)
            top = base_pred["logits"].sigmoid().amax(-1).topk(100).indices
            overlap = (cls0.gather(1, top) == cls1.gather(1, top)).float().mean()
            mode_summary[name]["modes"][mode]["prediction_change_vs_off"] = {
                "logits_delta_rms": float(ld.square().mean().sqrt()), "logits_delta_max_abs": float(ld.abs().max()),
                "boxes_delta_rms": float(bd.square().mean().sqrt()), "boxes_delta_max_abs": float(bd.abs().max()),
                "query_argmax_class_agreement": float((cls0 == cls1).float().mean()),
                "off_top100_class_agreement": float(overlap)}
        for mode in ("zero_keepmask", "shuffle_keepmask"):
            mode_summary[name]["modes"][mode]["fusion_output_delta_vs_real"] = [
                tensor_delta_summary(fused_cache["real"][i], fused_cache[mode][i]) for i in range(3)]
        for left, right in (("real", "zero_keepmask"), ("real", "shuffle_keepmask")):
            a, b = pred_cache[(name, left)], pred_cache[(name, right)]
            mode_summary[name]["modes"][left][f"prediction_change_vs_{right}"] = {
                "logits_delta_rms": float((a["logits"] - b["logits"]).square().mean().sqrt()),
                "boxes_delta_rms": float((a["boxes"] - b["boxes"]).square().mean().sqrt())}
        del fused_cache, projected, projected_bias, projection_decomposition, rgb_features
        write_json(out / f"sample-{len(mode_summary):02d}.json", mode_summary[name])
        print(json.dumps({"sample_complete": len(mode_summary), "name": name,
                          "mem_available_kib": resource_snapshot().get("memory_kib", {}).get("MemAvailable")}), flush=True)
    result = {"schema": "mmd-rpsb-final60-cpu-feature-diagnosis-v1", "samples_probed": probed,
              "samples_forwarded": [{k: v for k, v in s.items() if k != "x"} for s in samples],
            "semantic_cache": semantic_stats, "per_sample": mode_summary,
              "resources": resource_snapshot(),
              "scope_note": "2-3 Train1400 images, one CPU thread, no gradient, no optimizer update; feature/prediction sensitivity is descriptive and not AP evidence"}
    write_json(out / "forward.json", result)
    return result


def feature_forward(torch, root, model, bridge, loader, dataset, out):
    # Keep the entire feature, fusion, encoder and decoder pass out of autograd.
    with torch.inference_mode():
        return _feature_forward_impl(torch, root, model, bridge, loader, dataset, out)


def topk_prediction_set(torch, logits, boxes, k=300):
    """Permutation-invariant candidates from sigmoid(query,class), before NMS."""
    import numpy as np
    probs = logits.detach().float().sigmoid().flatten(1)
    scores, indices = probs.topk(min(int(k), probs.shape[1]), dim=1)
    classes = indices[0].remainder(logits.shape[-1]).cpu().numpy().astype(np.int64)
    query_ids = indices[0].div(logits.shape[-1], rounding_mode="floor").cpu().numpy().astype(np.int64)
    score_values = scores[0].cpu().numpy().astype(np.float64)
    cxcywh = boxes[0, query_ids].detach().float().cpu().numpy().astype(np.float64)
    xyxy = np.empty_like(cxcywh)
    xyxy[:, 0] = cxcywh[:, 0] - cxcywh[:, 2] / 2
    xyxy[:, 1] = cxcywh[:, 1] - cxcywh[:, 3] / 2
    xyxy[:, 2] = cxcywh[:, 0] + cxcywh[:, 2] / 2
    xyxy[:, 3] = cxcywh[:, 1] + cxcywh[:, 3] / 2
    return {"classes": classes, "scores": score_values, "boxes_xyxy_normalized": xyxy}


def compare_prediction_sets(left, right):
    import numpy as np
    classes = sorted(set(left["classes"].tolist()) | set(right["classes"].tolist()))
    pairs_all, class_rows = [], {}
    for cls in classes:
        ai = np.flatnonzero(left["classes"] == cls)
        bi = np.flatnonzero(right["classes"] == cls)
        a, b = left["boxes_xyxy_normalized"][ai], right["boxes_xyxy_normalized"][bi]
        if len(a) and len(b):
            tl = np.maximum(a[:, None, :2], b[None, :, :2])
            br = np.minimum(a[:, None, 2:], b[None, :, 2:])
            inter = np.prod(np.maximum(br - tl, 0), axis=2)
            area_a = np.prod(np.maximum(a[:, 2:] - a[:, :2], 0), axis=1)
            area_b = np.prod(np.maximum(b[:, 2:] - b[:, :2], 0), axis=1)
            iou = inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-12)
            try:
                from scipy.optimize import linear_sum_assignment
                ri, ci = linear_sum_assignment(-iou)
                method = "hungarian_max_iou"
            except ImportError:
                # Deterministic greedy fallback if scipy is absent from the
                # already admitted inference environment.
                order = np.argsort(iou.reshape(-1))[::-1]
                used_a, used_b, selected = set(), set(), []
                for flat in order:
                    r, c = np.unravel_index(int(flat), iou.shape)
                    if r not in used_a and c not in used_b:
                        used_a.add(r); used_b.add(c); selected.append((r, c))
                        if len(selected) == min(iou.shape): break
                ri = np.array([r for r, _ in selected], dtype=np.int64)
                ci = np.array([c for _, c in selected], dtype=np.int64)
                method = "greedy_max_iou_fallback"
            matched = iou[ri, ci]
            delta_score = right["scores"][bi[ci]] - left["scores"][ai[ri]]
            rows = {"left_count": int(len(ai)), "right_count": int(len(bi)),
                    "matched": int(len(ri)), "unmatched_left": int(len(ai) - len(ri)),
                    "unmatched_right": int(len(bi) - len(ci)),
                    "mean_iou": float(matched.mean()), "median_iou": float(np.median(matched)),
                    "p10_iou": float(np.percentile(matched, 10)),
                    "fraction_iou_ge_0_5": float((matched >= .5).mean()),
                    "mean_abs_score_delta": float(np.abs(delta_score).mean()),
                    "mean_score_delta": float(delta_score.mean()), "matching": method}
            pairs_all.extend(matched.tolist())
        else:
            rows = {"left_count": int(len(ai)), "right_count": int(len(bi)),
                    "matched": 0, "unmatched_left": int(len(ai)), "unmatched_right": int(len(bi)),
                    "mean_iou": None, "median_iou": None, "p10_iou": None,
                    "fraction_iou_ge_0_5": None, "mean_abs_score_delta": None,
                    "mean_score_delta": None, "matching": "no_same_class_pair"}
        class_rows[str(int(cls))] = rows
    total_matched = sum(r["matched"] for r in class_rows.values())
    paired = [r for r in class_rows.values() if r["matched"]]
    return {"left_topk": int(len(left["classes"])), "right_topk": int(len(right["classes"])),
            "total_matched_same_class": int(total_matched),
            "total_unmatched_left": int(len(left["classes"]) - total_matched),
            "total_unmatched_right": int(len(right["classes"]) - total_matched),
            "mean_iou_over_class_matches": float(np.mean(pairs_all)) if pairs_all else None,
            "matched_classes": len(paired), "per_class": class_rows,
            "matching_unit": "top-k sigmoid(query,class) boxes, same-class Hungarian maximum-IoU; query order ignored"}


def gate_intervention(torch, root, model, bridge, dataset, out, fixed_gate=.01):
    with torch.inference_mode():
        mem_available_kib = resource_snapshot().get("memory_kib", {}).get("MemAvailable", 0)
        if mem_available_kib < 2.5 * 1024 * 1024:
            raise RuntimeError(f"MemAvailable below 2.5 GiB before gate intervention: {mem_available_kib} KiB")
        samples, probed = quantile_samples(torch, dataset, count=24)
        if len(samples) < 2:
            raise RuntimeError("Gate intervention needs two Train1400 samples for a true cross-image shuffle")
        sample, other_sample = samples[0], samples[1]
        name, other_name = sample["name"], other_sample["name"]
        x = sample["x"][None]
        other_ir = other_sample["x"][None, 3:]
        rgb, ir = x[:, :3], x[:, 3:]
        valid = (ir.mean(1, keepdim=True) > 8 / 255).to(ir.dtype)
        mean = torch.tensor((.485, .456, .406)).view(1, 3, 1, 1)
        std = torch.tensor((.229, .224, .225)).view(1, 3, 1, 1)
        semantic = {"real": bridge.semantic((ir - mean) / std),
                    "shuffle": bridge.semantic((other_ir - mean) / std),
                    "zero": bridge.semantic((torch.zeros_like(ir) - mean) / std)}
        sem_keys = {"real": "real", "zero_keepmask": "zero", "shuffle_keepmask": "shuffle"}
        rgb_features = model.rgb_features(rgb)
        cached = {}
        for mode, sem_key in sem_keys.items():
            projected, projected_bias = [], []
            for layer, sem in zip(bridge.semantic_projection, semantic[sem_key]):
                projected_map = torch.nn.functional.conv2d(sem, layer.weight, bias=None)
                bias_map = layer.bias.view(1, -1, 1, 1).expand_as(projected_map)
                projected.append(layer(sem)); projected_bias.append(bias_map)
            outputs = {"learned": [], "fixed": []}
            stats = {"learned": [], "fixed": []}
            for i, (rgb_f, ir_f, fuse) in enumerate(zip(rgb_features, projected, bridge.fusion)):
                valid_scale = torch.nn.functional.interpolate(valid, size=rgb_f.shape[-2:], mode="area")
                learned, learned_stats, _ = layer_stats_for_fusion(
                    torch, fuse, rgb_f, ir_f, valid_scale, projected_bias[i])
                fixed, fixed_stats, _ = layer_stats_for_fusion(
                    torch, fuse, rgb_f, ir_f, valid_scale, projected_bias[i], fixed_gate=fixed_gate)
                outputs["learned"].append(learned); outputs["fixed"].append(fixed)
                stats["learned"].append(learned_stats); stats["fixed"].append(fixed_stats)
            predictions = {}
            for control, feats in outputs.items():
                raw = model.detector.decoder(model.detector.encoder(feats), None)
                predictions[control] = {"logits": raw["pred_logits"].float(), "boxes": raw["pred_boxes"].float(),
                                        "topk": topk_prediction_set(torch, raw["pred_logits"], raw["pred_boxes"])}
            cached[mode] = {"projected": projected, "features": outputs, "fusion_stats": stats,
                            "predictions": predictions}
            partial = {"status": "running", "samples": [name, other_name],
                       "completed_mode": mode, "fixed_gate": fixed_gate,
                       "mode_result": {"fusion_scales_learned": stats["learned"],
                                       "fusion_scales_fixed": stats["fixed"],
                                       "feature_norms": {control: [tensor_stats(f) for f in feats]
                                                         for control, feats in outputs.items()},
                                       "prediction_stats": {control: {"logits": tensor_stats(predictions[control]["logits"]),
                                                                       "boxes": tensor_stats(predictions[control]["boxes"])}
                                                            for control in predictions}}}
            write_json(out / "gate-intervention.partial.json", partial)
            print(json.dumps({"intervention_mode_complete": mode,
                              "mem_available_kib": resource_snapshot().get("memory_kib", {}).get("MemAvailable")}), flush=True)
        comparisons = {}
        for control in ("learned", "fixed"):
            real = cached["real"]["features"][control]
            for mode in ("zero_keepmask", "shuffle_keepmask"):
                comparisons[f"real_vs_{mode}/{control}"] = {
                    "feature_delta_by_scale": [tensor_delta_summary(real[i], cached[mode]["features"][control][i]) for i in range(3)],
                    "prediction_set_match": compare_prediction_sets(cached["real"]["predictions"][control]["topk"],
                                                                      cached[mode]["predictions"][control]["topk"]),
                    "raw_query_diagnostic_only": {
                        "logits_delta_rms": float((cached["real"]["predictions"][control]["logits"] - cached[mode]["predictions"][control]["logits"]).square().mean().sqrt()),
                        "boxes_delta_rms": float((cached["real"]["predictions"][control]["boxes"] - cached[mode]["predictions"][control]["boxes"]).square().mean().sqrt())}}
        for mode in sem_keys:
            comparisons[f"{mode}/fixed_vs_learned"] = {
                "feature_delta_by_scale": [tensor_delta_summary(cached[mode]["features"]["learned"][i], cached[mode]["features"]["fixed"][i]) for i in range(3)],
                "prediction_set_match": compare_prediction_sets(cached[mode]["predictions"]["learned"]["topk"],
                                                                  cached[mode]["predictions"]["fixed"]["topk"])}
        result = {"schema": "mmd-rpsb-final60-gate-counterfactual-v1",
                  "ema_sha256": json.loads((root / "runs/ops/rpsb-train-20261208/rpsb-60/complete.json").read_text())["final_ema_sha256"],
                  "samples": [{k: v for k, v in s.items() if k != "x"} for s in samples],
                  "primary_intervention": {"learned_gate": "Final60 EMA output", "fixed_gate": fixed_gate,
                                           "other_parameters": "Final60 EMA parameters unchanged; offsets, sampling weights, and IR features are computed normally from each mode input",
                                           "scope": "no AP, no H600/Test1000 scoring, descriptive feature/prediction counterfactual"},
                  "per_mode": {mode: {control: {"fusion_scales": cached[mode]["fusion_stats"][control],
                                                 "prediction_stats": {"logits": tensor_stats(cached[mode]["predictions"][control]["logits"]),
                                                                      "boxes": tensor_stats(cached[mode]["predictions"][control]["boxes"])} }
                                      for control in ("learned", "fixed")} for mode in sem_keys},
                  "comparisons": comparisons, "candidate_set": "top-300 sigmoid(query,class) predictions, same-class maximum-IoU matching",
                  "resources": resource_snapshot()}
        write_json(out / "gate-intervention.json", result)
        return result


def input_hash_phase(torch, root, out):
    sys.path.insert(0, str(root))
    import research.rpsb_train as T
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    loader, dataset, ctx = T.build_data(root, out, argparse.Namespace(workers=0, smoke_images=0))
    samples, probed = quantile_samples(torch, dataset, count=24)
    result = {"schema": "mmd-rpsb-final60-train-input-hashes-v1",
              "dataset": "Train1400 only; deterministic Resize/RecomputeArea/ConvertPILImage/ConvertBoxes/StackIR path",
              "tensor_contract": "raw RGB then IR, float32 contiguous, 6x1024x1024, before model normalization",
              "selected_samples": [{k: v for k, v in sample.items() if k != "x"} for sample in samples],
              "probe_candidates": probed,
              "transform_source_sha256": {name: sha256(root / name) for name in (
                  "research/rpsb_train.py", "research/rpsb/model.py", "research/rpsb_detect_admission.py",
                  "research/r37_scale/crop.py", "r12_deim_transforms.py")},
              "resources": resource_snapshot()}
    write_json(out / "input_hashes.json", result)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--phase", choices=("static", "forward", "intervention", "input_hash"), required=True)
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    root = a.root.resolve(strict=True)
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    try:
        if a.phase == "input_hash":
            torch = __import__("torch")
            result = input_hash_phase(torch, root, out)
            result["diagnostic_source_sha256"] = sha256(Path(__file__))
            write_json(out / "input_hashes.json", result)
            print(json.dumps({"phase": "input_hash", "status": "complete", "samples": len(result["selected_samples"]),
                              "seconds": time.time() - started, "rss_mib": resource_snapshot()["max_rss_kib"] / 1024}), flush=True)
            return
        prepared = prepare(root, out)
        torch, base, T, cfg, model, detector, bridge, trunk, loader, dataset, ctx = prepared
        if a.phase == "static":
            result = initial_final_parameter_report(torch, root, base, T, model, bridge)
            write_json(out / "static.json", result)
            print(json.dumps({"phase": "static", "status": "complete", "seconds": time.time() - started,
                              "rss_mib": resource_snapshot()["max_rss_kib"] / 1024}), flush=True)
        else:
            ema_receipt = load_final_ema_for_forward(torch, root, T, model)
            write_json(out / "ema_receipt.json", ema_receipt)
            if a.phase == "forward":
                result = feature_forward(torch, root, model, bridge, loader, dataset, out)
                result["ema_receipt"] = ema_receipt
                result["diagnostic_source_sha256"] = sha256(Path(__file__))
                write_json(out / "forward.json", result)
                print(json.dumps({"phase": "forward", "status": "complete", "seconds": time.time() - started,
                                  "rss_mib": resource_snapshot()["max_rss_kib"] / 1024,
                                  "samples": len(result["samples_forwarded"])}), flush=True)
            else:
                write_json(out / "ema_receipt.json", ema_receipt)
                result = gate_intervention(torch, root, model, bridge, dataset, out, fixed_gate=.01)
                result["ema_receipt"] = ema_receipt
                result["diagnostic_source_sha256"] = sha256(Path(__file__))
                write_json(out / "gate-intervention.json", result)
                print(json.dumps({"phase": "intervention", "status": "complete", "seconds": time.time() - started,
                                  "rss_mib": resource_snapshot()["max_rss_kib"] / 1024,
                                  "samples": len(result["samples"])}), flush=True)
    except BaseException:
        write_json(out / f"{a.phase}.failure.json", {"status": "failed", "time": time.time(),
                                                         "traceback": __import__("traceback").format_exc(),
                                                         "resources": resource_snapshot()})
        raise
    finally:
        write_json(out / f"{a.phase}.exit_code.json", {"exit_code": int(sys.exc_info()[0] is not None),
                                                         "seconds": time.time() - started,
                                                         "resources": resource_snapshot()})


if __name__ == "__main__":
    main()
