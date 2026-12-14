#!/usr/bin/env python3
"""Bounded ECDet-X pretrained initialization, update, and resume admission.

The model, criterion, optimizer, EMA, scheduler and checkpoint machinery are
constructed by EdgeCrafter's YAMLConfig/ECSolver.  The short loop below mirrors
the pinned ec_engine.train_one_epoch update ordering so it can emit per-update
evidence instead of only epoch averages.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
import traceback
import json as json_module
from pathlib import Path
from typing import Any


UPSTREAM_COMMIT = "d8752b75c9beaecfcdd0e5cd207bae3b6946ae23"
PROJECT_ROOT = Path("/home/luqie/projects/mmd")
TRAIN_IMAGES = PROJECT_ROOT / "datasets/Train2000/visible"
TRAIN_ANN = PROJECT_ROOT / "runs/ops/r34-x-full/data/train2000.json"
VAL_ANN = PROJECT_ROOT / "runs/data/mmd-r11-coco/val.json"
TRAIN_MANIFEST = PROJECT_ROOT / ".e02-split/multimodal_train_70.txt"
VAL_MANIFEST = PROJECT_ROOT / ".e02-split/multimodal_val_30.txt"
TRAIN_MANIFEST_SHA256 = "096e357be43225c1edbc58f7c416571bcbf6f1308baa623392261af446b602e9"
VAL_MANIFEST_SHA256 = "eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa"
TRAIN_ANNOTATION_SHA256 = "7f9e98340850ac4531e705b43e81534bb3640b3f1889d736d4d048feb08da89e"
VAL_ANNOTATION_SHA256 = "0c57974a0a4e56f102a8da8deffcb10e99875bccddc73449291139133ade304d"
OFFICIAL_WEIGHT_SHA256 = "be9c77cd4def8aadd0cc679944ba57412f363de2d44f7c6b900289e61316314c"
MMD_CLASSES = ("person", "boat", "animal", "seat", "sign", "bicycle", "car",
               "ball", "light", "garbage can", "uav", "tricycle")
FORMAL_EPOCHS = 50
FORMAL_BATCH = 2
FORMAL_UPDATES_PER_EPOCH = 1000
FORMAL_FLAT_EPOCH = 24
FORMAL_STOP_AUG_EPOCH = 48
N_CLASSES = 12
INPUT_HW = (1024, 1024)


def json_value(value: Any) -> Any:
    if hasattr(value, "detach"):
        value = value.detach().float().cpu()
        return json_value(float(value.item())) if value.numel() == 1 else json_value(value.tolist())
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    return str(value)


def model_state(model):
    # ECSolver is single-GPU, but use upstream's de_parallel for parity.
    from engine.misc import dist_utils
    return dist_utils.de_parallel(model).state_dict()


def gradient_evidence(model):
    import torch
    grad_sq = 0.0
    finite = True
    nonzero_tensors = 0
    candidates = []
    for name, param in model.named_parameters():
        grad = param.grad
        if grad is None:
            continue
        g = grad.detach().float()
        this_finite = bool(torch.isfinite(g).all().item())
        finite = finite and this_finite
        if this_finite:
            grad_sq += float(g.square().sum().item())
            if bool(torch.count_nonzero(g).item()):
                nonzero_tensors += 1
                priority = 0 if any(token in name for token in
                                    ("decoder.dec_score_head", "decoder.enc_score_head")) else 1
                candidates.append((priority, name, param))
    grad_norm = math.sqrt(grad_sq) if finite else float("nan")
    candidates.sort(key=lambda item: item[0])
    return grad_norm, finite, nonzero_tensors, candidates


def require_finite_predictions(outputs, prefix="outputs"):
    """Reject NaN/inf detector predictions before matcher/loss sanitizers run."""
    import torch

    checked = []
    def visit(value, path):
        if isinstance(value, dict):
            for key, child in value.items():
                child_path = f"{path}.{key}"
                if torch.is_tensor(child) and key.startswith("pred_") and child.is_floating_point():
                    if not torch.isfinite(child).all():
                        raise FloatingPointError(f"non-finite raw detector prediction: {child_path}")
                    checked.append({"path": child_path, "dtype": str(child.dtype),
                                    "shape": list(child.shape)})
                else:
                    visit(child, child_path)
        elif isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                visit(child, f"{path}[{index}]")

    visit(outputs, prefix)
    return checked


def ddf_zero_term_precision_diagnostics(outputs, *, reg_max: int = 32):
    """Inspect existing teacher-corner pairs without another model forward."""
    import torch

    candidates = []

    def visit(value, path):
        if isinstance(value, dict):
            pred = value.get("pred_corners")
            teacher = value.get("teacher_corners")
            if torch.is_tensor(pred) and torch.is_tensor(teacher):
                record = {
                    "path": path,
                    "pred_dtype": str(pred.dtype),
                    "pred_shape": list(pred.shape),
                    "pred_finite": bool(torch.isfinite(pred.detach()).all().item()),
                    "teacher_dtype": str(teacher.dtype),
                    "teacher_shape": list(teacher.shape),
                    "teacher_finite": bool(torch.isfinite(teacher.detach()).all().item()),
                }
                width = reg_max + 1
                if pred.numel() % width == 0 and teacher.numel() % width == 0:
                    pred_flat = pred.detach().reshape(-1, width)
                    teacher_flat = teacher.detach().reshape(-1, width)
                    record["pred_teacher_equal"] = bool(
                        pred_flat.shape == teacher_flat.shape
                        and torch.equal(pred_flat, teacher_flat)
                    )
                    native_sum = pred_flat.sum()
                    fp32_sum = pred_flat.float().sum()
                    record.update(
                        native_sum_dtype=str(native_sum.dtype),
                        native_sum_finite=bool(torch.isfinite(native_sum).item()),
                        native_sum_value=str(float(native_sum.float().item())),
                        native_zero_term_finite=bool(torch.isfinite(native_sum * 0).item()),
                        fp32_sum_finite=bool(torch.isfinite(fp32_sum).item()),
                        fp32_sum_value=str(float(fp32_sum.item())),
                        fp32_zero_term_finite=bool(torch.isfinite(fp32_sum * 0).item()),
                    )
                else:
                    record["pred_teacher_equal"] = False
                    record["sum_diagnostic"] = "tensor numel is not divisible by reg_max+1"
                candidates.append(record)
            for key, child in value.items():
                visit(child, f"{path}.{key}")
        elif isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                visit(child, f"{path}[{index}]")

    visit(outputs, "outputs")
    return {
        "candidate_count": len(candidates),
        "candidates": candidates,
        "dn_candidate_paths": [row["path"] for row in candidates
                               if "dn" in row["path"].lower()],
    }


def compare_nested_state(expected, actual, torch):
    """Count recursively equal tensor/scalar leaves in restored state."""
    counts = {"equal": 0, "different": 0}
    def walk(left, right):
        if isinstance(left, dict) and isinstance(right, dict):
            if set(left) != set(right):
                counts["different"] += len(set(left) ^ set(right))
            for key in set(left) & set(right):
                walk(left[key], right[key])
        elif torch.is_tensor(left) and torch.is_tensor(right):
            same = left.shape == right.shape and torch.equal(left.detach().cpu(), right.detach().cpu())
            counts["equal" if same else "different"] += 1
        elif isinstance(left, (list, tuple)) and isinstance(right, type(left)) and len(left) == len(right):
            for a, b in zip(left, right):
                walk(a, b)
        else:
            counts["equal" if left == right else "different"] += 1
    walk(expected, actual)
    return {**counts, "exact": counts["different"] == 0}


def update_once(solver, batch, epoch: int, step: int,
                diagnostic_receipt: dict[str, Any] | None = None) -> dict[str, Any]:
    import torch

    update_started = time.perf_counter()
    model, criterion = solver.model, solver.criterion
    model.train()
    criterion.train()
    optimizer, scaler = solver.optimizer, solver.scaler
    ema = solver.ema
    device = solver.device
    samples, targets = batch
    expected_shape = (solver.cfg.train_batch_size, 3, *INPUT_HW)
    if tuple(samples.shape) != expected_shape:
        raise ValueError(f"expected actual RGB1024 input {expected_shape}, got {tuple(samples.shape)}")
    samples = samples.to(device)
    targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
    batch_label_values = []
    for target in targets:
        labels = target.get("labels")
        if labels is None or (labels.numel() and ((labels < 0).any() or (labels >= 12).any())):
            raise ValueError("observed targets violate contiguous MMD class IDs 0..11")
        if labels.numel():
            batch_label_values.extend(int(value) for value in labels.detach().cpu().tolist())
    metas = dict(epoch=epoch, step=step, global_step=epoch * len(solver.train_dataloader) + step,
                 epoch_step=len(solver.train_dataloader))
    step_calls = {"count": 0}
    def post_step(_optimizer, _args, _kwargs):
        step_calls["count"] += 1
    step_hook = optimizer.register_step_post_hook(post_step)
    ema_before = None
    if ema is not None:
        ema_params = dict(ema.module.named_parameters())
    applied_lrs = [float(g["lr"]) for g in optimizer.param_groups]
    optimizer.zero_grad(set_to_none=True)

    try:
        if scaler is not None:
            with torch.autocast(device_type=device.type,
                                dtype=getattr(solver, "amp_dtype", torch.float16),
                                cache_enabled=True):
                outputs = model(samples, targets=targets)
            prediction_finiteness = require_finite_predictions(outputs)
            if step == 0 and diagnostic_receipt is not None:
                try:
                    diagnostic_receipt["first_batch_ddf_zero_term_precision_diagnostic"] = (
                        ddf_zero_term_precision_diagnostics(outputs)
                    )
                except Exception as exc:
                    # Evidence collection must not alter the detector's forward/loss path.
                    diagnostic_receipt["first_batch_ddf_zero_term_precision_diagnostic"] = {
                        "diagnostic_error": f"{type(exc).__name__}: {exc}"
                    }
            with torch.autocast(device_type=device.type, enabled=False):
                loss_dict = criterion(outputs, targets, **metas)
            loss = sum(loss_dict.values())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss: {loss.item()}")
            scale_before = float(scaler.get_scale())
            loss.backward() if not scaler.is_enabled() else scaler.scale(loss).backward()
            # Measure true gradients, regardless of whether the scaler later skips.
            scaler.unscale_(optimizer)
            grad_norm, grad_finite, grad_nonzero_tensors, grad_candidates = gradient_evidence(model)
            if not all(math.isfinite(float(value.detach().float().item()))
                       for value in loss_dict.values()):
                raise FloatingPointError("non-finite component loss detected before scaler step")
            if not grad_finite and not scaler.is_enabled():
                raise FloatingPointError("non-finite gradient detected before optimizer update")
            selected = grad_candidates[0] if grad_candidates else None
            before = selected[2].detach().float().clone() if selected else None
            selected_name = selected[1] if selected else None
            if ema is not None and selected_name in ema_params:
                ema_before = ema_params[selected_name].detach().float().clone()
            max_norm = float(getattr(solver.cfg, "clip_max_norm", 0.0) or 0.0)
            if max_norm > 0 and grad_finite:
                clipped = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
                grad_norm = float(clipped.item())
            # GradScaler skips optimizer.step for non-finite gradients.
            scaler.step(optimizer)
            scaler.update()
            scale_after = float(scaler.get_scale())
            optimizer_stepped = step_calls["count"] > 0
            scaler_overflow_skipped = bool(scaler.is_enabled() and not optimizer_stepped)
            if scaler_overflow_skipped and scale_after >= scale_before:
                raise RuntimeError("GradScaler skipped optimizer.step without reducing its scale")
        else:
            outputs = model(samples, targets=targets)
            prediction_finiteness = require_finite_predictions(outputs)
            loss_dict = criterion(outputs, targets, **metas)
            loss = sum(loss_dict.values())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss: {loss.item()}")
            loss.backward()
            grad_norm, grad_finite, grad_nonzero_tensors, grad_candidates = gradient_evidence(model)
            if not grad_finite:
                raise FloatingPointError("non-finite gradient detected before optimizer update")
            if not all(math.isfinite(float(value.detach().float().item()))
                       for value in loss_dict.values()):
                raise FloatingPointError("non-finite component loss detected")
            selected = grad_candidates[0] if grad_candidates else None
            before = selected[2].detach().float().clone() if selected else None
            selected_name = selected[1] if selected else None
            if ema is not None and selected_name in ema_params:
                ema_before = ema_params[selected_name].detach().float().clone()
            max_norm = float(getattr(solver.cfg, "clip_max_norm", 0.0) or 0.0)
            if max_norm > 0:
                applied_lrs = [float(g["lr"]) for g in optimizer.param_groups]
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm).item())
            else:
                applied_lrs = [float(g["lr"]) for g in optimizer.param_groups]
            optimizer.step()
            scale_before = scale_after = None
            optimizer_stepped = step_calls["count"] > 0
            scaler_overflow_skipped = False
    finally:
        step_hook.remove()

    optimizer.zero_grad(set_to_none=True)
    if ema is not None and optimizer_stepped:
        ema.update(model)
    # Match ECSolver/ec_engine: per-iteration scheduler step follows EMA.
    if getattr(solver, "self_lr_scheduler", False):
        solver.optimizer = solver.lr_scheduler.step(metas["global_step"], solver.optimizer)
    elif solver.lr_warmup_scheduler is not None:
        solver.lr_warmup_scheduler.step()

    after = dict(model.named_parameters()).get(selected_name) if selected_name else None
    after = after.detach().float() if after is not None else None
    ema_after = ema_params.get(selected_name) if ema is not None and selected_name else None
    ema_after = ema_after.detach().float() if ema_after is not None else None
    param_delta = float((after - before).abs().max().item()) if before is not None and after is not None else 0.0
    if optimizer_stepped and after is not None and not torch.isfinite(after).all():
        raise FloatingPointError(f"optimizer update produced non-finite probe parameter: {selected_name}")
    ema_delta = float((ema_after - ema_before).abs().max().item()) if ema_before is not None else None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - update_started
    return {
        "epoch": epoch, "step": step, "loss": float(loss.detach().float().item()),
        "loss_components": {k: float(v.detach().float().item()) for k, v in loss_dict.items()},
        "grad_norm_l2": grad_norm, "grad_finite": grad_finite,
        "grad_nonzero_tensor_count": grad_nonzero_tensors, "gradient_probe_parameter": selected_name,
        "optimizer_step_executed": optimizer_stepped,
        "effective_optimizer_update": bool(optimizer_stepped and param_delta > 0),
        "scaler_overflow_skipped": scaler_overflow_skipped,
        "gradient_skip_reason": ("nonfinite_gradient" if scaler_overflow_skipped and not grad_finite
                                 else "grad_scaler_skip" if scaler_overflow_skipped else None),
        "ema_updated_for_optimizer_step": bool(ema is not None and optimizer_stepped),
        "parameter_max_abs_delta": param_delta, "ema_updates": int(ema.updates) if ema is not None else None,
        "ema_max_abs_delta": ema_delta, "scaler": ({"scale_before": scale_before,
            "scale_after": scale_after, "enabled": bool(scaler.is_enabled())} if scaler is not None else None),
        "lr_applied_by_group": applied_lrs,
        "zero_lr_optimizer_step": bool(optimizer_stepped and all(lr == 0.0 for lr in applied_lrs)),
        "model_output_dtypes": {key: str(value.dtype) for key, value in outputs.items()
                                if torch.is_tensor(value)},
        "raw_prediction_finiteness_checks": prediction_finiteness,
        "criterion_loss_dtypes": {key: str(value.dtype) for key, value in loss_dict.items()},
        "elapsed_seconds": elapsed,
        "lr_after_scheduler_by_group": [float(g["lr"]) for g in solver.optimizer.param_groups],
        "samples": int(samples.shape[0]), "input_shape": list(samples.shape),
        "target_label_min": min(batch_label_values) if batch_label_values else None,
        "target_label_max": max(batch_label_values) if batch_label_values else None,
        "target_label_count": len(batch_label_values),
    }


def data_contract(cfg, source_root: Path) -> dict[str, Any]:
    """Train2000 production: verify the exact union; H600 is never a holdout here."""
    raw = cfg.yaml_cfg
    adapter = raw.get("ViTAdapter", {})
    train_dl = raw["train_dataloader"]
    train_ds = train_dl["dataset"]
    val_dl = raw["val_dataloader"]
    val_ds = val_dl["dataset"]
    expected = {
        "train_img_folder": TRAIN_IMAGES,
        "train_ann_file": TRAIN_ANN,
        "val_img_folder": TRAIN_IMAGES,
        "val_ann_file": VAL_ANN,
    }
    actual = {
        "train_img_folder": Path(train_ds["img_folder"]),
        "train_ann_file": Path(train_ds["ann_file"]),
        "val_img_folder": Path(val_ds["img_folder"]),
        "val_ann_file": Path(val_ds["ann_file"]),
    }
    for key, expected_path in expected.items():
        if actual[key].resolve() != expected_path.resolve():
            raise ValueError(f"{key} must be {expected_path}; got {actual[key]}")
    if not all(path.is_dir() if key.endswith("img_folder") else path.is_file()
               for key, path in actual.items()):
        raise FileNotFoundError(f"fixed MMD data paths are incomplete: {actual}")
    if raw.get("num_classes") != N_CLASSES or raw.get("remap_mscoco_category") is not False:
        raise ValueError("effective config must use 12 classes and remap_mscoco_category=False")
    if (raw.get("eval_spatial_size") != list(INPUT_HW) or raw.get("epochs") != FORMAL_EPOCHS
            or raw.get("warmup_iter") != 2000 or raw.get("flat_epoch") != FORMAL_FLAT_EPOCH
            or raw.get("lr_gamma") != 0.5 or raw.get("lrsheduler") != "flatcosine"
            or not raw.get("use_amp") or not raw.get("use_ema")
            or train_dl.get("total_batch_size") != FORMAL_BATCH
            or train_dl.get("collate_fn", {}).get("mixup_prob") != 0
            or train_ds.get("transforms", {}).get("mosaic_epoch") != FORMAL_FLAT_EPOCH
            or train_ds.get("transforms", {}).get("stop_epoch") != FORMAL_STOP_AUG_EPOCH):
        raise ValueError("effective config differs from the approved ECDet IRX Final50 recipe")
    if adapter.get("skip_load_backbone") is not True or adapter.get("weights_path") is not None:
        raise ValueError("disable internal backbone URL loading; full checkpoint is loaded explicitly")

    def annotation_contract(path: Path, expected_images: int, expected_sha: str):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected_sha:
            raise ValueError(f"fixed annotation SHA256 changed for {path}: {digest}")
        payload = json_module.loads(path.read_text(encoding="utf-8"))
        categories = sorted(payload.get("categories", []), key=lambda row: row["id"])
        category_ids = [int(row["id"]) for row in categories]
        category_names = [str(row["name"]) for row in categories]
        if category_ids != list(range(N_CLASSES)) or tuple(category_names) != MMD_CLASSES:
            raise ValueError(f"{path}: category IDs/names differ from the fixed MMD order")
        images = payload.get("images", [])
        if len(images) != expected_images:
            raise ValueError(f"{path}: expected {expected_images} images, got {len(images)}")
        names = [str(row["file_name"]) for row in images]
        if len(set(names)) != expected_images:
            raise ValueError(f"{path}: duplicate image file names")
        for name in names:
            candidate = (TRAIN_IMAGES / name).resolve()
            if TRAIN_IMAGES.resolve() not in candidate.parents or not candidate.is_file():
                raise FileNotFoundError(f"annotation image escapes/is missing from RGB source: {name}")
        label_ids = [int(row["category_id"]) for row in payload.get("annotations", [])]
        if not label_ids or min(label_ids) < 0 or max(label_ids) >= N_CLASSES:
            raise ValueError(f"{path}: target category_id range is invalid")
        return {"path": str(path), "sha256": digest, "images": len(images),
                "categories": categories, "image_names": set(names),
                "target_label_id_min": min(label_ids), "target_label_id_max": max(label_ids),
                "target_label_count": len(label_ids)}

    train = annotation_contract(TRAIN_ANN, 2000, TRAIN_ANNOTATION_SHA256)
    val = annotation_contract(VAL_ANN, 600, VAL_ANNOTATION_SHA256)
    manifests = {}
    for name, path, expected_hash in (
            ("train", TRAIN_MANIFEST, TRAIN_MANIFEST_SHA256),
            ("val", VAL_MANIFEST, VAL_MANIFEST_SHA256)):
        raw_manifest = path.read_bytes()
        digest = hashlib.sha256(raw_manifest).hexdigest()
        if digest != expected_hash:
            raise ValueError(f"fixed {name} manifest SHA256 changed: {digest}")
        entries = [Path(line.strip().replace("\\", "/")).name
                   for line in raw_manifest.decode("utf-8-sig").splitlines() if line.strip()]
        if len(entries) != len(set(entries)):
            raise ValueError(f"fixed {name} manifest has duplicate files")
        manifests[name] = {"names": set(entries), "sha256": digest}
    if val["image_names"] != manifests["val"]["names"]:
        raise ValueError("H600 annotation differs from frozen validation manifest")
    if train["image_names"] != manifests["train"]["names"] | manifests["val"]["names"]:
        raise ValueError("Train2000 differs from the frozen union of Train1400 and H600")
    if (train_ds["type"] != "CocoDetectionRGBIR" or
            Path(train_ds["ir_folder"]).resolve() != (TRAIN_IMAGES.parent / "infrared").resolve()):
        raise ValueError("real paired IR required")
    val["role"] = "unused, all 600 are training images"
    return {
        "train": {key: value for key, value in train.items() if key != "image_names"},
        "validation": {key: value for key, value in val.items() if key != "image_names"},
        "train_manifest_sha256": train["sha256"],
        "h600_manifest_sha256": manifests["val"]["sha256"],
        "train_h600_overlap": 600, "num_classes": N_CLASSES,
        "class_names": list(MMD_CLASSES), "remap_mscoco_category": False,
        "skip_load_backbone": True, "weights_path": None,
        "official_initialization_sha256": OFFICIAL_WEIGHT_SHA256,
        "source_root": str(source_root), "test1000_read": False,
    }


def capture_rng_state(torch) -> dict[str, Any]:
    """Capture Python/NumPy/Torch RNG state using weights_only-safe values."""
    import numpy as np

    np_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {
            "bit_generator": str(np_state[0]),
            "keys": torch.from_numpy(np_state[1].copy()),
            "position": int(np_state[2]),
            "has_gauss": int(np_state[3]),
            "cached_gaussian": float(np_state[4]),
        },
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": [state.clone() for state in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available() else [],
    }


def restore_rng_state(state: dict[str, Any], torch) -> None:
    import numpy as np

    random.setstate(state["python"])
    np_state = state["numpy"]
    np.random.set_state((
        np_state["bit_generator"],
        np_state["keys"].detach().cpu().numpy().astype(np.uint32, copy=True),
        int(np_state["position"]), int(np_state["has_gauss"]),
        float(np_state["cached_gaussian"]),
    ))
    torch.set_rng_state(state["torch_cpu"].detach().cpu())
    if state["torch_cuda"]:
        if not torch.cuda.is_available() or len(state["torch_cuda"]) != torch.cuda.device_count():
            raise RuntimeError("saved CUDA RNG state does not match the current CUDA device set")
        torch.cuda.set_rng_state_all([value.detach().cpu() for value in state["torch_cuda"]])


def make_checkpoint_safe_batch(batch, torch):
    """Convert a real transformed batch to base CPU tensors and safe scalars."""
    def convert(value):
        if torch.is_tensor(value):
            plain = value.as_subclass(torch.Tensor) if type(value) is not torch.Tensor else value
            return plain.detach().to(device="cpu").clone()
        if isinstance(value, dict):
            return {str(key): convert(child) for key, child in value.items()}
        if isinstance(value, tuple):
            return tuple(convert(child) for child in value)
        if isinstance(value, list):
            return [convert(child) for child in value]
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        raise TypeError(f"unsafe transformed target value: {type(value).__name__}")

    return convert(batch)


def state_diff_report(expected, actual, torch) -> dict[str, Any]:
    """Compare finite state values; equal immutable +/-inf supports have zero error."""
    exact = compare_nested_state(expected, actual, torch)
    maximum = 0.0
    compared_tensors = 0
    matched_nonfinite_values = 0
    nonfinite_mismatch_tensors = 0

    def walk(left, right):
        nonlocal maximum, compared_tensors, matched_nonfinite_values, nonfinite_mismatch_tensors
        if isinstance(left, dict) and isinstance(right, dict):
            if set(left) != set(right):
                maximum = float("inf")
            for key in set(left) & set(right):
                walk(left[key], right[key])
        elif torch.is_tensor(left) and torch.is_tensor(right):
            compared_tensors += 1
            a, b = left.detach().cpu(), right.detach().cpu()
            if a.shape != b.shape or a.dtype != b.dtype:
                maximum = float("inf")
                return
            if not a.is_floating_point():
                if not torch.equal(a, b):
                    maximum = float("inf")
                return
            # NaNs are never an accepted model/optimizer state, including paired NaNs.
            if torch.isnan(a).any() or torch.isnan(b).any():
                maximum = float("inf")
                nonfinite_mismatch_tensors += 1
                return
            if (not torch.equal(torch.isposinf(a), torch.isposinf(b))
                    or not torch.equal(torch.isneginf(a), torch.isneginf(b))):
                maximum = float("inf")
                nonfinite_mismatch_tensors += 1
                return
            finite = torch.isfinite(a) & torch.isfinite(b)
            matched_nonfinite_values += int((~finite).sum().item())
            if finite.any():
                delta = (a[finite].float() - b[finite].float()).abs()
                maximum = max(maximum, float(delta.max().item()))
        elif isinstance(left, (list, tuple)) and isinstance(right, type(left)):
            if len(left) != len(right):
                maximum = float("inf")
            for a, b in zip(left, right):
                walk(a, b)
        elif type(left) is not type(right) or left != right:
            maximum = float("inf")

    walk(expected, actual)
    return {**exact, "compared_tensor_leaves": compared_tensors,
            "max_abs_tensor_difference": maximum,
            "matched_nonfinite_support_values": matched_nonfinite_values,
            "nonfinite_mismatch_tensor_leaves": nonfinite_mismatch_tensors,
            "comparison_policy": "finite absolute differences; matching +/-inf support positions contribute zero; NaNs, shape/dtype/structure/counter differences reject"}
