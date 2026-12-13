#!/usr/bin/env python3
"""Fail-closed ECDet-X whole-detector initialization for MMD's 12 classes.

This helper consumes the official ECDet-X Objects365-to-COCO checkpoint,
retains the freshly initialized MMD classification/denoising heads, and loads
every compatible non-head tensor. It does not write or convert a checkpoint.
"""
from __future__ import annotations

import hashlib
import math
from contextlib import contextmanager
from collections.abc import Mapping
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


OFFICIAL_CHECKPOINT_SHA256 = (
    "be9c77cd4def8aadd0cc679944ba57412f363de2d44f7c6b900289e61316314c"
)
OFFICIAL_CHECKPOINT_BYTES = 200_357_826
EXPECTED_SOURCE_TENSORS = 775
EXPECTED_CLASS_TENSORS = 11
EXPECTED_1024_BUFFERS = {
    "decoder.anchors": (1, 21_504, 4),
    "decoder.valid_mask": (1, 21_504, 1),
}
CLASS_HEAD_MARKERS = (
    "enc_score_head",
    "dec_score_head",
    "denoising_class_embed",
)
SIZE_BOUND_BUFFER_NAMES = frozenset(EXPECTED_1024_BUFFERS)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_fingerprint(state: Mapping[str, Any]) -> str:
    """Hash ordered tensor names, shapes, dtypes and raw CPU tensor bytes."""
    import torch

    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name]
        if not torch.is_tensor(value):
            raise TypeError(f"non-tensor state item: {name}")
        tensor = value.detach().to(device="cpu").contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _is_class_head(name: str) -> bool:
    return any(marker in name for marker in CLASS_HEAD_MARKERS)


def load_pretrained_backbone_and_detector(model, checkpoint_path: Path) -> dict[str, Any]:
    """Load exact-compatible detector tensors while keeping all 12-class heads.

    The caller must construct the model with `num_classes=12` and the pinned
    official ECDet-X architecture first. All source/target keys must be
    accounted for. Only the 11 class/denoising tensors and two 640-size decoder
    buffers are excluded from the source load; the latter remain the model's
    architecture-generated 1024 buffers. Any other mismatch aborts.
    """
    import torch

    checkpoint_path = checkpoint_path.resolve(strict=True)
    if checkpoint_path.stat().st_size != OFFICIAL_CHECKPOINT_BYTES:
        raise ValueError(
            f"checkpoint byte count mismatch: {checkpoint_path.stat().st_size}"
        )
    actual_sha256 = file_sha256(checkpoint_path)
    if actual_sha256 != OFFICIAL_CHECKPOINT_SHA256:
        raise ValueError(f"checkpoint SHA-256 mismatch: {actual_sha256}")

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping) or set(payload) != {"model"}:
        raise ValueError("expected the audited official checkpoint with only a 'model' key")
    source = payload["model"]
    if not isinstance(source, Mapping) or not source:
        raise ValueError("checkpoint 'model' is not a non-empty tensor mapping")
    if any(not isinstance(name, str) or not torch.is_tensor(value)
           for name, value in source.items()):
        raise ValueError("checkpoint model state has non-string or non-tensor entries")
    if len(source) != EXPECTED_SOURCE_TENSORS:
        raise ValueError(f"expected {EXPECTED_SOURCE_TENSORS} source tensors, got {len(source)}")

    target = model.state_dict()
    if len(target) != EXPECTED_SOURCE_TENSORS:
        raise ValueError(f"expected {EXPECTED_SOURCE_TENSORS} target state entries, got {len(target)}")
    initial_target = {name: value.detach().clone() for name, value in target.items()}
    source_names, target_names = set(source), set(target)
    if source_names != target_names:
        raise ValueError(
            "source/target state names differ: "
            f"source_only={sorted(source_names - target_names)[:20]}, "
            f"target_only={sorted(target_names - source_names)[:20]}"
        )

    class_names = sorted(name for name in target if _is_class_head(name))
    if len(class_names) != EXPECTED_CLASS_TENSORS:
        raise ValueError(f"expected {EXPECTED_CLASS_TENSORS} class tensors, got {len(class_names)}")
    for name in class_names:
        source_shape = tuple(source[name].shape)
        target_shape = tuple(target[name].shape)
        if "denoising_class_embed" in name:
            valid = source_shape[0] == 81 and target_shape[0] == 13
        else:
            valid = source_shape[0] == 80 and target_shape[0] == 12
        if (not valid or len(source_shape) != len(target_shape)
                or source_shape[1:] != target_shape[1:]):
            raise ValueError(
                f"unexpected class-head shapes for {name}: "
                f"source={source_shape}, target={target_shape}"
            )
        if target[name].is_floating_point() and not torch.isfinite(target[name]).all():
            raise ValueError(f"fresh MMD class tensor is non-finite: {name}")

    for name, expected_shape in EXPECTED_1024_BUFFERS.items():
        if name not in source or name not in target:
            raise ValueError(f"missing resolution-specific buffer {name}")
        source_shape, target_shape = tuple(source[name].shape), tuple(target[name].shape)
        if source_shape == target_shape:
            raise ValueError(f"source unexpectedly matches the 1024 shape for {name}")
        if target_shape != expected_shape:
            raise ValueError(f"non-native target {name}: {target_shape} != {expected_shape}")

    anchor = target["decoder.anchors"].detach()
    valid_mask = target["decoder.valid_mask"].detach().to(dtype=torch.bool).squeeze(-1)
    if tuple(valid_mask.shape) != tuple(anchor.shape[:2]):
        raise ValueError("decoder valid mask does not align with target anchors")
    decoder = getattr(model, "decoder", None)
    if decoder is None or not hasattr(decoder, "_generate_anchors"):
        raise ValueError("decoder has no architecture-native anchor generation method")
    generated_anchors, generated_mask = decoder._generate_anchors()
    if (not torch.equal(anchor.cpu(), generated_anchors.detach().cpu())
            or not torch.equal(target["decoder.valid_mask"].detach().cpu(), generated_mask.detach().cpu())):
        raise ValueError("1024 decoder buffers differ from architecture-generated values")
    valid_anchor_values = anchor[valid_mask]
    masked_anchor_values = anchor[~valid_mask]
    if valid_anchor_values.numel() == 0 or not torch.isfinite(valid_anchor_values).all():
        raise ValueError("valid 1024 decoder anchors must all be finite")
    if masked_anchor_values.numel() and not torch.isposinf(masked_anchor_values).all():
        raise ValueError("official masked 1024 anchors must be positive infinity")

    skip_names = set(class_names) | SIZE_BOUND_BUFFER_NAMES
    merged = {name: value.detach().clone() for name, value in initial_target.items()}
    loaded_names: list[str] = []
    for name, source_value in source.items():
        if name in skip_names:
            continue
        target_value = target[name]
        if tuple(source_value.shape) != tuple(target_value.shape):
            raise ValueError(
                f"unapproved tensor shape difference for {name}: "
                f"source={tuple(source_value.shape)}, target={tuple(target_value.shape)}"
            )
        if source_value.dtype != target_value.dtype:
            raise ValueError(
                f"unapproved tensor dtype difference for {name}: "
                f"source={source_value.dtype}, target={target_value.dtype}"
            )
        if source_value.is_floating_point() and not torch.isfinite(source_value).all():
            raise ValueError(f"non-finite pretrained detector tensor: {name}")
        merged[name] = source_value.detach().to(device="cpu").clone()
        loaded_names.append(name)

    parameter_map = dict(model.named_parameters())
    parameter_names = set(parameter_map)
    class_parameter_names = {name for name in parameter_names if _is_class_head(name)}
    nonhead_parameter_names = parameter_names - class_parameter_names
    if not class_parameter_names or not nonhead_parameter_names:
        raise ValueError("model parameter partition into fresh heads and pretrained body is empty")
    if class_parameter_names != set(class_names):
        raise ValueError("all 11 class-head tensors must be trainable model parameters")
    if not nonhead_parameter_names <= set(loaded_names):
        missing_parameters = sorted(nonhead_parameter_names - set(loaded_names))
        raise ValueError(f"non-head model parameters were not sourced: {missing_parameters[:20]}")
    target_numel = sum(parameter_map[name].numel() for name in parameter_names)
    target_bytes = sum(parameter_map[name].numel() * parameter_map[name].element_size()
                       for name in parameter_names)
    fresh_head_numel = sum(parameter_map[name].numel() for name in class_parameter_names)
    fresh_head_bytes = sum(parameter_map[name].numel() * parameter_map[name].element_size()
                           for name in class_parameter_names)
    pretrained_numel = sum(parameter_map[name].numel() for name in nonhead_parameter_names)
    pretrained_bytes = sum(parameter_map[name].numel() * parameter_map[name].element_size()
                           for name in nonhead_parameter_names)

    expected_loaded = EXPECTED_SOURCE_TENSORS - EXPECTED_CLASS_TENSORS - len(SIZE_BOUND_BUFFER_NAMES)
    if len(loaded_names) != expected_loaded:
        raise ValueError(f"loaded {len(loaded_names)} tensors, expected {expected_loaded}")
    result = model.load_state_dict(merged, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(
            f"strict model load failed: missing={result.missing_keys}, "
            f"unexpected={result.unexpected_keys}"
        )

    loaded_state = model.state_dict()
    for name in loaded_names:
        if not torch.equal(loaded_state[name].detach().cpu(), source[name]):
            raise RuntimeError(f"loaded source tensor failed identity check: {name}")
    for name in skip_names:
        if not torch.equal(loaded_state[name].detach().cpu(), initial_target[name].detach().cpu()):
            raise RuntimeError(f"fresh MMD head/native buffer was overwritten: {name}")

    return {
        "initialization": "official_ecdet_x_o3652coco_nonhead",
        "checkpoint_sha256": actual_sha256,
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "source_tensors": len(source),
        "target_state_entries": len(target),
        "loaded_nonhead_tensors": len(loaded_names),
        "parameter_coverage": {
            "target_parameter_tensors": len(parameter_names),
            "target_parameter_numel": target_numel,
            "target_parameter_bytes": target_bytes,
            "pretrained_nonhead_parameter_tensors": len(nonhead_parameter_names),
            "pretrained_nonhead_parameter_numel": pretrained_numel,
            "pretrained_nonhead_parameter_bytes": pretrained_bytes,
            "compatible_nonhead_parameter_coverage": 1.0,
            "pretrained_nonhead_fraction_of_total_parameters": pretrained_numel / target_numel,
            "fresh_class_head_parameter_tensors": len(class_parameter_names),
            "fresh_class_head_parameter_numel": fresh_head_numel,
            "fresh_class_head_parameter_bytes": fresh_head_bytes,
            "fresh_class_head_fraction_of_total_parameters": fresh_head_numel / target_numel,
            "resolution_buffer_entries_rebuilt": len(SIZE_BOUND_BUFFER_NAMES),
        },
        "target_anchor_validation": {
            "valid_points": int(valid_mask.sum().item()),
            "masked_points": int((~valid_mask).sum().item()),
            "valid_coordinates_finite": True,
            "masked_coordinates_positive_infinity": True,
            "matches_architecture_generator": True,
        },
        "fresh_class_head_tensors": class_names,
        "fresh_class_head_shapes": {name: list(target[name].shape) for name in class_names},
        "fresh_resolution_buffers": {
            name: {"source_shape": list(source[name].shape),
                  "target_shape": list(target[name].shape)}
            for name in sorted(SIZE_BOUND_BUFFER_NAMES)
        },
        "strict_load": True,
        "missing_keys": [],
        "unexpected_keys": [],
        "model_state_sha256": tensor_fingerprint(loaded_state),
        "loaded_state_names": loaded_names,
    }


def synchronize_fresh_ema(model, ema) -> str:
    """Make EMA start as the loaded 12-class model, before update zero."""
    import torch

    if not hasattr(ema, "module") or not hasattr(ema, "updates"):
        raise TypeError("expected EdgeCrafter EMA with module and updates fields")
    result = ema.module.load_state_dict(model.state_dict(), strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError("strict EMA synchronization failed")
    ema.updates = 0
    model_state = model.state_dict()
    ema_state = ema.module.state_dict()
    if set(model_state) != set(ema_state) or any(
        not torch.equal(model_state[name].detach().cpu(), ema_state[name].detach().cpu())
        for name in model_state
    ):
        raise RuntimeError("EMA does not exactly match pretrained model initialization")
    return tensor_fingerprint(ema_state)


def require_fresh_optimizer(optimizer) -> None:
    """Reject accidental resume from the earlier random-init R46 run."""
    if optimizer.state:
        raise RuntimeError("pretrained fine-tuning requires a fresh optimizer state")


def audit_optimizer_groups(model, optimizer) -> dict[str, Any]:
    """Prove every trainable parameter belongs to one intended AdamW group."""
    import torch

    by_id = {id(param): name for name, param in model.named_parameters() if param.requires_grad}
    counts: Counter[str] = Counter()
    grouped: dict[int, list[str]] = defaultdict(list)
    foreign: list[int] = []
    group_for_name: dict[str, int] = {}
    for group_index, group in enumerate(optimizer.param_groups):
        for param in group["params"]:
            name = by_id.get(id(param))
            if name is None:
                foreign.append(id(param))
                continue
            counts[name] += 1
            grouped[group_index].append(name)
            group_for_name[name] = group_index
    unassigned = sorted(set(by_id.values()) - set(counts))
    duplicated = sorted(name for name, count in counts.items() if count != 1)
    if foreign or unassigned or duplicated:
        raise ValueError(
            "optimizer parameter assignment is not exact: "
            f"foreign={len(foreign)}, unassigned={unassigned[:20]}, duplicated={duplicated[:20]}"
        )

    groups = []
    bad_hyperparameters = []
    params = dict(model.named_parameters())
    for group_index, group in enumerate(optimizer.param_groups):
        names = sorted(grouped[group_index])
        numel = sum(params[name].numel() for name in names)
        byte_count = sum(params[name].numel() * params[name].element_size() for name in names)
        digest = hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()
        expected = []
        for name in names:
            backbone = "backbone" in name and "ir_conv" not in name
            no_decay = any(token in name for token in ("norm", "bn", "bias"))
            expected_lr = 5e-4 if _is_class_head(name) else (2.5e-6 if backbone else 5e-5)
            expected_wd = 0.0 if no_decay else 1.25e-4
            if not (math.isclose(group["lr"], expected_lr, rel_tol=0.0, abs_tol=1e-12)
                    and math.isclose(group["weight_decay"], expected_wd, rel_tol=0.0, abs_tol=1e-12)):
                expected.append({"name": name, "expected_lr": expected_lr,
                                 "expected_weight_decay": expected_wd})
        if expected:
            bad_hyperparameters.extend(expected)
        groups.append({
            "group_index": group_index,
            "lr": float(group["lr"]),
            "weight_decay": float(group["weight_decay"]),
            "parameter_tensors": len(names),
            "parameter_numel": numel,
            "parameter_bytes": byte_count,
            "parameter_names_sha256": digest,
            "parameter_names": names,
        })
    if bad_hyperparameters:
        raise ValueError(f"optimizer LR/decay assignment mismatch: {bad_hyperparameters[:20]}")
    trainable_numel = sum(params[name].numel() for name in by_id.values())
    return {
        "learning_rate_policy": {"ir_conv": 5e-5, "backbone": 2.5e-6, "pretrained_encoder_decoder_and_box_fdr": 5e-5,
                                 "fresh_classification_and_denoising_heads": 5e-4},
        "trainable_parameter_tensors": len(by_id),
        "assigned_parameter_tensors": sum(counts.values()),
        "assignment_exactly_once": True,
        "unassigned_parameter_tensors": 0,
        "duplicated_parameter_tensors": 0,
        "foreign_parameter_tensors": 0,
        "trainable_parameter_numel": trainable_numel,
        "groups": groups,
    }


@contextmanager
def ema_updates_only_after_optimizer_step(ema, optimizer):
    """Guard the pinned ECSolver loop's EMA call when GradScaler skips a step.

    EdgeCrafter calls ema.update(model) after scaler.step() without checking
    whether GradScaler actually invoked optimizer.step(). This temporary
    instance-level wrapper preserves the upstream loop and gates only that EMA
    call on the optimizer's public post-step hook.
    """
    if ema is None or not callable(getattr(ema, "update", None)):
        raise TypeError("expected an EMA object with update(model)")
    if not hasattr(optimizer, "register_step_post_hook"):
        raise RuntimeError("optimizer lacks post-step hooks required to gate EMA updates")

    calls = {"optimizer_steps": 0, "ema_updates": 0, "ema_calls_without_step": 0}
    original_update = ema.update
    had_instance_override = "update" in getattr(ema, "__dict__", {})
    old_instance_override = ema.__dict__.get("update") if had_instance_override else None
    last_ema_step = 0

    def count_optimizer_step(_optimizer, _args, _kwargs):
        calls["optimizer_steps"] += 1

    def gated_update(model):
        nonlocal last_ema_step
        if calls["optimizer_steps"] <= last_ema_step:
            calls["ema_calls_without_step"] += 1
            return None
        result = original_update(model)
        last_ema_step = calls["optimizer_steps"]
        calls["ema_updates"] += 1
        return result

    hook = optimizer.register_step_post_hook(count_optimizer_step)
    ema.update = gated_update
    try:
        yield calls
    finally:
        hook.remove()
        if had_instance_override:
            ema.update = old_instance_override
        else:
            delattr(ema, "update")


def initialize_fresh_solver(solver, checkpoint_path: Path, *, loaded=None) -> dict[str, Any]:
    """Initialize a newly constructed EdgeCrafter solver before training.

    Call after the solver constructor has created model, EMA and optimizer, but
    before any optimizer/EMA update or checkpoint restore.
    """
    model_receipt = loaded if loaded is not None else load_pretrained_backbone_and_detector(solver.model, checkpoint_path)
    ema_fingerprint = synchronize_fresh_ema(solver.model, solver.ema)
    require_fresh_optimizer(solver.optimizer)
    model_receipt["optimizer_group_audit"] = audit_optimizer_groups(solver.model, solver.optimizer)
    model_receipt["ema_initial_state_sha256"] = ema_fingerprint
    model_receipt["ema_initial_updates"] = int(solver.ema.updates)
    model_receipt["optimizer_state_entries_at_start"] = len(solver.optimizer.state)
    if model_receipt["ema_initial_updates"] != 0:
        raise RuntimeError("EMA must begin at update zero")
    return model_receipt
