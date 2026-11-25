"""Strict pretrained transfer for the R5-A YOLO11s P2 detector."""

from __future__ import annotations

import re

SOURCE_DETECT_INDEX = 23
TARGET_DETECT_INDEX = 26
P2_NECK_INDEX = 25
P2_STRIDES = (4, 8, 16, 32)
SOURCE_STRIDES = (8, 16, 32)

_DETECT_KEY = re.compile(r"^model\.23\.(cv[23])\.(\d+)\.(.*)$")
_CLASS_OUTPUT = re.compile(r"^model\.26\.cv3\.[1-3]\.2\.(weight|bias)$")
_NEW_P2_KEY = re.compile(r"^model\.(?:25\.|26\.cv[23]\.0\.).*")


def _target_key(source_key: str) -> str:
    """Map unchanged layers directly and move source Detect levels by stride."""
    if source_key.startswith("model.23."):
        match = _DETECT_KEY.fullmatch(source_key)
        if match is not None:
            branch, level, tail = match.groups()
            return f"model.26.{branch}.{int(level) + 1}.{tail}"
        return source_key.replace("model.23.", "model.26.", 1)
    return source_key


def transfer_state(source_state: dict, target_state: dict) -> tuple[dict, dict]:
    """Create a strict, shape-checked state transfer and report its exceptions."""
    transferred = {}
    shape_mismatches = []
    missing_target = []
    for source_key, value in source_state.items():
        target_key = _target_key(source_key)
        if target_key not in target_state:
            missing_target.append((source_key, target_key))
        elif value.shape != target_state[target_key].shape:
            if _CLASS_OUTPUT.fullmatch(target_key):
                shape_mismatches.append(target_key)
            else:
                shape_mismatches.append(target_key)
        else:
            transferred[target_key] = value

    if missing_target:
        raise ValueError(f"Source weights have no P2-model counterpart: {missing_target[:8]}")
    unexpected_mismatches = [key for key in shape_mismatches if not _CLASS_OUTPUT.fullmatch(key)]
    if unexpected_mismatches:
        raise ValueError(f"Unexpected pretrained tensor shape mismatches: {unexpected_mismatches[:8]}")

    missing = sorted(set(target_state) - set(transferred))
    allowed_missing = _NEW_P2_KEY
    unexpected_missing = [
        key for key in missing if not allowed_missing.fullmatch(key) and not _CLASS_OUTPUT.fullmatch(key)
    ]
    if unexpected_missing:
        raise ValueError(f"Uninitialized target tensors outside the new P2 branch/class outputs: {unexpected_missing[:8]}")

    summary = {
        "copied_tensors": len(transferred),
        "new_p2_tensors": sum(bool(re.match(r"^model\.25\.", key)) for key in missing),
        "new_p2_detect_tensors": sum(bool(re.match(r"^model\.26\.cv[23]\.0\.", key)) for key in missing),
        "class_output_shape_mismatches": sorted(shape_mismatches),
        "unmatched_target_tensors": missing,
    }
    return transferred, summary


def _initialize_new_p2(model, seed: int) -> None:
    """Reset only newly added P2 modules deterministically, retaining head bias priors."""
    import torch
    from torch import nn

    detect = model.model[TARGET_DETECT_INDEX]
    modules = (model.model[P2_NECK_INDEX], detect.cv2[0], detect.cv3[0])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for root in modules:
            for module in root.modules():
                if isinstance(module, nn.Conv2d):
                    bias = module.bias.detach().clone() if module.bias is not None else None
                    module.reset_parameters()
                    if bias is not None:
                        with torch.no_grad():
                            module.bias.copy_(bias)
                elif isinstance(module, nn.BatchNorm2d):
                    module.reset_parameters()


def transfer_yolo11_p2(source_model, target_model, seed: int) -> dict:
    """Copy RGB YOLO11s pretrained weights into an RGB P2 model with a strict audit."""
    source_stride = tuple(int(v) for v in source_model.stride.tolist())
    target_stride = tuple(int(v) for v in target_model.stride.tolist())
    if source_stride != SOURCE_STRIDES:
        raise ValueError(f"Expected source strides {SOURCE_STRIDES}, found {source_stride}")
    if target_stride != P2_STRIDES:
        raise ValueError(f"Expected P2 target strides {P2_STRIDES}, found {target_stride}")
    if len(source_model.model) != 24 or len(target_model.model) != 27:
        raise ValueError(
            f"Expected YOLO11 source/target layer counts 24/27, found "
            f"{len(source_model.model)}/{len(target_model.model)}"
        )

    transferred, summary = transfer_state(source_model.state_dict(), target_model.state_dict())
    initialized = target_model.state_dict()
    initialized.update(transferred)
    target_model.load_state_dict(initialized, strict=True)
    _initialize_new_p2(target_model, seed)
    return summary

