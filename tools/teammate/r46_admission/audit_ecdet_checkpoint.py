#!/usr/bin/env python3
"""CPU-only, hash-pinned class-head transfer audit for the R46 ECDet-X checkpoint.

This only reads the checkpoint and constructs the configured model on CPU. It
does not load images, write converted weights, download anything, or train.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import traceback
from collections.abc import Mapping
from pathlib import Path
from typing import Any


CHECKPOINT = Path("/root/autodl-tmp/r46/weights/ecdet_x_o3652coco.pth")
CHECKPOINT_SHA256 = "be9c77cd4def8aadd0cc679944ba57412f363de2d44f7c6b900289e61316314c"
TARGET_CLASSES = ("person", "boat", "animal", "seat", "sign", "bicycle", "car", "ball",
                  "light", "garbage can", "uav", "tricycle")
COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird",
    "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
    "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
    "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet",
    "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
)
CLASS_KEY_GROUPS = ("enc_score_head", "dec_score_head", "denoising_class_embed")
EXPECTED_TRANSFER_NAMES = {"person", "boat", "bicycle", "car"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def state_dict_candidates(value: Any, path: str = "checkpoint", depth: int = 0):
    """Yield nested string->Tensor maps without unpickling unsafe objects."""
    if depth > 5 or not isinstance(value, Mapping):
        return
    try:
        import torch
        tensors = {k: v for k, v in value.items() if isinstance(k, str) and torch.is_tensor(v)}
        if tensors:
            yield path, tensors
    except Exception:
        return
    for key, child in value.items():
        if isinstance(child, Mapping):
            yield from state_dict_candidates(child, f"{path}.{key}", depth + 1)


def canonical_key(key: str) -> str:
    prefixes = ("module.", "model.", "ema.module.", "ema.")
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if key.startswith(prefix):
                key = key[len(prefix):]
                changed = True
                break
    return key


def class_group(key: str) -> str | None:
    for group in CLASS_KEY_GROUPS:
        if group in key:
            return group
    return None


def copy_mapped_rows(source, target, source_rows: list[int], target_rows: list[int]):
    if source.ndim != target.ndim or source.shape[1:] != target.shape[1:]:
        raise ValueError(f"class tensor trailing dimensions differ: source={tuple(source.shape)}, target={tuple(target.shape)}")
    if max(source_rows, default=-1) >= source.shape[0] or max(target_rows, default=-1) >= target.shape[0]:
        raise ValueError(f"class row index out of bounds: source={tuple(source.shape)}, target={tuple(target.shape)}")
    result = target.clone()
    for source_row, target_row in zip(source_rows, target_rows, strict=True):
        result[target_row].copy_(source[source_row].to(dtype=target.dtype))
    return result


def run(args) -> dict[str, Any]:
    import torch

    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA was initialized before this CPU-only audit")
    source_root = args.source_root.resolve(strict=True)
    config_path = args.config.resolve(strict=True)
    checkpoint_path = CHECKPOINT
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    actual_sha = sha256(checkpoint_path)
    report: dict[str, Any] = {
        "status": "failed", "device": "cpu", "torch": torch.__version__,
        "checkpoint": str(checkpoint_path), "checkpoint_sha256": actual_sha,
        "expected_checkpoint_sha256": CHECKPOINT_SHA256,
        "config": str(config_path), "source_root": str(source_root),
        "allowed_shape_difference_groups": list(CLASS_KEY_GROUPS) + ["decoder.anchors", "decoder.valid_mask"],
        "source_state_candidates": [], "row_mapping": [], "tensor_audit": {},
        "errors": [],
    }
    args._audit_report = report
    if actual_sha != CHECKPOINT_SHA256:
        raise RuntimeError(f"checkpoint SHA-256 mismatch: expected {CHECKPOINT_SHA256}, got {actual_sha}")

    sys.path.insert(0, str(source_root))
    from engine.core import YAMLConfig

    cfg = YAMLConfig(str(config_path), device="cpu")
    cfg.tuning = None
    cfg.resume = None
    raw_cfg = cfg.yaml_cfg
    if raw_cfg.get("num_classes") != len(TARGET_CLASSES):
        raise ValueError(f"config must declare {len(TARGET_CLASSES)} classes, got {raw_cfg.get('num_classes')}")
    if raw_cfg.get("eval_spatial_size") != [1024, 1024]:
        raise ValueError(f"config eval_spatial_size must be [1024, 1024], got {raw_cfg.get('eval_spatial_size')}")
    adapter_cfg = raw_cfg.get("ViTAdapter", {})
    if not adapter_cfg.get("skip_load_backbone") or adapter_cfg.get("weights_path") not in (None, ""):
        raise ValueError("config must set ViTAdapter.skip_load_backbone=true and weights_path=null")
    model = cfg.model.cpu()
    if torch.cuda.is_initialized():
        raise RuntimeError("YAMLConfig/model construction initialized CUDA; audit must remain CPU-only")
    target = model.state_dict()
    if not target:
        raise RuntimeError("configured model has an empty state_dict")

    # Refuse stale checkpoint-size buffers. The target buffers must be the
    # constructor's native 1024 grid, independently reproduced by the model.
    decoder = model.decoder
    if not hasattr(decoder, "_generate_anchors"):
        raise RuntimeError("decoder has no architecture-native _generate_anchors() method")
    generated_anchors, generated_mask = decoder._generate_anchors()
    for key, actual, generated in (
        ("decoder.anchors", decoder.anchors, generated_anchors),
        ("decoder.valid_mask", decoder.valid_mask, generated_mask),
    ):
        if key not in target or tuple(actual.shape) != tuple(generated.shape) or not torch.equal(actual, generated):
            raise RuntimeError(f"configured {key} is not the native generated buffer")
        report["tensor_audit"][key] = {
            "source_shape": None, "target_shape": list(actual.shape),
            "regenerated_shape": list(generated.shape), "generated_by_architecture": True,
            "source_value_loaded": False,
        }
    strides = raw_cfg.get("ECTransformer", {}).get("feat_strides")
    if not strides:
        raise RuntimeError("config ECTransformer.feat_strides is missing")
    expected_tokens = sum((1024 // int(stride)) ** 2 for stride in strides)
    if tuple(decoder.anchors.shape) != (1, expected_tokens, 4) or tuple(decoder.valid_mask.shape) != (1, expected_tokens, 1):
        raise RuntimeError(f"native 1024 anchor shapes mismatch expected {expected_tokens} tokens")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    candidates = []
    target_keys = set(target)
    for path, state in state_dict_candidates(checkpoint):
        canonical = {canonical_key(k): v for k, v in state.items()}
        overlap = len(target_keys & set(canonical))
        class_overlap = sum(1 for k in target_keys & set(canonical) if class_group(k))
        candidates.append((overlap, class_overlap, path, canonical))
        report["source_state_candidates"].append({"path": path, "tensor_count": len(state),
                                                   "target_key_overlap": overlap,
                                                   "class_key_overlap": class_overlap})
    if not candidates:
        raise RuntimeError("weights_only checkpoint contains no string-to-tensor state dict")
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    best = candidates[0]
    if len(candidates) > 1 and best[:2] == candidates[1][:2] and best[3].keys() != candidates[1][3].keys():
        raise RuntimeError(f"ambiguous source state_dict candidates: {best[2]} and {candidates[1][2]}")
    source_path, source = best[2], best[3]
    report["selected_source_state"] = source_path
    report["selected_source_tensor_count"] = len(source)

    coco_index = {name: index for index, name in enumerate(COCO_CLASSES)}
    target_index = {name: index for index, name in enumerate(TARGET_CLASSES)}
    semantic_pairs = [(coco_index[name], target_index[name], name)
                      for name in TARGET_CLASSES if name in EXPECTED_TRANSFER_NAMES]
    if {name for _, _, name in semantic_pairs} != EXPECTED_TRANSFER_NAMES or len(COCO_CLASSES) != 80:
        raise RuntimeError("static COCO/MMD semantic row mapping contract is malformed")
    report["row_mapping"] = [{"class": name, "source_coco_row": src, "target_mmd_row": dst}
                             for src, dst, name in semantic_pairs]

    source_only = sorted(set(source) - target_keys)
    if source_only:
        raise RuntimeError(f"source contains keys absent from target model: {source_only[:30]}")
    missing_source = sorted(target_keys - set(source))
    if missing_source:
        raise RuntimeError(f"target model keys absent from source checkpoint: {missing_source[:30]}")
    merged = {key: value.detach().cpu().clone() for key, value in target.items()}
    mismatches = []
    class_key_count = 0
    for key, src in source.items():
        dst = target[key]
        src_shape, dst_shape = tuple(src.shape), tuple(dst.shape)
        if key in ("decoder.anchors", "decoder.valid_mask"):
            report["tensor_audit"][key].update(source_shape=list(src_shape),
                                               source_rebuilt_shape=list(dst_shape),
                                               source_size_buffer_dropped=True)
            continue
        group = class_group(key)
        if group:
            allowed = False
            detail = {"group": group, "source_shape": list(src_shape), "target_shape": list(dst_shape)}
            if src.ndim >= 1 and dst.ndim == src.ndim and src.shape[1:] == dst.shape[1:]:
                # COCO classification axes are exactly 80 rows. Some denoising
                # embeddings include an additional no-object row; leave the
                # target's corresponding row at its random initialization.
                src_classes = src.shape[0] - (1 if group == "denoising_class_embed" and src.shape[0] == 81 else 0)
                dst_classes = dst.shape[0] - (1 if group == "denoising_class_embed" and dst.shape[0] == 13 else 0)
                if src_classes == 80 and dst_classes == 12:
                    merged[key] = copy_mapped_rows(src, dst, [a for a, _, _ in semantic_pairs],
                                                   [b for _, b, _ in semantic_pairs])
                    allowed = True
                    class_key_count += 1
                    detail.update(allowed=True, loaded_rows=[name for _, _, name in semantic_pairs],
                                  random_target_rows=[name for name in TARGET_CLASSES if name not in EXPECTED_TRANSFER_NAMES],
                                  unmatched_denoising_row_kept_initialized=(group == "denoising_class_embed" and dst.shape[0] == 13))
            report["tensor_audit"][key] = detail
            if not allowed:
                mismatches.append({"key": key, **detail})
            continue
        if src_shape == dst_shape:
            merged[key] = src.detach().cpu().to(dtype=dst.dtype).clone()
            continue
        detail = {"group": None, "source_shape": list(src_shape), "target_shape": list(dst_shape)}
        mismatches.append({"key": key, **detail})
        report["tensor_audit"][key] = detail
    if class_key_count == 0:
        raise RuntimeError("no encoder/decoder/denoising class-head tensors were found for transfer")
    if mismatches:
        raise RuntimeError(f"unapproved source/target tensor shape mismatches: {mismatches[:30]}")
    group_keys = {group: sorted(key for key in source if group in key) for group in CLASS_KEY_GROUPS}
    decoder_heads = sorted({key.rsplit(".", 1)[0] for key in group_keys["dec_score_head"]
                            if key.endswith((".weight", ".bias"))})
    report["class_head_source_keys"] = group_keys
    report["class_head_module_counts"] = {
        "enc_score_head": len({key.rsplit(".", 1)[0] for key in group_keys["enc_score_head"]
                               if key.endswith((".weight", ".bias"))}),
        "dec_score_head": len(decoder_heads),
        "denoising_class_embed": len({key.rsplit(".", 1)[0] for key in group_keys["denoising_class_embed"]
                                      if key.endswith((".weight", ".bias"))}),
    }
    if report["class_head_module_counts"] != {"enc_score_head": 1, "dec_score_head": 4,
                                               "denoising_class_embed": 1}:
        raise RuntimeError(f"expected encoder score head + four decoder score heads + denoising embedding, got {report['class_head_module_counts']}")

    # No tensors from source may be omitted except approved size-bound decoder
    # buffers; all keys in the target are present by construction, then PyTorch's
    # strict loading verifies the in-memory target structure.
    missing_required_groups = [g for g in CLASS_KEY_GROUPS
                               if not any(g in key for key in source)]
    if missing_required_groups:
        raise RuntimeError(f"source missing required class-head groups: {missing_required_groups}")
    result = model.load_state_dict(merged, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"strict in-memory load failed: missing={result.missing_keys}, unexpected={result.unexpected_keys}")
    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA initialized during checkpoint audit")
    report.update(status="passed", strict_load=True, strict_missing_keys=[], strict_unexpected_keys=[],
                  loaded_source_state=source_path, target_state_key_count=len(target),
                  source_unmatched_keys=[], class_tensor_count=class_key_count,
                  external_pretraining_used_for_training=False,
                  weights_converted_or_written=False, images_read=0, cuda_initialized=False)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = {"status": "failed", "checkpoint": str(CHECKPOINT), "errors": []}
    try:
        report = run(args)
    except Exception as exc:
        detail = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        report = getattr(args, "_audit_report", report)
        report.setdefault("errors", []).append(detail)
        report["status"] = "failed"
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                               encoding="utf-8")
    print(json.dumps({"status": report.get("status"), "output": str(args.output.resolve()),
                      "errors": report.get("errors", [])}, ensure_ascii=False), file=sys.stderr)
    return 0 if report.get("status") == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
