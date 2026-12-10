#!/usr/bin/env python3
"""Stream full native query responses for one registered Train1400 teacher.

No annotations or labels are passed to a model. Each image is transformed once
to the shared PIL-RGB bilinear-1024 view, then the true raw model outputs are
written into atomic, resumable shards. The CPU one-image path is an incomplete
probe and can never be opened as a training cache.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import types
import zipfile
from typing import Any

from research.heterogeneous_kd.cache import (ASSETS, CLASSES, CacheWriter, TeacherCache, TRAIN_IMAGE_COUNT,
                   TRAIN_MANIFEST_SHA256, canonical_json_sha256, sha256_file)


ECDET_ROOT = Path("runs/research/ecdet_x_migration_20261209")
GPU_LOCK_REL = Path("runs/ops/mmd-next-stage-20261209.gpu.lock")
ECDET_MODEL_LOADER = "pinned EdgeCrafter YAMLConfig model + final.pth ema.module strict load"
C4_MODEL_LOADER = "research.r43_production.native_runtime.load_model"


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _dataset_identity(root: Path) -> dict[str, Any]:
    import hashlib

    manifest_path = root / "runs/data/mmd-r11-coco/train.json"
    raw = manifest_path.read_bytes()
    manifest_sha = hashlib.sha256(raw).hexdigest()
    if manifest_sha != TRAIN_MANIFEST_SHA256:
        raise ValueError(f"Frozen Train1400 annotation SHA mismatch: {manifest_sha}")
    data = json.loads(raw)
    images = data.get("images", [])
    if len(images) != TRAIN_IMAGE_COUNT:
        raise ValueError(f"Expected exactly {TRAIN_IMAGE_COUNT} Train1400 images")
    categories = data.get("categories", [])
    classes = [row.get("name") for row in sorted(categories, key=lambda x: int(x["id"]))]
    if classes != CLASSES or [int(x["id"]) for x in sorted(categories, key=lambda x: int(x["id"]))] != list(range(12)):
        raise ValueError(f"Frozen Train1400 category order mismatch: {classes}")
    image_ids = {int(x["id"]): x for x in images}
    if len(image_ids) != TRAIN_IMAGE_COUNT:
        raise ValueError("Duplicate Train1400 image ID")
    anns_by_image: dict[int, list[dict[str, Any]]] = {key: [] for key in image_ids}
    for annotation in data.get("annotations", []):
        image_id = int(annotation["image_id"])
        if image_id not in anns_by_image:
            raise ValueError(f"Annotation references a non-Train1400 image: {image_id}")
        if int(annotation["category_id"]) not in range(12):
            raise ValueError(f"Annotation class is outside the fixed class order: {annotation}")
        anns_by_image[image_id].append(annotation)
    full_ann_hash = hashlib.sha256()
    records = []
    seen_names: set[str] = set()
    for index, image in enumerate(images):
        name = str(image["file_name"])
        if Path(name).name != name or name in seen_names:
            raise ValueError(f"Unsafe or duplicate Train1400 filename: {name}")
        seen_names.add(name)
        image_id = int(image["id"])
        ann_records = sorted(anns_by_image[image_id], key=lambda row: int(row["id"]))
        ann_bytes = b"\n".join(_canonical_bytes(row) for row in ann_records)
        ann_sha = hashlib.sha256(ann_bytes).hexdigest()
        full_ann_hash.update(str(image_id).encode("ascii")); full_ann_hash.update(b"\0")
        full_ann_hash.update(ann_bytes); full_ann_hash.update(b"\n")
        records.append({
            "index": index,
            "image_id": image_id,
            "file_name": name,
            "width": int(image["width"]),
            "height": int(image["height"]),
            "image_sha256": None,
            "annotation_sha256": ann_sha,
            "annotation_count": len(ann_records),
            "view_sha256": None,
        })
    return {"split": "Train1400", "manifest_sha256": manifest_sha,
            "annotation_sha256": manifest_sha,
            "canonical_annotation_records_sha256": full_ann_hash.hexdigest(),
            "class_order": CLASSES, "images": records}


def _view_for_file(root: Path, record: dict[str, Any]):
    import numpy as np
    from PIL import Image
    import torchvision.transforms.functional as F
    from torchvision.transforms import InterpolationMode

    path = (root / "datasets/Train2000/visible" / record["file_name"]).resolve(strict=True)
    image_root = (root / "datasets/Train2000/visible").resolve(strict=True)
    if image_root not in path.parents:
        raise ValueError(f"Train1400 image escaped the fixed image directory: {path}")
    raw_sha = sha256_file(path)
    with Image.open(path) as source:
        if list(source.size) != [record["width"], record["height"]]:
            raise ValueError(f"Image dimensions differ from frozen Train1400 record: {path.name}")
        resized = F.resize(source.convert("RGB"), [1024, 1024],
                           interpolation=InterpolationMode.BILINEAR)
        rgb = np.asarray(resized, dtype=np.uint8).copy()
    view_sha = hashlib.sha256(rgb.tobytes(order="C")).hexdigest()
    unit_chw = np.ascontiguousarray(rgb.astype(np.float32).transpose(2, 0, 1) / np.float32(255.0))
    return {**record, "image_sha256": raw_sha, "view_sha256": view_sha}, unit_chw


def _state_sha_native(state: dict[str, Any], torch, *, include_metadata: bool) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        if not torch.is_tensor(tensor):
            raise TypeError(f"Non-tensor model state entry: {name}")
        raw = tensor.detach().contiguous().cpu()
        digest.update(name.encode("utf-8"))
        if include_metadata:
            digest.update(str(raw.dtype).encode("ascii"))
            digest.update(str(tuple(raw.shape)).encode("ascii"))
        digest.update(raw.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _verify_config_overlay(root: Path, config: Path, overlay_receipt: Path) -> list[dict[str, str]]:
    receipt = _json(overlay_receipt)
    if receipt.get("status") != "passed":
        raise ValueError("ECDet resolved config overlay receipt is not passed")
    config_root = Path(receipt["config_root"]).resolve(strict=True)
    rows = []
    for rel, expected in sorted(receipt.get("files_sha256", {}).items()):
        path = (config_root / rel).resolve(strict=True)
        if config_root not in path.parents:
            raise ValueError(f"Unsafe ECDet config include path: {rel}")
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"ECDet config include hash mismatch: {rel}")
        rows.append({"path": str(Path(rel)), "sha256": actual})
    config_sha = sha256_file(config)
    if config_sha != ASSETS["ECDet"]["config_sha256"]:
        raise ValueError("ECDet effective config SHA differs from the fixed Final50 run")
    if not any(Path(row["path"]).name == config.name and row["sha256"] == config_sha for row in rows):
        raise ValueError("Resolved ECDet include receipt does not bind the formal config")
    return rows


# Non-runtime files present in the pinned C4 DEIM archive but not in the R43 extracted tree
# (measured 2026-12-10: the other 98 files are byte-identical to the archive).
C4_ARCHIVE_FILES_NOT_EXTRACTED = frozenset({
    ".DS_Store", ".gitignore", "README.md", "figures/teaser_a.png", "figures/teaser_b.png",
    "requirements.txt", "tools/benchmark/dataset.py", "tools/benchmark/get_info.py",
    "tools/benchmark/requirements.txt", "tools/benchmark/trt_benchmark.py", "tools/benchmark/utils.py",
    "tools/dataset/remap_obj365.py", "tools/dataset/resize_obj365.py",
    "tools/deployment/export_onnx.py", "tools/deployment/export_yolo_w_nms.py",
    "tools/inference/onnx_inf.py", "tools/inference/openvino_inf.py",
    "tools/inference/requirements.txt", "tools/inference/torch_inf.py",
    "tools/inference/torch_inf_vis.py", "tools/inference/trt_inf.py",
    "tools/reference/convert_weight.py", "tools/reference/safe_training.sh",
    "tools/visualization/fiftyone_vis.py", "train.py"})


def _verify_extracted_source(archive: Path, source: Path,
                             allowed_modified: dict[str, str] | None = None,
                             allowed_missing: frozenset[str] = frozenset()) -> None:
    """Bind the active source tree byte-for-byte to the pinned archive.

    Every active file must exist in the archive with identical bytes (except the exactly
    listed ``allowed_modified`` patches). Archive files absent from the active tree must be
    listed exactly in ``allowed_missing``; any other missing or extra file fails closed.
    """
    allowed_modified = allowed_modified or {}
    source = source.resolve(strict=True)
    with zipfile.ZipFile(archive) as bundle:
        members = [name for name in bundle.namelist() if not name.endswith("/")]
        if source.name == "ecdetseg":
            rel_names = {name.split("/ecdetseg/", 1)[1]: name for name in members
                         if "/ecdetseg/" in name}
        elif source.name == "DEIM":
            roots = {name.split("/", 1)[0] for name in members}
            if len(roots) != 1 or any("/" not in name for name in members):
                raise ValueError(f"Pinned DEIM archive does not have a single root directory: {sorted(roots)[:4]}")
            prefix = next(iter(roots)) + "/"
            rel_names = {name[len(prefix):]: name for name in members}
        else:
            raise ValueError(f"Unknown pinned model source root: {source}")
        if not allowed_missing <= set(rel_names):
            raise ValueError(f"Allowed-missing list names files absent from the archive: {sorted(allowed_missing - set(rel_names))[:4]}")
        actual = {str(path.relative_to(source)): path for path in source.rglob("*")
                  if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"}
        missing, extra = set(rel_names) - set(actual) - allowed_missing, set(actual) - set(rel_names)
        if missing or extra:
            raise ValueError(f"Active model source file set differs from pinned archive; missing={sorted(missing)[:4]} extra={sorted(extra)[:4]}")
        for rel, path in actual.items():
            if rel in allowed_modified:
                if sha256_file(path) != allowed_modified[rel]:
                    raise ValueError(f"Active patched source hash mismatch: {rel}")
                continue
            expected = hashlib.sha256(bundle.read(rel_names[rel])).hexdigest()
            if sha256_file(path) != expected:
                raise ValueError(f"Active source differs from pinned archive: {rel}")


def _ecdet_paths(root: Path) -> dict[str, Path]:
    base = root / ECDET_ROOT
    return {
        "root": base,
        "source": base / "source-guarded-04/ecdetseg",
        "patch_receipt": base / "source-guarded-04/prepare_source_receipt.json",
        "config": base / "config-overlay-03/ecdet/ecdet_x_tx_1024_mmd_formal.yml",
        "overlay_receipt": base / "config-overlay-03/overlay_receipt.json",
        "checkpoint": base / "formal-final-20261209a/final.pth",
        "run_receipt": base / "formal-final-20261209a/run_receipt.json",
        "source_archive": base / "EdgeCrafter-d8752b75.zip",
    }


def _load_ecdet(root: Path, out: Path, device: str, torch):
    paths = _ecdet_paths(root)
    asset = ASSETS["ECDet"]
    for key in ("source", "patch_receipt", "config", "overlay_receipt", "checkpoint",
                "run_receipt", "source_archive"):
        paths[key].resolve(strict=True)
    if sha256_file(paths["source_archive"]) != asset["source_archive_sha256"]:
        raise ValueError("ECDet pinned EdgeCrafter source archive SHA mismatch")
    if sha256_file(paths["checkpoint"]) != asset["checkpoint_sha256"]:
        raise ValueError("ECDet Final50 EMA checkpoint SHA mismatch")
    if sha256_file(paths["config"]) != asset["config_sha256"]:
        raise ValueError("ECDet Final50 effective config SHA mismatch")
    patch = _json(paths["patch_receipt"])
    if (patch.get("status") != "passed"
            or patch.get("source_commit") != asset["source_commit"]
            or patch.get("source_archive_sha256") != asset["source_archive_sha256"]
            or patch.get("patch_id") != asset["raw_loss_guard_patch_id"]
            or patch.get("patched_criterion_sha256") != asset["raw_loss_guard_criterion_sha256"]):
        raise ValueError("ECDet pinned source patch receipt identity mismatch")
    _verify_extracted_source(paths["source_archive"], paths["source"], {
        "engine/edgecrafter/criterion.py": asset["raw_loss_guard_criterion_sha256"]})
    config_files = _verify_config_overlay(root, paths["config"], paths["overlay_receipt"])
    run = _json(paths["run_receipt"])
    identity = run.get("identity")
    if run.get("status") != "passed" or not isinstance(identity, dict):
        raise ValueError("ECDet Final50 run receipt is not complete")
    expected = {
        "source_commit": asset["source_commit"],
        "source_archive_sha256": asset["source_archive_sha256"],
        "config_sha256": asset["config_sha256"],
        "raw_loss_guard_patch_id": asset["raw_loss_guard_patch_id"],
        "raw_loss_guard_criterion_sha256": asset["raw_loss_guard_criterion_sha256"],
        "training_loop_policy": "mmd-fixed-final-ema-no-best-reload-v1",
        "amp_dtype": "bfloat16",
        "train_annotation_sha256": TRAIN_MANIFEST_SHA256,
    }
    if any(identity.get(key) != value for key, value in expected.items()):
        raise ValueError("ECDet training receipt differs from the fixed Final50 source/config/data contract")
    # Model construction comes from the same pinned EdgeCrafter source/config as
    # formal training. The trained Final EMA replaces the fresh module strictly.
    sys.path.insert(0, str(paths["source"]))
    from engine.core import YAMLConfig

    cfg = YAMLConfig(str(paths["config"]), device=device, output_dir=str(out))
    if (cfg.yaml_cfg.get("num_classes") != 12
            or cfg.yaml_cfg.get("eval_spatial_size") != [1024, 1024]
            or cfg.yaml_cfg.get("train_dataloader", {}).get("dataset", {}).get("ann_file")
            != str(root / "runs/data/mmd-r11-coco/train.json")):
        raise ValueError("ECDet model config differs from the frozen RGB12 1024 Train1400 recipe")
    model = cfg.model.to(device).eval()
    payload = torch.load(paths["checkpoint"], map_location="cpu", weights_only=True)
    if (payload.get("last_epoch") != asset["last_epoch"]
            or payload.get("ema", {}).get("updates") != asset["ema_updates"]
            or payload.get("ecdet_training") != identity):
        raise ValueError("ECDet final checkpoint state does not match run receipt / Final50 EMA")
    ema_state = payload.get("ema", {}).get("module")
    if not isinstance(ema_state, dict):
        raise ValueError("ECDet final checkpoint lacks ema.module state")
    state_digest = _state_sha_native(ema_state, torch, include_metadata=True)
    if state_digest != asset["ema_tensor_sha256"]:
        raise ValueError("ECDet final EMA tensor fingerprint mismatch")
    loaded = model.load_state_dict(ema_state, strict=True)
    if loaded.missing_keys or loaded.unexpected_keys:
        raise RuntimeError("ECDet Final50 EMA strict model load reported missing/unexpected keys")
    del payload, ema_state
    provenance = {
        "asset_id": asset["asset_id"],
        "checkpoint_sha256": asset["checkpoint_sha256"],
        "checkpoint_selection": asset["checkpoint_selection"],
        "weight_state": asset["weight_state"],
        "loaded_state_sha256": state_digest,
        "source_commit": asset["source_commit"],
        "source_archive_sha256": asset["source_archive_sha256"],
        "config_sha256": asset["config_sha256"],
        "config_overlay_receipt_sha256": sha256_file(paths["overlay_receipt"]),
        "resolved_config_files": config_files,
        "raw_loss_guard_patch_id": asset["raw_loss_guard_patch_id"],
        "raw_loss_guard_criterion_sha256": asset["raw_loss_guard_criterion_sha256"],
        "response_field": asset["response_field"],
        "response_semantics": asset["response_semantics"],
        "artifact_hashes_verified": True,
        "model_loader": ECDET_MODEL_LOADER,
        "model_loader_sha256": asset["source_archive_sha256"],
        "source_root": str(paths["source"]),
        "checkpoint_path": str(paths["checkpoint"]),
        "config_path": str(paths["config"]),
        "run_receipt_sha256": sha256_file(paths["run_receipt"]),
    }
    return model, provenance, paths


def _install_unused_c4_import_shims() -> None:
    """Match the existing C4 inference loader's fail-loud unused import shims."""
    if importlib.util.find_spec("faster_coco_eval") is None:
        import pycocotools.mask
        from pycocotools.coco import COCO as PyCOCO
        from pycocotools.cocoeval import COCOeval as PyCOCOeval

        def fail(*_args, **_kwargs):
            raise RuntimeError("unused faster_coco_eval shim was called")

        class UnusedCOCO(PyCOCO):
            def __init__(self, *args, **kwargs):
                fail(*args, **kwargs)

        class UnusedCOCOeval(PyCOCOeval):
            def __init__(self, *args, **kwargs):
                fail(*args, **kwargs)

        module = types.ModuleType("faster_coco_eval")
        module.__path__ = []
        module.COCO, module.COCOeval_faster = UnusedCOCO, UnusedCOCOeval
        module.init_as_pycocotools = lambda: None
        core = types.ModuleType("faster_coco_eval.core")
        core.__path__ = []
        core.mask = pycocotools.mask
        sys.modules.update({"faster_coco_eval": module, "faster_coco_eval.core": core,
                            "faster_coco_eval.core.mask": pycocotools.mask})
    if importlib.util.find_spec("calflops") is None:
        module = types.ModuleType("calflops")
        def fail(*_args, **_kwargs):
            raise RuntimeError("unused calflops shim was called")
        module.calculate_flops = fail
        sys.modules["calflops"] = module


def _load_c4(root: Path, out: Path, device: str, torch):
    asset = ASSETS["C4"]
    source = root / "runs/ops/r43-production/source/DEIM"
    config = root / "runs/incoming/r43-c4/train/effective_config.yml"
    checkpoint = root / "runs/incoming/r43-c4/train/epoch100.pth"
    archive = root / "runs/ops/r43-production/DEIM-09d35d53d39ee3145a1e61e3a989b28b9468d1dd.zip"
    recipe_path = root / "research/r43_production/recipes.json"
    for path in (source, config, checkpoint, archive, recipe_path):
        path.resolve(strict=True)
    frozen = _json(recipe_path)
    record = frozen["checkpoint"]
    if (sha256_file(checkpoint) != asset["checkpoint_sha256"]
            or sha256_file(config) != asset["config_sha256"]
            or sha256_file(archive) != asset["source_archive_sha256"]
            or sha256_file(root / "research/r43_production/native_runtime.py") != asset["runtime_sha256"]
            or record.get("sha256") != asset["checkpoint_sha256"]
            or record.get("loaded_ema_sha256") != asset["loaded_ema_sha256"]
            or record.get("ema_updates") != asset["ema_updates"]):
        raise ValueError("C4 Final100 checkpoint/config/source/runtime/EMA identity mismatch")
    _verify_extracted_source(archive, source, allowed_missing=C4_ARCHIVE_FILES_NOT_EXTRACTED)
    sys.path.insert(0, str(root))
    # Both paths import the pinned DEIM tree, whose dataset module eagerly imports the unused
    # faster_coco_eval; install the same fail-loud shim before either load path runs.
    _install_unused_c4_import_shims()
    if device == "cuda":
        from research.r43_production.native_runtime import load_model
        model, _post, loaded_sha = load_model(source, config, checkpoint, record)
    else:
        # CPU path mirrors native_runtime.load_model's strict EMA loading; it
        # keeps the same pinned source tree, effective config and checkpoint.
        sys.path.insert(0, str(source.resolve()))
        from engine.core import YAMLConfig
        torchvision_version = importlib.metadata.version("torchvision").split("+")[0]
        if torchvision_version not in {"0.16.2", "0.22.1"}:
            raise RuntimeError(f"Unverified C4 torchvision version: {torchvision_version}")
        cfg = YAMLConfig(str(config), device="cpu", output_dir=str(out), resume=None, tuning=None)
        cfg_dict = _json(config)
        cfg.yaml_cfg = cfg_dict
        for key in list(cfg.__dict__):
            if not key.startswith("_") and key in cfg_dict:
                setattr(cfg, key, cfg_dict[key])
        cfg.tuning = cfg.resume = None
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        ema = payload.get("ema", {}).get("module")
        if not isinstance(ema, dict) or payload.get("last_epoch") != 99:
            raise ValueError("C4 checkpoint does not contain Final100 EMA state")
        model = cfg.model.cpu().eval()
        loaded = model.load_state_dict(ema, strict=True)
        if loaded.missing_keys or loaded.unexpected_keys:
            raise RuntimeError("C4 Final100 EMA strict CPU load failed")
        loaded_sha = hashlib.sha256()
        for name, tensor in model.state_dict().items():
            data = tensor.detach().contiguous().numpy().tobytes()
            if data != ema[name].detach().cpu().contiguous().numpy().tobytes():
                raise RuntimeError(f"C4 loaded EMA tensor mismatch: {name}")
            loaded_sha.update(name.encode("utf-8")); loaded_sha.update(data)
        loaded_sha = loaded_sha.hexdigest()
        del payload, ema
        post = cfg.postprocessor
        if post.num_classes != 12 or post.num_top_queries != 300 or not post.use_focal_loss:
            raise ValueError("C4 postprocessor output contract changed")
    if loaded_sha != asset["loaded_ema_sha256"]:
        raise ValueError("C4 loaded EMA fingerprint mismatch")
    model.eval()
    provenance = {
        "asset_id": asset["asset_id"],
        "checkpoint_sha256": asset["checkpoint_sha256"],
        "checkpoint_selection": asset["checkpoint_selection"],
        "weight_state": asset["weight_state"],
        "loaded_state_sha256": loaded_sha,
        "config_sha256": asset["config_sha256"],
        "source_archive_sha256": asset["source_archive_sha256"],
        "runtime_sha256": asset["runtime_sha256"],
        "response_field": asset["response_field"],
        "response_semantics": asset["response_semantics"],
        "artifact_hashes_verified": True,
        "model_loader": C4_MODEL_LOADER,
        "model_loader_sha256": asset["runtime_sha256"],
        "resolved_config_files": [{"path": str(config.relative_to(root)),
                                   "sha256": sha256_file(config)}],
        "checkpoint_path": str(checkpoint),
        "config_path": str(config),
        "source_root": str(source),
    }
    return model, provenance, {"config": config, "checkpoint": checkpoint,
                               "source_archive": archive}


def _load_lt(root: Path, out: Path, device: str, torch):
    asset = ASSETS["LT"]
    checkpoint = Path("/mnt/mmdtraining/r45-large-1616-01/formal/native/exported_models/exported_last.pt")
    runtime = root / "research/r45/runtime.py"
    if (sha256_file(checkpoint) != asset["checkpoint_sha256"]
            or sha256_file(runtime) != asset["export_runtime_sha256"]):
        raise ValueError("LT fixed Final72 checkpoint/runtime SHA mismatch")
    from lightly_train._task_models.task_model_helpers import load_model
    helper = Path(importlib.util.find_spec("lightly_train._task_models.task_model_helpers").origin)
    if sha256_file(helper) != asset["loader_module_sha256"]:
        raise ValueError("LT pinned lightly-train loader module SHA mismatch")
    model = load_model(str(checkpoint), device=device).eval()
    if list(model.classes.values()) != CLASSES:
        raise ValueError("LT class order mismatch")
    state = model.state_dict()
    state_digest = _state_sha_native(state, torch, include_metadata=True)
    provenance = {
        "asset_id": asset["asset_id"], "checkpoint_sha256": asset["checkpoint_sha256"],
        "checkpoint_selection": asset["checkpoint_selection"], "weight_state": asset["weight_state"],
        "loaded_state_sha256": state_digest, "export_runtime_sha256": asset["export_runtime_sha256"],
        "loader_module_sha256": asset["loader_module_sha256"],
        "lightly_train_version": importlib.metadata.version("lightly-train"),
        "response_field": asset["response_field"], "response_semantics": asset["response_semantics"],
        "artifact_hashes_verified": True, "model_loader": "lightly_train.task_model_helpers.load_model",
        "model_loader_sha256": asset["loader_module_sha256"],
        "resolved_config_files": [{"path": str(runtime.relative_to(root)), "sha256": sha256_file(runtime)}],
        "checkpoint_path": str(checkpoint),
    }
    return model, provenance, {"checkpoint": checkpoint, "runtime": runtime}


def _load_teacher(teacher_id: str, root: Path, out: Path, device: str, torch):
    if teacher_id == "ECDet":
        return _load_ecdet(root, out, device, torch)
    if teacher_id == "C4":
        return _load_c4(root, out, device, torch)
    return _load_lt(root, out, device, torch)


def _prepare_model_input(unit_chw, teacher_id: str, model, torch, device):
    tensor = torch.from_numpy(unit_chw).to(device=device, dtype=torch.float32)
    if teacher_id == "ECDet":
        mean = tensor.new_tensor([0.485, 0.456, 0.406])[:, None, None]
        std = tensor.new_tensor([0.229, 0.224, 0.225])[:, None, None]
        tensor = (tensor - mean) / std
    elif teacher_id == "LT":
        norm = model.image_normalize
        mean = tensor.new_tensor(norm["mean"])[:, None, None]
        std = tensor.new_tensor(norm["std"])[:, None, None]
        tensor = (tensor - mean) / std
    return tensor[None]


def _forward(model, teacher_id: str, tensor, torch, device: str):
    if teacher_id == "LT":
        raw = model(tensor)
        logits, boxes = raw.logits, raw.boxes
    else:
        if teacher_id == "ECDet" and device == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                raw = model(tensor)
        else:
            raw = model(tensor)
        logits, boxes = raw["pred_logits"], raw["pred_boxes"]
    if tuple(logits.shape) != (1, 300, 12) or tuple(boxes.shape) != (1, 300, 4):
        raise ValueError(f"{teacher_id} complete raw output shape mismatch: {tuple(logits.shape)}, {tuple(boxes.shape)}")
    if not torch.isfinite(logits).all() or not torch.isfinite(boxes).all():
        raise FloatingPointError(f"{teacher_id} raw response contains non-finite values")
    return logits[0].float().cpu().numpy().astype("float32", copy=False), \
        boxes[0].float().cpu().numpy().astype("float32", copy=False)


def _resource_preflight(torch, device: str) -> dict[str, Any]:
    meminfo = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(("MemAvailable:", "SwapFree:")):
            name, value, *_ = line.split()
            meminfo[name.rstrip(":").lower() + "_kib"] = int(value)
    psi = Path("/proc/pressure/memory").read_text().splitlines()
    some = next(row for row in psi if row.startswith("some "))
    psi_avg10 = float(next(part.split("=", 1)[1] for part in some.split() if part.startswith("avg10=")))
    if meminfo.get("memavailable_kib", 0) < 6 * 1024 * 1024 or psi_avg10 > 1.0:
        raise RuntimeError(f"Host memory gate failed: {meminfo}, {psi}")
    result = {"meminfo": meminfo, "memory_psi": psi,
              "minimum_mem_available_kib": 6 * 1024 * 1024, "max_memory_psi_some_avg10": 1.0}
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable for approved full cache generation")
        free, total = torch.cuda.mem_get_info(0)
        if free < 6 * 1024**3:
            raise RuntimeError(f"GPU has only {free / 2**20:.0f} MiB free; need 6144 MiB")
        # mem_get_info above creates this process's own CUDA context, which nvidia-smi then lists;
        # only foreign compute processes violate the exclusive-GPU contract.
        listed = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                                text=True, capture_output=True, check=True).stdout.split()
        apps = ",".join(pid for pid in listed if int(pid) != os.getpid())
        if apps:
            raise RuntimeError(f"GPU compute processes already active: {apps}")
        result["gpu"] = {"device_name": torch.cuda.get_device_name(0),
                         "free_bytes_before_model": int(free), "total_bytes": int(total),
                         "compute_apps_before_model": apps, "own_pid_excluded": os.getpid()}
    return result


def _acquire_gpu_lock(root: Path):
    path = root / GPU_LOCK_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = path.open("a+")
    try:
        fcntl.flock(fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fd.close()
        raise RuntimeError(f"Shared GPU lock is busy: {path}")
    return fd


def _budget(teacher_id: str) -> dict[str, Any]:
    raw_values = TRAIN_IMAGE_COUNT * 300 * (12 + 4) * 4
    return {
        "scope": "planning estimate; not a measured full-cache run",
        "teachers_in_frozen_pair": ["C4", "ECDet"],
        "reserved_total_wall_seconds_pair": 1200,
        "reserved_seconds_per_teacher_in_pair": 600,
        "selected_teacher_reserved_seconds": 600,
        "uncompressed_response_values_bytes_per_teacher": raw_values,
        "uncompressed_response_values_mib_per_teacher": round(raw_values / 2**20, 2),
        "pair_numeric_value_bytes": raw_values * 2,
        "pair_disk_allowance_mib_including_index_and_shards": 150,
        "historical_peak_gpu_reserved_mib": {"C4": 2440, "ECDet": 550},
        "gpu_preflight_min_free_mib": 6144,
        "gpu_reserved_hard_limit_mib": 6656,
        "cpu_memory_cap_gib_for_future_service": 4,
        "host_mem_available_min_gib": 6,
        "basis": "C4 measured shared-view two-image and eight-image smoke; ECDet formal H600 600-image BF16 inference 33.657s extrapolates about 79s/1400 but is not cache precision/throughput measurement; reserve ten minutes each for checkpoint/config verification, forward, hashing and writes",
        "selected_teacher": teacher_id,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/home/luqie/projects/mmd"))
    parser.add_argument("--teacher", choices=tuple(ASSETS), required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--max-images", type=int, default=TRAIN_IMAGE_COUNT)
    parser.add_argument("--shard-size", type=int, default=16)
    parser.add_argument("--max-wall-seconds", type=float, default=600)
    parser.add_argument("--estimate-only", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve(strict=True)
    if args.estimate_only:
        if args.out is not None:
            raise ValueError("--estimate-only does not accept --out")
        print(json.dumps({"status": "estimate_only", **_budget(args.teacher)}, indent=2))
        return 0
    if args.out is None:
        raise ValueError("--out is required unless using --estimate-only")
    if args.device == "cpu" and args.max_images != 1:
        raise ValueError("CPU mode is an explicitly bounded one-image loader/forward probe")
    if not 1 <= args.max_images <= TRAIN_IMAGE_COUNT:
        raise ValueError("--max-images must be in 1..1400")
    if args.device == "cuda" and args.max_wall_seconds > 600:
        raise ValueError("Per-teacher GPU wall budget cannot exceed ten minutes")

    out = args.out.resolve()
    if out == root or root not in out.parents:
        raise ValueError("Cache output must be a unique child of the project runs/ tree")
    if "Test1000" in str(out) or "H600" in str(out):
        raise ValueError("Cache output path is not permitted to name evaluation/test splits")
    root_runs = (root / "runs").resolve()
    if root_runs not in out.parents:
        raise ValueError("Large cache outputs must remain under ignored runs/")

    if out.exists() and (out / "manifest.json").exists():
        prior = _json(out / "manifest.json")
        if prior.get("status") == "complete":
            cache = TeacherCache(out)
            if cache.teacher_id != args.teacher:
                raise ValueError("Completed cache at output path is a different teacher asset")
            print(json.dumps({"status": "complete_cache_reused", "teacher_id": args.teacher,
                              "manifest": str(out / "manifest.json"),
                              "manifest_sha256": sha256_file(out / "manifest.json")}))
            return 0

    import torch
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        if torch.cuda.is_initialized():
            raise RuntimeError("CPU cache probe imported CUDA before setting the CPU-only boundary")
    else:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    lock = _acquire_gpu_lock(root) if args.device == "cuda" else None
    started = time.monotonic()
    try:
        resources = _resource_preflight(torch, args.device)
        dataset = _dataset_identity(root)
        model, provenance, model_paths = _load_teacher(args.teacher, root, out, args.device, torch)
        if args.teacher == "ECDet":
            config_files = provenance["resolved_config_files"]
        else:
            config_files = provenance["resolved_config_files"]
        provenance["dataset_manifest_sha256"] = dataset["manifest_sha256"]
        provenance["annotation_sha256"] = dataset["annotation_sha256"]
        provenance["canonical_view_contract_id"] = "pil-rgb-torchvision-bilinear-square1024-v1"
        provenance["execution_device"] = args.device
        provenance["execution_precision"] = (
            "BF16 autocast outputs FP32" if args.teacher == "ECDet" and args.device == "cuda"
            else "FP32 model forward")
        provenance["model_library_versions"] = {
            name: version for name, version in (("torch", str(torch.__version__)),
                                                ("torchvision", importlib.metadata.version("torchvision")))
        }
        if args.teacher == "ECDet":
            provenance["model_loader"] = ECDET_MODEL_LOADER
        if args.teacher == "C4":
            provenance["model_loader"] = C4_MODEL_LOADER
        writer = CacheWriter(out, args.teacher, dataset,
                             shard_size=args.shard_size if args.device == "cuda" else 1,
                             provenance=provenance)
        if writer.manifest["status"] == "complete":
            cache = TeacherCache(out)
            if cache.teacher_id != args.teacher:
                raise ValueError("Completed cache at output path is a different teacher asset")
            print(json.dumps({"status": "complete_cache_reused", "teacher_id": args.teacher,
                              "manifest": str(out / "manifest.json")}))
            return 0

        device = "cuda:0" if args.device == "cuda" else "cpu"
        completed = writer.completed_image_count()
        target = min(args.max_images, TRAIN_IMAGE_COUNT)
        if completed > target:
            raise ValueError("Requested max-images is below the existing contiguous cache prefix")
        forward_seconds = 0.0
        processed = 0
        while completed < target:
            shard_stop = min(completed + writer.shard_size, target)
            if args.device == "cuda" and (shard_stop - completed) != writer.shard_size:
                # Use a final partial shard only at the complete 1400-image edge.
                if shard_stop != TRAIN_IMAGE_COUNT:
                    raise ValueError("CUDA cache generation uses complete fixed-size shards; only the final shard may be short")
            names, records, logits, boxes = [], [], [], []
            for index in range(completed, shard_stop):
                if time.monotonic() - started >= args.max_wall_seconds:
                    raise TimeoutError("Teacher cache exceeded its fixed wall-time budget; completed shards remain resumable")
                base_record = dataset["images"][index]
                processed_record, unit_chw = _view_for_file(root, base_record)
                inp = _prepare_model_input(unit_chw, args.teacher, model, torch, device)
                t0 = time.monotonic()
                with torch.inference_mode():
                    row_logits, row_boxes = _forward(model, args.teacher, inp, torch, device)
                if args.device == "cuda":
                    torch.cuda.synchronize()
                forward_seconds += time.monotonic() - t0
                logits.append(row_logits)
                boxes.append(row_boxes)
                records.append(processed_record)
                names.append(base_record["file_name"])
                processed += 1
                if time.monotonic() - started >= args.max_wall_seconds:
                    raise TimeoutError("Teacher cache exceeded its fixed wall-time budget after a forward; prior shards remain resumable")
            rows = {
                "class_logits": __import__("numpy").stack(logits).astype("float32", copy=False),
                "boxes_cxcywh": __import__("numpy").stack(boxes).astype("float32", copy=False),
                "query_ids": __import__("numpy").broadcast_to(
                    __import__("numpy").arange(300, dtype="int16"), (len(names), 300)).copy(),
            }
            writer.append_shard(completed, rows, records)
            completed += len(names)

        if target == TRAIN_IMAGE_COUNT:
            if args.device != "cuda":
                raise ValueError("CPU execution cannot produce an accepted complete Train1400 teacher cache")
            execution = {
                "device": args.device,
                "precision": provenance["execution_precision"],
                "images_generated_this_attempt": processed,
                "forward_wall_seconds_this_attempt": forward_seconds,
                "total_wall_seconds_this_attempt": time.monotonic() - started,
                "resource_preflight": resources,
                "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                "gpu_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                "status": "complete",
            }
            if execution["gpu_peak_reserved_mib"] > 6656:
                raise RuntimeError("Teacher cache exceeded the fixed 6.5 GiB GPU reserved-memory budget")
            writer.finalize(execution)
            cache = TeacherCache(out)
            print(json.dumps({"status": "complete", "teacher_id": cache.teacher_id,
                              "images": len(cache._index), "manifest": str(out / "manifest.json"),
                              "manifest_sha256": sha256_file(out / "manifest.json"),
                              "execution": execution}, indent=2))
        else:
            # The CPU one-image probe deliberately remains status=building and
            # cannot satisfy TeacherCache's complete-cache requirements.
            print(json.dumps({"status": "partial_cpu_probe" if args.device == "cpu" else "partial_cache",
                              "teacher_id": args.teacher, "device": args.device,
                              "new_images": processed, "contiguous_cached_images": writer.completed_image_count(),
                              "manifest": str(out / "manifest.json"),
                              "manifest_sha256": sha256_file(out / "manifest.json"),
                              "forward_wall_seconds": forward_seconds,
                              "complete_cache_accepted": False}, indent=2))
        return 0
    finally:
        if lock is not None:
            lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
