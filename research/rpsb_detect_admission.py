"""Two-update, real-detection-loss RPSB admission on the admitted R38-C3 parent.

This entry is intentionally separate from the synthetic CPU preflight and does
not launch itself. Run it only after R45 releases the GPU. It uses two real
Train1400 samples, the frozen 1024 C3 config, the configured DEIMCriterion,
the configured AdamW defaults and two successful optimizer updates. It reads
only the H600 filename manifest for a split-overlap check, never H600 images
or annotations, and writes no checkpoint.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import resource
import socket
import subprocess
import sys
import time
import traceback


CHECKPOINT_REL = Path("runs/ops/r38-c3/train/final100-ema.pth")
CONFIG_REL = Path("runs/ops/r38-c3/train/effective_config.yml")
COMPLETE_REL = Path("runs/ops/r38-c3/train/complete.json")
EXPECTED_CHECKPOINT_SHA256 = "cb8e887c7579c86ac440701591efd98abe182de867f286fae692eb06d43841be"
SOURCE_REL = Path("runs/ops/r15-research/deimv2/DEIMv2-f005f50ce565e63f6c298feccb51901a98c3d035")
SOURCE_ARCHIVE_REL = SOURCE_REL.with_suffix(".zip")
EXPECTED_SOURCE_ARCHIVE_SHA256 = "cb9ad7c72b25ab22388c30631ded5a2ffaf54e897bdd421777d3a482923e5a9e"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_digest(module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def active_r45_train() -> list[dict]:
    active = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            args = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
        except (OSError, PermissionError):
            continue
        if "linux_runtime.py train --size large" in args and "r45-large-1616-01" in args:
            active.append({"pid": int(entry.name), "cmdline": args.strip()})
    return active


def project_path(raw_path: str | Path, root: Path) -> Path:
    """Rebase a frozen Windows project path onto this identical TX checkout."""
    value = str(raw_path)
    windows = PureWindowsPath(value)
    parts = list(windows.parts)
    folded = [part.casefold() for part in parts]
    marker = next((i for i in range(len(parts) - 1)
                   if folded[i] == "projects" and folded[i + 1] == "mmd"), None)
    if marker is not None:
        return root.joinpath(*parts[marker + 2:])
    native = Path(value)
    if native.is_absolute():
        return native
    return root / native


def audit_training_annotation(root: Path, annotation_path: Path, complete: dict) -> dict:
    data = json.loads(annotation_path.read_text(encoding="utf-8"))
    train_images = data.get("images", [])
    categories = data.get("categories", [])
    identity = complete.get("identity", {})
    if len(train_images) != 1400 or identity.get("training_images") != 1400:
        raise RuntimeError(f"Resolved training annotation is not Train1400: {len(train_images)} rows")
    if len(categories) != 12:
        raise RuntimeError(f"Resolved training annotation has {len(categories)} classes, expected 12")
    visible_names = {Path(row["file_name"]).name.casefold() for row in train_images}
    h600_manifest = root / ".e02-split/multimodal_val_30.txt"
    h600_names = {PureWindowsPath(line.strip()).name.casefold()
                  for line in h600_manifest.read_text(encoding="utf-8-sig").splitlines() if line.strip()}
    overlap = sorted(visible_names & h600_names)
    if overlap or identity.get("h600_training_overlap") not in (False, None):
        raise RuntimeError(f"Resolved RPSB training data overlaps H600: {len(overlap)} image names")
    return {"training_images": len(train_images), "classes": len(categories),
            "h600_training_overlap": len(overlap), "h600_manifest_sha256": sha256(h600_manifest),
            "annotation_path": str(annotation_path), "annotation_sha256": sha256(annotation_path),
            "class_ids": sorted(int(c["id"]) for c in categories)}


def gpu_snapshot() -> dict:
    result = subprocess.run([
        "nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ], check=True, capture_output=True, text=True, timeout=10)
    rows = []
    for line in result.stdout.splitlines():
        name, util, used, total = [field.strip() for field in line.split(",", 3)]
        rows.append({"name": name, "utilization_percent": int(util), "memory_used_mib": int(used),
                     "memory_total_mib": int(total)})
    return {"gpus": rows, "command": "nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total"}


class PairedCocoDataset:
    """RGB/IR extension that leaves DEIM's pinned COCO decode and transforms intact."""

    def __new__(cls, *args, **kwargs):
        import PIL.Image
        from engine.data.dataset.coco_dataset import CocoDetection

        class _PairedCocoDataset(CocoDetection):
            def __init__(self, img_folder, ann_file, transforms, ir_folder):
                super().__init__(img_folder, ann_file, transforms, return_masks=False,
                                 remap_mscoco_category=False)
                self.ir_folder = Path(ir_folder)

            def load_item(self, index):
                image, target = super().load_item(index)
                image_name = self.coco.loadImgs(self.ids[index])[0]["file_name"]
                ir_path = self.ir_folder / image_name
                if not ir_path.is_file():
                    raise FileNotFoundError(ir_path)
                ir = PIL.Image.open(ir_path).convert("RGB")
                if ir.size != image.size:
                    raise ValueError(f"RGB/IR dimensions differ for {image_name}: {image.size} vs {ir.size}")
                target["ir"] = ir
                return image, target

        return _PairedCocoDataset(*args, **kwargs)


def choose_two_samples(dataset) -> list[dict]:
    selected = []
    for index in range(len(dataset)):
        image, target = dataset[index]
        rgb = image.as_subclass(torch.Tensor) if hasattr(image, "as_subclass") else image
        ir_value = target.get("ir")
        if not torch.is_tensor(rgb) or not torch.is_tensor(ir_value):
            raise RuntimeError("The real RGB/IR transform must return two tensors")
        if tuple(rgb.shape) != (3, 1024, 1024) or tuple(ir_value.shape) != (3, 1024, 1024):
            raise RuntimeError(f"Real training sample is not formal 1024 input: RGB={tuple(rgb.shape)} IR={tuple(ir_value.shape)}")
        boxes, labels = target.get("boxes"), target.get("labels")
        if not torch.is_tensor(boxes) or not torch.is_tensor(labels):
            raise RuntimeError("Transformed real target lacks boxes/labels tensors")
        if boxes.ndim != 2 or boxes.shape[-1] != 4 or labels.ndim != 1 or len(boxes) != len(labels):
            raise RuntimeError("Real target tensors are malformed")
        if len(labels) and len(selected) < 2:
            image_name = dataset.coco.loadImgs(dataset.ids[index])[0]["file_name"]
            sample = {
                "index": index, "name": image_name,
                "rgb": rgb.detach().to(dtype=torch.float32).contiguous(),
                "ir": ir_value.as_subclass(torch.Tensor).detach().to(dtype=torch.float32).contiguous()
                if hasattr(ir_value, "as_subclass") else ir_value.detach().to(dtype=torch.float32).contiguous(),
                "target": {key: value for key, value in target.items() if key != "ir"},
                "gt_count": int(len(labels)),
            }
            selected.append(sample)
        if len(selected) == 2:
            break
    if len(selected) != 2 or selected[0]["name"] == selected[1]["name"]:
        raise RuntimeError("Could not obtain two distinct real training examples with ground truth")
    return selected


def grad_report(parameters) -> dict:
    tensors = list(parameters)
    grads = [p.grad.detach() for p in tensors if p.grad is not None]
    finite = all(bool(torch.isfinite(g).all()) for g in grads)
    norms = [float(g.float().norm()) for g in grads]
    return {
        "parameter_count": len(tensors), "parameters_with_grad": len(grads),
        "finite": finite, "nonzero_gradient_tensors": sum(norm > 0 for norm in norms),
        "aggregate_l2_norm": float(sum(norm * norm for norm in norms) ** 0.5),
        "max_tensor_l2_norm": max(norms, default=0.0),
    }


def param_delta(parameter, before) -> dict:
    after = parameter.detach()
    delta = (after.float() - before.float()).abs()
    return {"max_abs": float(delta.max()), "mean_abs": float(delta.mean()),
            "changed_values": int((delta != 0).sum()), "numel": int(delta.numel())}


def state_report(optimizer, parameter) -> dict:
    state = optimizer.state.get(parameter, {})
    result = {}
    for key, value in state.items():
        if torch.is_tensor(value):
            result[key] = {"shape": list(value.shape), "dtype": str(value.dtype),
                           "finite": bool(torch.isfinite(value).all()),
                           "abs_max": float(value.float().abs().max()) if value.numel() else 0.0}
        else:
            result[key] = int(value) if isinstance(value, (int, float)) else str(value)
    return result


def run(args) -> dict:
    global torch
    root = args.root.resolve(strict=True)
    if not sys.platform.startswith("linux") or socket.gethostname() != "luqie-TX-linux":
        raise RuntimeError("RPSB real-detection admission is restricted to Tianxuan Linux")
    if active_r45_train():
        raise RuntimeError("R45 formal training is still active; refusing to initialize CUDA")
    gpu_before = gpu_snapshot()
    if not gpu_before["gpus"] or any(gpu["memory_used_mib"] > 1024 or gpu["utilization_percent"] > 5
                                     for gpu in gpu_before["gpus"]):
        raise RuntimeError(f"GPU is not idle before admission: {gpu_before}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    checkpoint = root / CHECKPOINT_REL
    config_path = root / CONFIG_REL
    complete_path = root / COMPLETE_REL
    source = root / SOURCE_REL
    archive = root / SOURCE_ARCHIVE_REL
    for required in (checkpoint, config_path, complete_path, source / "engine/__init__.py", archive):
        if not required.is_file():
            raise FileNotFoundError(required)
    checkpoint_sha = sha256(checkpoint)
    source_sha = sha256(archive)
    if checkpoint_sha != EXPECTED_CHECKPOINT_SHA256 or source_sha != EXPECTED_SOURCE_ARCHIVE_SHA256:
        raise RuntimeError("Pinned R38 parent checkpoint or DEIMv2 source archive SHA mismatch")
    complete = json.loads(complete_path.read_bytes())
    if complete.get("ema_sha256") != checkpoint_sha or complete.get("epochs") != 100:
        raise RuntimeError("R38 C3 completion receipt does not bind the admitted Final100 checkpoint")
    identity = complete.get("identity", {})
    if identity.get("training_images") != 1400 or identity.get("checkpoint_epoch") != 100:
        raise RuntimeError("R38 Final100 receipt does not bind the Train1400 endpoint")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    git_commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], check=True,
                                capture_output=True, text=True).stdout.strip()
    receipt = {
        "schema": "mmd-rpsb-real-detection-admission-v1", "experiment_id": "rpsb-real1024-two-update",
        "status": "running", "started_unix": time.time(), "host": socket.gethostname(), "git_commit": git_commit,
        "checkpoint": str(CHECKPOINT_REL), "checkpoint_sha256": checkpoint_sha,
        "effective_config": str(CONFIG_REL), "effective_config_sha256": sha256(config_path),
        "source_archive_sha256": source_sha, "device": "cuda", "gpu_before": gpu_before,
        "control": {"real_samples": 2, "optimizer_updates_required": 2, "input_hw": [1024, 1024],
                    "criterion": "configured DEIMCriterion(outputs, targets, epoch=0, step=update_index, global_step=update_index, epoch_step=2)",
                    "optimizer": "configured AdamW; existing groups from frozen C3 config; RPSB IR patch uses the matching pretrained DINO LR group; new bridge tensors use base LR",
                    "amp": bool(json.loads(config_path.read_text()).get("use_amp", False)),
                    "no_checkpoint_write": True, "no_H600_images_or_annotations": True,
                    "no_Test1000_contents": True, "reads_H600_filename_manifest_for_overlap_audit": True},
    }
    (output / "launch.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    from research.rpsb.preflight import (
        install_unused_evaluator_alias,
        normalized,
        verify_and_copy_source,
    )

    staged_source = verify_and_copy_source(root, source, archive, output)
    sys.path.insert(0, str(staged_source.resolve()))
    compatibility = install_unused_evaluator_alias(output)
    import torch
    import torchvision
    from engine.core import YAMLConfig, create
    from engine.data.transforms import Compose
    from research.rpsb.model import RPSBSemanticBridge
    from PIL import Image

    if torchvision.__version__.split("+")[0] == "0.22.1":
        import r12_deim_transforms
        r12_deim_transforms.install()
    elif torchvision.__version__.split("+")[0] != "0.16.2":
        raise RuntimeError(f"Unsupported pinned runtime torchvision {torchvision.__version__}")
    torch.manual_seed(4702)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")

    effective = json.loads(config_path.read_text(encoding="utf-8"))
    cfg = YAMLConfig(str(config_path))
    cfg.yaml_cfg = deepcopy(effective)
    for key in list(cfg.__dict__):
        if not key.startswith("_") and key in effective:
            setattr(cfg, key, deepcopy(effective[key]))
    cfg.tuning = cfg.resume = None
    if cfg.yaml_cfg.get("eval_spatial_size") != [1024, 1024] or int(cfg.yaml_cfg.get("num_classes", -1)) != 12:
        raise RuntimeError("Frozen C3 config is not the formal 1024/12-class contract")
    config = cfg.yaml_cfg
    train_dataset_cfg = deepcopy(config["train_dataloader"]["dataset"])
    img_folder = project_path(train_dataset_cfg["img_folder"], root)
    ir_folder = img_folder.parent / "infrared"
    ann_file = project_path(train_dataset_cfg["ann_file"], root)
    if not img_folder.is_dir() or not ir_folder.is_dir() or not ann_file.is_file():
        raise FileNotFoundError(f"Train RGB/IR/annotation paths unavailable: {img_folder}, {ir_folder}, {ann_file}")
    data_audit = audit_training_annotation(root, ann_file, complete)

    val_transform_cfg = deepcopy(config["val_dataloader"]["dataset"]["transforms"])
    ops = []
    for operation in val_transform_cfg.get("ops", []):
        if operation.get("type") in ("Normalize", "StackIR"):
            continue
        if operation.get("type") == "Resize" and list(operation.get("size", [])) != [1024, 1024]:
            raise RuntimeError("C3 validation preprocessing no longer uses straight 1024 resize")
        ops.append(operation)
    if not any(operation.get("type") == "Resize" for operation in ops):
        raise RuntimeError("C3 validation transform has no 1024 Resize")
    # The validation pipeline leaves boxes as absolute xyxy pixels; the training pipeline ends with ConvertBoxes
    # (cxcywh, normalized), which DEIMCriterion expects. Reuse the frozen training op verbatim, exactly once.
    convert = [op for op in config["train_dataloader"]["dataset"]["transforms"].get("ops", [])
               if op.get("type") == "ConvertBoxes"]
    if len(convert) != 1 or convert[0].get("fmt") != "cxcywh" or convert[0].get("normalize") is not True:
        raise RuntimeError("C3 training transform no longer ends with one normalized cxcywh ConvertBoxes")
    ops.append(deepcopy(convert[0]))
    transform = Compose(ops, policy=None)  # None -> {"name": "default"}; a non-None policy makes upstream read policy["epoch"]
    dataset = PairedCocoDataset(str(img_folder), str(ann_file), transform, str(ir_folder))
    samples = choose_two_samples(dataset)
    for sample in samples:
        if sample["target"]["labels"].numel() == 0:
            raise RuntimeError("Admission sample unexpectedly has no GT")
        if int(sample["target"]["labels"].max()) >= int(config["num_classes"]):
            raise RuntimeError("Dataset category IDs do not match the frozen 12-class detector contract")
        rgb_path, ir_path = img_folder / sample["name"], ir_folder / sample["name"]
        sample["input_sha256"] = {"rgb": sha256(rgb_path), "ir": sha256(ir_path)}

    detector = cfg.model.to(device)
    checkpoint_state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    ema_state = checkpoint_state.get("ema", {}).get("module")
    if not isinstance(ema_state, dict):
        raise RuntimeError("R38 Final100 checkpoint lacks EMA module")
    load = detector.load_state_dict(ema_state, strict=True)
    if load.missing_keys or load.unexpected_keys:
        raise RuntimeError("R38 parent strict load failed")
    mother_sha_before = tensor_digest(detector)
    del checkpoint_state, ema_state

    trunk = detector.backbone.dinov3
    taps = tuple(int(i) for i in cfg.yaml_cfg["DINOv3STAs"]["interaction_indexes"])
    rgb_channels = tuple(int(layer.out_channels) for layer in detector.backbone.convs)
    bridge = RPSBSemanticBridge(
        trunk=trunk, rgb_channels=rgb_channels, strides=(8, 16, 32),
        max_shift_px=80, points=4, interaction_indexes=taps,
    ).to(device)

    class RPSBDetector(torch.nn.Module):
        def __init__(self, parent, bridge_module):
            super().__init__()
            self.detector = parent
            self.bridge = bridge_module
            self.register_buffer("rgb_mean", torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1), persistent=False)
            self.register_buffer("rgb_std", torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1), persistent=False)

        def train(self, mode=True):
            super().train(mode)
            self.bridge.semantic.trunk.eval()
            return self

        def forward(self, rgb, ir, targets):
            rgb_features = self.detector.backbone((rgb - self.rgb_mean) / self.rgb_std)
            fused_features = self.bridge(rgb_features, ir)
            return self.detector.decoder(self.detector.encoder(fused_features), targets)

    model = RPSBDetector(detector, bridge).to(device)
    model.train()
    criterion = cfg.criterion.to(device).train()

    # Reuse the configured mother optimizer groups. The copied IR patch embed
    # gets the config's DINOv3 LR/weight-decay rule; other new bridge tensors
    # use the global configured AdamW LR and weight decay.
    optimizer_cfg = deepcopy(config["optimizer"])
    mother_groups = YAMLConfig.get_optim_params(optimizer_cfg, detector)
    base_lr = float(optimizer_cfg["lr"])
    base_wd = float(optimizer_cfg.get("weight_decay", 0.0))
    probe_name = "backbone.dinov3.patch_embed.proj.weight"
    dino_rule = next((group for group in optimizer_cfg.get("params", [])
                      if re.search(group["params"], probe_name)), None)
    if dino_rule is None:
        raise RuntimeError("Cannot find the frozen C3 optimizer rule for the DINO patch embedding")
    patch_params = list(bridge.semantic.ir_patch_embed.parameters())
    patch_ids = {id(p) for p in patch_params}
    new_bridge_params = [p for p in bridge.parameters() if p.requires_grad and id(p) not in patch_ids]
    parameter_groups = list(mother_groups)
    parameter_groups.append({"params": patch_params,
                             "lr": float(dino_rule.get("lr", base_lr)),
                             "weight_decay": float(dino_rule.get("weight_decay", base_wd))})
    parameter_groups.append({"params": new_bridge_params, "lr": base_lr, "weight_decay": base_wd})
    optimizer = create("optimizer", cfg.global_cfg, params=parameter_groups)
    optimized_ids = [id(p) for group in optimizer.param_groups for p in group["params"]]
    trainable_ids = [id(p) for p in model.parameters() if p.requires_grad]
    if len(optimized_ids) != len(set(optimized_ids)) or set(optimized_ids) != set(trainable_ids):
        raise RuntimeError("Configured optimizer groups do not cover each trainable parameter exactly once")

    if not all(not p.requires_grad for p in trunk.parameters()):
        raise RuntimeError("Shared DINOv3 trunk is not fully frozen")
    if not all(p.requires_grad for p in bridge.semantic.ir_patch_embed.parameters()):
        raise RuntimeError("IR patch embedding is not trainable")

    amp_enabled = bool(config.get("use_amp", False))
    scaler = cfg.scaler if amp_enabled else None
    patch_weight = bridge.semantic.ir_patch_embed.proj.weight
    projection_weight = bridge.fusion[0].proj.weight
    update_records = []
    successful_updates = 0
    attempts = 0
    max_attempts = 12  # AMP overflow retries (GradScaler halves the scale per skipped step); 2 real updates still required
    amp_skipped = []
    torch.cuda.reset_peak_memory_stats(device)

    while successful_updates < 2 and attempts < max_attempts:
        sample = samples[successful_updates % len(samples)]
        rgb = sample["rgb"].unsqueeze(0).to(device, non_blocking=False)
        ir = sample["ir"].unsqueeze(0).to(device, non_blocking=False)
        targets = [{key: value.to(device) if torch.is_tensor(value) else value
                    for key, value in sample["target"].items()}]
        before_projection = projection_weight.detach().clone()
        before_patch = patch_weight.detach().clone()
        optimizer.zero_grad(set_to_none=True)
        started_step = time.perf_counter()
        with torch.autocast(device_type="cuda", enabled=amp_enabled):
            outputs = model(rgb, ir, targets)
        if not isinstance(outputs, dict) or "pred_logits" not in outputs or "pred_boxes" not in outputs:
            raise RuntimeError("Training decoder did not return the expected detector output dictionary")
        with torch.autocast(device_type="cuda", enabled=False):
            loss_dict = criterion(outputs, targets, epoch=0, step=attempts,
                                  global_step=attempts, epoch_step=2)
            total_loss = sum(loss_dict.values())
        if not torch.isfinite(total_loss):
            raise RuntimeError(f"Non-finite true DEIM detection loss at attempt {attempts}")
        if scaler is not None:
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
        else:
            total_loss.backward()

        nonfinite = [name for name, p in model.named_parameters()
                     if p.grad is not None and not torch.isfinite(p.grad).all()]
        if nonfinite:
            # GradScaler's initial scale (65536) routinely overflows fp16 gradients on the first steps; the scaler
            # then skips the step and halves the scale. That is expected AMP behaviour, not a model fault, so record
            # it and retry the same sample. Without a scaler, or after max_attempts, a non-finite gradient is fatal.
            if scaler is None:
                raise RuntimeError(f"Non-finite parameter gradient at attempt {attempts} without AMP")
            scale_before = float(scaler.get_scale())
            step_before = optimizer.state.get(projection_weight, {}).get("step", 0)
            step_before = int(step_before.item()) if torch.is_tensor(step_before) else int(step_before)
            scaler.step(optimizer)  # inf found by unscale_ -> optimizer step is skipped
            scaler.update()
            step_after = optimizer.state.get(projection_weight, {}).get("step", 0)
            step_after = int(step_after.item()) if torch.is_tensor(step_after) else int(step_after)
            if step_after != step_before:
                raise RuntimeError("GradScaler applied an optimizer step despite non-finite gradients")
            by_prefix = {}
            for name in nonfinite:
                key = ".".join(name.split(".")[:3])
                by_prefix[key] = by_prefix.get(key, 0) + 1
            amp_skipped.append({"attempt": attempts, "sample": sample["name"], "scale_before": scale_before,
                                "scale_after": float(scaler.get_scale()), "nonfinite_parameter_tensors": len(nonfinite),
                                "nonfinite_by_prefix": dict(sorted(by_prefix.items())[:30]),
                                "total_loss": float(total_loss.detach())})
            print(f"attempt {attempts}: AMP overflow, step skipped, scale {scale_before} -> {scaler.get_scale()}", flush=True)
            attempts += 1
            optimizer.zero_grad(set_to_none=True)
            continue
        groups = {
            "rpsb_output_projection": grad_report([layer.proj.weight for layer in bridge.fusion] +
                                                   [layer.proj.bias for layer in bridge.fusion]),
            "rpsb_gate_offset_weights": grad_report([p for layer in bridge.fusion
                                                       for p in list(layer.gate.parameters()) + list(layer.offset.parameters()) + list(layer.weight.parameters())]),
            "rpsb_semantic_projection": grad_report(bridge.semantic_projection.parameters()),
            "ir_patch_embed": grad_report(bridge.semantic.ir_patch_embed.parameters()),
            "shared_dinov3_trunk": grad_report(trunk.parameters()),
            "mother_backbone_nontrunk": grad_report(p for name, p in detector.backbone.named_parameters()
                                                      if "dinov3." not in name),
            "mother_encoder": grad_report(detector.encoder.parameters()),
            "mother_decoder": grad_report(detector.decoder.parameters()),
        }
        if groups["shared_dinov3_trunk"]["parameters_with_grad"]:
            raise RuntimeError("Frozen shared DINOv3 trunk unexpectedly received gradients")
        if groups["rpsb_output_projection"]["nonzero_gradient_tensors"] == 0:
            raise RuntimeError("Real DEIM criterion did not reach the zero-initialized RPSB output projection")
        if successful_updates == 0 and groups["ir_patch_embed"]["nonzero_gradient_tensors"]:
            raise RuntimeError("IR patch got a nonzero first-step gradient despite zero projection initialization")
        if successful_updates == 1 and groups["ir_patch_embed"]["nonzero_gradient_tensors"] == 0:
            raise RuntimeError("Real second-step DEIM criterion did not reach the IR patch embedding")

        prior_step = optimizer.state.get(projection_weight, {}).get("step", 0)
        if torch.is_tensor(prior_step):
            prior_step = int(prior_step.item())
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        next_step = optimizer.state.get(projection_weight, {}).get("step", 0)
        if torch.is_tensor(next_step):
            next_step = int(next_step.item())
        succeeded = int(next_step) == int(prior_step) + 1
        if succeeded:
            successful_updates += 1
        else:
            raise RuntimeError("AMP skipped the requested update; stop rather than count an attempt as a step")
        update_records.append({
            "attempt": attempts, "successful_update_index": successful_updates,
            "optimizer_step_counter": int(next_step), "sample": sample["name"],
            "gt_count": sample["gt_count"], "losses": {key: float(value.detach()) for key, value in loss_dict.items()},
            "total_loss": float(total_loss.detach()), "gradients": groups,
            "parameter_deltas": {"rpsb_output_projection_weight": param_delta(projection_weight, before_projection),
                                 "ir_patch_embed_weight": param_delta(patch_weight, before_patch)},
            "optimizer_state": {"rpsb_output_projection": state_report(optimizer, projection_weight),
                                "ir_patch_embed": state_report(optimizer, patch_weight)},
            "seconds": time.perf_counter() - started_step,
            "cuda_allocated_mib": torch.cuda.memory_allocated(device) / (1024 ** 2),
            "cuda_reserved_mib": torch.cuda.memory_reserved(device) / (1024 ** 2),
            "amp_scale": float(scaler.get_scale()) if scaler is not None else None,
        })
        attempts += 1
        optimizer.zero_grad(set_to_none=True)

    if successful_updates < 2:
        raise RuntimeError(f"Only completed {successful_updates} real optimizer updates")
    if tensor_digest(detector) == mother_sha_before:
        raise RuntimeError("The real RPSB optimizer updates did not change the RGB mother state")
    if not all(torch.isfinite(p).all() for p in model.parameters() if p.requires_grad):
        raise RuntimeError("Trainable parameters became non-finite")

    memory_after = torch.cuda.memory_allocated(device)
    reserved_after = torch.cuda.memory_reserved(device)
    receipt.update({
        "status": "complete", "passed": True, "finished_unix": time.time(), "exit_code": 0,
        "amp_overflow_skipped_attempts": amp_skipped,
        "mother_tensor_sha256_before": mother_sha_before, "mother_tensor_changed_by_training": True,
        "optimizer": {"class": type(optimizer).__name__, "parameter_groups": [
            {"parameters": sum(p.numel() for p in group["params"]), "lr": group["lr"],
             "weight_decay": group.get("weight_decay", optimizer.defaults.get("weight_decay"))}
            for group in optimizer.param_groups], "trainable_parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "frozen_shared_dinov3_parameters": sum(p.numel() for p in trunk.parameters())},
        "criterion": {"class": type(criterion).__name__, "called_for_every_attempt": True,
                      "targets_have_real_gt": True, "detection_head_forward_mode": "train; targets passed to decoder for denoising"},
        "data": {"dataset_class": type(dataset).__name__, "training_image_folder": str(img_folder),
                 "infrared_folder": str(ir_folder), "annotation_file": str(ann_file),
                 "annotation_audit": data_audit,
                 "transform_source": "frozen 1024 validation transform operators, Normalize and StackIR removed; RGB normalized in detector wrapper and IR in RPSB bridge",
                 "samples": [{"name": sample["name"], "dataset_index": sample["index"],
                              "ground_truth_count": sample["gt_count"], "input_sha256": sample["input_sha256"]}
                             for sample in samples]},
        "bridge": {"extra_trainable_parameters": sum(p.numel() for p in bridge.parameters() if p.requires_grad),
                   "ir_patch_embed_parameters": sum(p.numel() for p in bridge.semantic.ir_patch_embed.parameters()),
                   "shared_trunk_frozen": all(not p.requires_grad for p in trunk.parameters()),
                   "projection_zero_init": True, "first_step_patch_zero_expected": True,
                   "second_update_patch_nonzero_real_detection_gradient": update_records[1]["gradients"]["ir_patch_embed"]["nonzero_gradient_tensors"] > 0},
        "updates": update_records,
        "resources": {"torch_threads": torch.get_num_threads(), "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                      "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated(device) / (1024 ** 2),
                      "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved(device) / (1024 ** 2),
                      "cuda_allocated_after_mib": memory_after / (1024 ** 2),
                      "cuda_reserved_after_mib": reserved_after / (1024 ** 2),
                      "wall_seconds": time.perf_counter() - started},
        "runtime_compatibility": compatibility,
        "limitations": ["Two update engineering admission only; no long training or AP claim",
                        "R38 C3 mother includes its fixed crop-slot recipe",
                        "H600 filename manifest is read only for split-overlap audit; no H600 image or annotation read",
                        "No Test1000 content is opened",
                        "No checkpoint or formal model source write"],
    })
    (output / "updates.json").write_text(json.dumps(update_records, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "exit_code.txt").write_text("0\n", encoding="ascii")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.threads <= 4:
        raise ValueError("--threads must be in 1..4")
    try:
        result = run(args)
        print(json.dumps({"status": result["status"], "updates": len(result["updates"]),
                          "peak_allocated_mib": result["resources"]["peak_cuda_allocated_mib"],
                          "output": str(args.output)}, allow_nan=False), flush=True)
    except BaseException as exc:
        output = args.output.resolve()
        if output.exists():
            failure = {"status": "failed", "finished_unix": time.time(), "exit_code": 1,
                       "error": repr(exc), "traceback": traceback.format_exc()}
            (output / "failure.json").write_text(json.dumps(failure, indent=2) + "\n", encoding="utf-8")
            (output / "exit_code.txt").write_text("1\n", encoding="ascii")
        raise


if __name__ == "__main__":
    import torch
    main()
