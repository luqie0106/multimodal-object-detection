#!/usr/bin/env python3
"""Single-GPU ECDet-X optimizer admission probe using the pinned upstream code.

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
import sys
import time
import traceback
import json as json_module
from pathlib import Path
from typing import Any


UPSTREAM_COMMIT = "d8752b75c9beaecfcdd0e5cd207bae3b6946ae23"
TRAIN_IMAGES = Path("/root/autodl-tmp/mmd/datasets/Train2000/visible")
TRAIN_ANN = Path("/root/autodl-tmp/dfine_work/coco/train.json")
VAL_ANN = Path("/root/autodl-tmp/dfine_work/coco/val.json")
TRAIN_MANIFEST = Path("/root/autodl-tmp/mmd/.e02-split/multimodal_train_70.txt")
VAL_MANIFEST = Path("/root/autodl-tmp/mmd/.e02-split/multimodal_val_30.txt")
TRAIN_MANIFEST_SHA256 = "096e357be43225c1edbc58f7c416571bcbf6f1308baa623392261af446b602e9"
VAL_MANIFEST_SHA256 = "eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa"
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


def update_once(solver, batch, epoch: int, step: int) -> dict[str, Any]:
    import torch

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
    for target in targets:
        labels = target.get("labels")
        if labels is None or (labels.numel() and ((labels < 0).any() or (labels >= 12).any())):
            raise ValueError("observed targets violate contiguous MMD class IDs 0..11")
    metas = dict(epoch=epoch, step=step, global_step=epoch * len(solver.train_dataloader) + step,
                 epoch_step=len(solver.train_dataloader))
    step_calls = {"count": 0}
    def post_step(_optimizer, _args, _kwargs):
        step_calls["count"] += 1
    step_hook = optimizer.register_step_post_hook(post_step)
    ema_before = None
    if ema is not None:
        ema_params = dict(ema.module.named_parameters())
    optimizer.zero_grad(set_to_none=True)

    try:
        if scaler is not None:
            with torch.autocast(device_type=device.type, cache_enabled=True):
                outputs = model(samples, targets=targets)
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
            selected = grad_candidates[0] if grad_candidates else None
            before = selected[2].detach().float().clone() if selected else None
            selected_name = selected[1] if selected else None
            if ema is not None and selected_name in ema_params:
                ema_before = ema_params[selected_name].detach().float().clone()
            max_norm = float(getattr(solver.cfg, "clip_max_norm", 0.0) or 0.0)
            if max_norm > 0:
                clipped = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
                grad_norm = float(clipped.item())
            # GradScaler skips optimizer.step for non-finite gradients.
            scaler.step(optimizer)
            scaler.update()
            scale_after = float(scaler.get_scale())
            optimizer_stepped = step_calls["count"] > 0
        else:
            outputs = model(samples, targets=targets)
            loss_dict = criterion(outputs, targets, **metas)
            loss = sum(loss_dict.values())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss: {loss.item()}")
            loss.backward()
            grad_norm, grad_finite, grad_nonzero_tensors, grad_candidates = gradient_evidence(model)
            selected = grad_candidates[0] if grad_candidates else None
            before = selected[2].detach().float().clone() if selected else None
            selected_name = selected[1] if selected else None
            if ema is not None and selected_name in ema_params:
                ema_before = ema_params[selected_name].detach().float().clone()
            max_norm = float(getattr(solver.cfg, "clip_max_norm", 0.0) or 0.0)
            if max_norm > 0:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm).item())
            optimizer.step()
            scale_before = scale_after = None
            optimizer_stepped = step_calls["count"] > 0
    finally:
        step_hook.remove()

    optimizer.zero_grad(set_to_none=True)
    if ema is not None:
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
    ema_delta = float((ema_after - ema_before).abs().max().item()) if ema_before is not None else None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return {
        "epoch": epoch, "step": step, "loss": float(loss.detach().float().item()),
        "loss_components": {k: float(v.detach().float().item()) for k, v in loss_dict.items()},
        "grad_norm_l2": grad_norm, "grad_finite": grad_finite,
        "grad_nonzero_tensor_count": grad_nonzero_tensors, "gradient_probe_parameter": selected_name,
        "optimizer_step_executed": optimizer_stepped,
        "parameter_max_abs_delta": param_delta, "ema_updates": int(ema.updates) if ema is not None else None,
        "ema_max_abs_delta": ema_delta, "scaler": ({"scale_before": scale_before,
            "scale_after": scale_after, "enabled": bool(scaler.is_enabled())} if scaler is not None else None),
        "lr_by_group": [float(g["lr"]) for g in solver.optimizer.param_groups],
        "samples": int(samples.shape[0]), "input_shape": list(samples.shape),
    }


def data_contract(cfg, source_root: Path) -> dict[str, Any]:
    """Enforce the fixed MMD RGB split and prohibit all pretrained weights."""
    raw = cfg.yaml_cfg
    adapter = raw.get("ViTAdapter", {})
    train_ds = raw["train_dataloader"]["dataset"]
    val_ds = raw["val_dataloader"]["dataset"]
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
        raise ValueError("effective config must use 12 classes with remap_mscoco_category=False")
    if adapter.get("skip_load_backbone") is not True or adapter.get("weights_path") is not None:
        raise ValueError("require ViTAdapter.skip_load_backbone=True and weights_path=null")

    def annotation_contract(path, expected_images):
        payload = json_module.loads(path.read_text(encoding="utf-8"))
        categories = sorted(payload.get("categories", []), key=lambda row: row["id"])
        ids = [int(row["id"]) for row in categories]
        if len(payload.get("images", [])) != expected_images:
            raise ValueError(f"{path}: expected {expected_images} annotated images, got {len(payload.get('images', []))}")
        if ids != list(range(N_CLASSES)):
            raise ValueError(f"{path}: expected contiguous category IDs 0..11, got {ids}")
        names = [str(row["file_name"]) for row in payload.get("images", [])]
        if len(set(names)) != expected_images:
            raise ValueError(f"{path}: duplicate file_name values in image annotations")
        for name in names:
            candidate = (TRAIN_IMAGES / name).resolve()
            if TRAIN_IMAGES.resolve() not in candidate.parents or not candidate.is_file():
                raise FileNotFoundError(f"annotation image escapes or is missing from fixed RGB source: {name}")
        return categories, set(names)
    train_categories, train_names = annotation_contract(TRAIN_ANN, 1400)
    val_categories, val_names = annotation_contract(VAL_ANN, 600)
    manifest_names = {}
    manifest_hashes = {}
    for name, path, expected_hash in (
            ("train", TRAIN_MANIFEST, TRAIN_MANIFEST_SHA256),
            ("val", VAL_MANIFEST, VAL_MANIFEST_SHA256)):
        raw_manifest = path.read_bytes()
        digest = hashlib.sha256(raw_manifest).hexdigest()
        if digest != expected_hash:
            raise ValueError(f"fixed {name} split manifest SHA256 changed: {digest}")
        entries = [Path(line.strip().replace("\\", "/")).name
                   for line in raw_manifest.decode("utf-8").splitlines() if line.strip()]
        if len(entries) != len(set(entries)):
            raise ValueError(f"fixed {name} split manifest contains duplicate files")
        manifest_names[name] = set(entries)
        manifest_hashes[name] = digest
    if train_names != manifest_names["train"] or val_names != manifest_names["val"]:
        raise ValueError("COCO annotations do not exactly match fixed Train1400/H600 manifests")
    if train_categories != val_categories:
        raise ValueError("Train and H600 category definitions differ")
    overlap = train_names & val_names
    if overlap:
        raise ValueError(f"Train1400 and H600 image lists overlap ({len(overlap)} files)")
    return {"train_img_folder": str(TRAIN_IMAGES), "train_ann_file": str(TRAIN_ANN),
            "train_annotations": 1400, "val_img_folder": str(TRAIN_IMAGES),
            "val_ann_file": str(VAL_ANN), "val_annotations": 600,
        "categories": train_categories, "train_unique_images": len(train_names),
        "val_unique_images": len(val_names), "train_val_overlap": 0,
            "train_manifest_sha256": manifest_hashes["train"],
            "val_manifest_sha256": manifest_hashes["val"],
        "num_classes": 12, "remap_mscoco_category": False,
            "skip_load_backbone": True, "weights_path": None,
            "source_root": str(source_root), "external_initialization": "disabled"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, help="Pinned EdgeCrafter ecdetseg checkout")
    parser.add_argument("--config", required=True, help="Train1400/H600 ECDet-X YAML")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", required=True, type=int)
    parser.add_argument("--mode", choices=("step", "epoch", "resume"), required=True)
    parser.add_argument("--checkpoint", help="Official solver checkpoint; required for resume mode")
    parser.add_argument("--steps", type=int, default=3,
                        help="Real batch attempts for step mode, or the resume cap (1..12)")
    args = parser.parse_args()

    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / f"probe_{args.mode}_b{args.batch_size}.json"
    report: dict[str, Any] = {"status": "failed", "upstream_commit": UPSTREAM_COMMIT,
        "mode": args.mode, "batch_size": args.batch_size, "config": str(Path(args.config).resolve()),
        "output_dir": str(output), "started_at_unix": time.time(), "updates": []}
    try:
        source = Path(args.source_root).resolve()
        if not (source / "engine" / "core" / "yaml_config.py").is_file():
            raise FileNotFoundError(f"source-root is not ecdetseg: {source}")
        sys.path.insert(0, str(source))
        os.chdir(source)
        import torch
        from engine.core import YAMLConfig
        from engine.solver import TASKS
        config_path = Path(args.config).resolve()
        if not config_path.is_file():
            raise FileNotFoundError(config_path)
        if args.batch_size not in (1, 2):
            raise ValueError("--batch-size is limited to 1 or 2 for the admission protocol")
        if not 1 <= args.steps <= 12:
            raise ValueError("--steps is limited to 1..12")

        # Keep upstream defaults but change only the per-rank train batch and
        # output path. The YAML data roots/transforms remain authoritative.
        cfg = YAMLConfig(str(config_path), device="cuda", output_dir=str(output),
                         resume=(str(Path(args.checkpoint).resolve()) if args.mode == "resume" and args.checkpoint else None),
                         tuning=None)
        if args.mode == "resume" and not args.checkpoint:
            raise ValueError("--checkpoint is required with --mode resume")
        if args.mode != "resume" and args.checkpoint:
            raise ValueError("--checkpoint is valid only with --mode resume")
        contract = data_contract(cfg, source)
        if int(cfg.yaml_cfg.get("epochs", 0)) != 1:
            raise ValueError("admission config must declare exactly one training epoch")
        cfg.yaml_cfg["train_dataloader"]["batch_size"] = args.batch_size
        cfg.yaml_cfg["train_dataloader"].pop("total_batch_size", None)
        cfg.yaml_cfg["train_dataloader"]["num_workers"] = min(int(cfg.yaml_cfg["train_dataloader"].get("num_workers", 2)), 4)
        # YAMLConfig resolves and creates DataLoader lazily; ensure previous cache is empty.
        cfg._train_dataloader = None
        cfg.train_batch_size = args.batch_size
        solver = TASKS[cfg.yaml_cfg["task"]](cfg)
        solver.train()  # official setup: model/criterion/optimizer/EMA/scaler/load_resume_state
        if args.mode == "resume":
            saved = torch.load(Path(args.checkpoint).resolve(), map_location="cpu", weights_only=True)
            required_keys = {"model", "optimizer"}
            if solver.ema is not None:
                required_keys.add("ema")
            if solver.scaler is not None:
                required_keys.add("scaler")
            if not required_keys.issubset(saved):
                raise ValueError(f"resume checkpoint missing official solver state keys: {sorted(required_keys - set(saved))}")
            restored = {"model": compare_nested_state(saved.get("model", {}), model_state(solver.model), torch)}
            if solver.ema is not None and "ema" in saved:
                restored["ema"] = compare_nested_state(saved["ema"], solver.ema.state_dict(), torch)
            if "optimizer" in saved:
                restored["optimizer"] = compare_nested_state(saved["optimizer"], solver.optimizer.state_dict(), torch)
            if solver.scaler is not None and "scaler" in saved:
                restored["scaler"] = compare_nested_state(saved["scaler"], solver.scaler.state_dict(), torch)
            if solver.lr_warmup_scheduler is not None and "lr_warmup_scheduler" in saved:
                restored["lr_warmup_scheduler"] = compare_nested_state(
                    saved["lr_warmup_scheduler"], solver.lr_warmup_scheduler.state_dict(), torch)
            restored["last_epoch"] = {"saved": saved.get("last_epoch"),
                                       "restored": solver.last_epoch,
                                       "exact": saved.get("last_epoch") == solver.last_epoch}
            report["resume_restore_comparison"] = restored
            print("resume_restore_comparison=" + json.dumps(restored, sort_keys=True), flush=True)
            if not restored["model"]["exact"] or any(not check["exact"] for k, check in restored.items() if k != "model"):
                raise RuntimeError(f"official resume restored state differs from checkpoint: {restored}")
        # Same iteration-scheduler construction used by ECSolver.fit().
        solver.self_lr_scheduler = False
        if solver.cfg.lrsheduler is not None:
            from engine.optim.lr_scheduler import FlatCosineLRScheduler
            stop_aug_epoch = solver.train_dataloader.dataset._transforms.stop_epoch
            no_aug_epochs = solver.cfg.epochs - stop_aug_epoch
            flat_epochs = (solver.train_dataloader.dataset._transforms.mosaic_epoch
                           if solver.cfg.flat_epoch is None else solver.cfg.flat_epoch)
            iter_per_epoch = len(solver.train_dataloader)
            warmup_iter = min(solver.cfg.warmup_iter, 3 * iter_per_epoch)
            solver.lr_scheduler = FlatCosineLRScheduler(
                solver.optimizer, solver.cfg.lr_gamma, iter_per_epoch,
                total_epochs=solver.cfg.epochs, warmup_iter=warmup_iter,
                flat_epochs=flat_epochs, no_aug_epochs=no_aug_epochs,
                base_lrs=solver.optimizer_base_lrs)
            solver.self_lr_scheduler = True
        train_size = len(solver.train_dataloader.dataset)
        val_size = len(solver.val_dataloader.dataset)
        if train_size != 1400 or val_size != 600:
            raise ValueError(f"effective dataset sizes must be Train1400/H600, got {train_size}/{val_size}")
        schedule_evidence = None
        if solver.self_lr_scheduler:
            total_iter = len(solver.train_dataloader) * int(solver.cfg.epochs)
            warmup_iter = min(int(solver.cfg.warmup_iter), 3 * len(solver.train_dataloader))
            flat_iter = int(flat_epochs * len(solver.train_dataloader))
            no_aug_iter = int(no_aug_epochs * len(solver.train_dataloader))
            schedule_evidence = {"scheduler": "FlatCosineLRScheduler (upstream ECSolver.fit formula)",
                "epochs": int(solver.cfg.epochs), "iterations_per_epoch": len(solver.train_dataloader),
                "total_iter": total_iter, "warmup_iter": warmup_iter,
                "flat_epochs": int(flat_epochs), "flat_iter": flat_iter,
                "no_aug_epochs": int(no_aug_epochs), "no_aug_iter": no_aug_iter,
                "warmup_covers_epoch": bool(warmup_iter >= total_iter),
                "flat_covers_epoch": bool(flat_iter >= total_iter),
                "cosine_branch_reachable": bool(max(warmup_iter, flat_iter) + 1 < total_iter - no_aug_iter),
                "mosaic_epoch": int(solver.train_dataloader.dataset._transforms.mosaic_epoch),
                "stop_epoch": int(solver.train_dataloader.dataset._transforms.stop_epoch),
                "one_epoch_safe": bool(no_aug_epochs == 0 and flat_epochs >= 1
                                        and solver.train_dataloader.dataset._transforms.stop_epoch == 1
                                        and solver.cfg.epochs == 1)}
            if not schedule_evidence["one_epoch_safe"]:
                raise ValueError(f"one-epoch FlatCosine parameters are unsafe: {schedule_evidence}")
        report.update({"data_contract": contract, "device": str(solver.device),
            "train_dataset_size": train_size,
            "loader_batch_size": solver.train_dataloader.batch_size,
            "val_dataset_size": val_size,
            "val_batch_size": solver.val_dataloader.batch_size,
            "ema_enabled": solver.ema is not None, "amp_enabled": solver.scaler is not None,
            "parameters_trainable": sum(p.numel() for p in solver.model.parameters() if p.requires_grad),
            "resume_checkpoint": args.checkpoint, "lr_schedule_contract": schedule_evidence})
        if solver.device.type != "cuda":
            raise RuntimeError(f"probe requires CUDA; got {solver.device}")
        if solver.train_dataloader.batch_size != args.batch_size:
            raise RuntimeError(f"requested batch {args.batch_size}, built loader batch {solver.train_dataloader.batch_size}")

        encoder = solver.model.encoder
        grid_hw = [[1024 // stride] * 2 for stride in encoder.feat_strides]
        report["training_geometry"] = {"expected_feature_hw": grid_hw}

        def record_encoder_input(_module, inputs):
            observed = [list(feat.shape[-2:]) for feat in inputs[0]]
            if observed != grid_hw:
                raise ValueError(f"1024 feature grids differ: {observed} versus {grid_hw}")
            report["training_geometry"]["observed_feature_hw"] = observed

        def record_encoder_position(_module, _inputs, keywords):
            positional = keywords["pos_embed"]
            level = encoder.use_encoder_idx[0]
            tokens = math.prod(grid_hw[level])
            if positional.shape[1] != tokens:
                raise ValueError(f"1024 HybridEncoder expected {tokens} positional tokens")
            report["training_geometry"]["hybrid_encoder_position_shape"] = list(positional.shape)

        encoder.register_forward_pre_hook(record_encoder_input)
        encoder.encoder[0].register_forward_pre_hook(record_encoder_position, with_kwargs=True)

        # Snapshot state for a measured real update, including confirmation that
        # the requested step changed at least one trainable parameter.
        epoch = max(solver.last_epoch + 1, 0)
        solver.train_dataloader.set_epoch(epoch)
        sampler = getattr(solver.train_dataloader, "sampler", None)
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        loader_iter = iter(solver.train_dataloader)
        n = len(solver.train_dataloader) if args.mode == "epoch" else args.steps
        if args.mode == "epoch" and n != 1400 // args.batch_size:
            raise ValueError(f"full epoch must have {1400 // args.batch_size} complete batches, loader has {n}")
        torch.cuda.reset_peak_memory_stats(solver.device)
        start = time.perf_counter()
        for idx in range(n):
            batch = next(loader_iter)
            step_report = update_once(solver, batch, epoch, idx)
            report["updates"].append(step_report)
            print(json.dumps(json_value({"update": len(report["updates"]), **step_report}), ensure_ascii=False,
                             allow_nan=False), flush=True)
            if (args.mode == "resume" and step_report["optimizer_step_executed"]
                    and step_report["grad_finite"] and step_report["parameter_max_abs_delta"] > 0):
                break
        if args.mode == "epoch" and not solver.self_lr_scheduler:
            if solver.lr_warmup_scheduler is None or solver.lr_warmup_scheduler.finished():
                solver.lr_scheduler.step()
        torch.cuda.synchronize(solver.device)
        elapsed = time.perf_counter() - start
        report["elapsed_seconds"] = elapsed
        report["throughput_images_per_second"] = sum(x["samples"] for x in report["updates"]) / max(elapsed, 1e-9)
        report["cuda_peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated(solver.device))
        report["cuda_peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved(solver.device))
        report["final_lr_by_group"] = [float(g["lr"]) for g in solver.optimizer.param_groups]
        successful_steps = sum(bool(x["optimizer_step_executed"]) for x in report["updates"])
        report["optimizer_step_count"] = successful_steps
        report["optimizer_skip_count"] = len(report["updates"]) - successful_steps
        report["optimizer_skip_rate"] = report["optimizer_skip_count"] / max(1, len(report["updates"]))
        report["epoch_complete"] = args.mode == "epoch" and len(report["updates"]) == len(solver.train_dataloader)
        report["finite_nonzero_grad_count"] = sum(bool(x["grad_finite"] and x["grad_nonzero_tensor_count"] > 0)
                                                    for x in report["updates"])
        report["parameter_change_count"] = sum(bool(x["optimizer_step_executed"] and
                                                      x["parameter_max_abs_delta"] > 0)
                                                for x in report["updates"])
        if report["finite_nonzero_grad_count"] < 1:
            raise RuntimeError("no finite nonzero gradient was observed")
        if successful_steps < 1:
            raise RuntimeError("GradScaler skipped every optimizer update")
        if report["parameter_change_count"] < 1:
            raise RuntimeError("no actual optimizer step changed a gradient-bearing parameter")
        if args.mode == "epoch":
            solver.last_epoch = max(solver.last_epoch, 0)
        report["last_epoch"] = solver.last_epoch
        # The container deliberately matches BaseSolver.state_dict() so the
        # official load_resume_state() can restore model/EMA/optimizer/scaler.
        if args.mode == "epoch":
            checkpoint_path = output / "admission_last.pth"
            torch.save(solver.state_dict(), checkpoint_path)
            report["checkpoint"] = str(checkpoint_path)
            report["checkpoint_keys"] = sorted(solver.state_dict().keys())
        report["status"] = "passed"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        print(report["traceback"], file=sys.stderr, flush=True)
    finally:
        report["finished_at_unix"] = time.time()
        report["duration_seconds"] = report["finished_at_unix"] - report["started_at_unix"]
        report_path.write_text(json.dumps(json_value(report), indent=2, ensure_ascii=False,
                                          allow_nan=False), encoding="utf-8")
        print(f"report={report_path}", flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
