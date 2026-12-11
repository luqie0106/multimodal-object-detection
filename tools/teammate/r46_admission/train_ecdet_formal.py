#!/usr/bin/env python3
"""Train the fixed R46 RGB recipe with the pinned EdgeCrafter update loop."""
from __future__ import annotations

import argparse
import hashlib
from itertools import islice
import json
import math
import os
from pathlib import Path
import random
import sys
from time import perf_counter

from probe_ecdet_update import INPUT_HW, TRAIN_ANN, UPSTREAM_COMMIT, VAL_ANN, data_contract


SEED = 46
EPOCHS = 50
BATCH_SIZE = 2
STEPS = 700
WARMUP = 2000
FLAT_EPOCH = 24
STOP_AUG = 48
CHECKPOINT_INTERVAL = 10
STATE_KEYS = {"model", "ema", "optimizer", "scaler", "last_epoch"}


class CheckedBatches:
    """Validate the input batches while preserving the upstream schedule length."""

    def __init__(self, loader, limit=None):
        self.loader = loader
        self.limit = limit
        self.seen = 0

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        for images, targets in islice(self.loader, self.limit):
            if tuple(images.shape) != (BATCH_SIZE, 3, *INPUT_HW) or len(targets) != BATCH_SIZE:
                raise ValueError(f"Expected RGB1024 batch 2, got {tuple(images.shape)}")
            self.seen += 1
            yield images, targets


def seed_epoch(torch, epoch):
    import numpy as np

    seed = SEED + epoch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def write_json(path, record):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_contract(cfg, source):
    data = data_contract(cfg, source)
    raw = cfg.yaml_cfg
    train = raw["train_dataloader"]
    transforms = train["dataset"]["transforms"]
    optimizer = raw["optimizer"]
    if (
        raw["epochs"] != EPOCHS or raw["warmup_iter"] != WARMUP
        or raw["flat_epoch"] != FLAT_EPOCH or raw["lr_gamma"] != 0.5
        or raw["checkpoint_freq"] != CHECKPOINT_INTERVAL or raw["lrsheduler"] != "flatcosine"
        or raw["eval_spatial_size"] != list(INPUT_HW) or not raw["use_amp"] or not raw["use_ema"]
        or train["total_batch_size"] != BATCH_SIZE or train["collate_fn"]["mixup_prob"] != 0
        or transforms["mosaic_epoch"] != FLAT_EPOCH or transforms["stop_epoch"] != STOP_AUG
        or optimizer["type"] != "AdamW" or optimizer["lr"] != 0.0005
        or optimizer["weight_decay"] != 0.000125
    ):
        raise ValueError("Effective YAML differs from the approved R46 recipe.")
    # Fresh output paths are allowed when resuming the same frozen recipe.
    settings = {key: value for key, value in raw.items() if key not in {"output_dir", "device"}}
    config_hash = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    return {
        "upstream_commit": UPSTREAM_COMMIT,
        "effective_config_sha256": config_hash,
        "train_annotations_sha256": file_sha256(TRAIN_ANN),
        "h600_annotations_sha256": file_sha256(VAL_ANN),
        "seed": SEED,
        "epochs": EPOCHS,
        "steps_per_epoch": STEPS,
        "data": data,
    }


def save_epoch(torch, solver, output, contract, mode, epoch):
    solver.last_epoch = epoch
    state = solver.state_dict()
    if not STATE_KEYS <= state.keys():
        raise RuntimeError("Checkpoint lacks required solver state.")
    state["r46_run"] = {"mode": mode, "recipe": contract}
    pending = output / "last.pth.tmp"
    latest = output / "last.pth"
    with pending.open("xb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(latest)
    if epoch + 1 == EPOCHS:
        os.link(latest, output / "final.pth")
    elif (epoch + 1) % CHECKPOINT_INTERVAL == 0:
        os.link(latest, output / f"epoch{epoch + 1:03d}.pth")
    return latest


def restore(torch, solver, path, contract):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("r46_run") != {"mode": "formal", "recipe": contract} or not STATE_KEYS <= state.keys():
        raise ValueError("Resume requires an earlier checkpoint from the same formal recipe.")
    if not 0 <= state["last_epoch"] < EPOCHS - 1:
        raise ValueError("Resume checkpoint must be an incomplete formal epoch boundary.")
    solver.load_state_dict(state)


def checked_schedule(solver, scheduler_class):
    base_lrs = solver.optimizer_base_lrs
    if sorted(base_lrs) != [2.5e-6, 2.5e-6, 5e-4, 5e-4]:
        raise ValueError(f"Unexpected configured optimizer LRs {base_lrs}")
    transforms = solver.train_dataloader.dataset._transforms
    if (transforms.mosaic_epoch, transforms.stop_epoch) != (FLAT_EPOCH, STOP_AUG):
        raise ValueError("Live loader augmentation boundaries differ from the approved recipe.")
    scheduler = scheduler_class(
        solver.optimizer, lr_gamma=0.5, iter_per_epoch=STEPS, total_epochs=EPOCHS,
        warmup_iter=WARMUP, flat_epochs=FLAT_EPOCH, no_aug_epochs=EPOCHS - STOP_AUG,
        base_lrs=base_lrs,
    )
    reference = max(base_lrs)
    positions = (0, WARMUP // 2, WARMUP, FLAT_EPOCH * STEPS,
                 (FLAT_EPOCH + STOP_AUG) * STEPS // 2, STOP_AUG * STEPS, EPOCHS * STEPS - 1)
    values = [scheduler.lr_func(step, reference, reference * 0.5) for step in positions]
    expected = [0.0, reference * 0.25, reference, reference, reference * 0.75,
                reference * 0.5, reference * 0.5]
    if not all(math.isclose(actual, want) for actual, want in zip(values, expected, strict=True)):
        raise RuntimeError(f"Unexpected warmup, flat, cosine or weak-augmentation LR: {values}")
    return scheduler, dict(zip(positions, values, strict=True))


def run_epoch(torch, train_one_epoch, solver, scheduler, epoch, limit=None):
    seed_epoch(torch, epoch)
    loader = solver.train_dataloader
    loader.set_epoch(epoch)
    if hasattr(loader.sampler, "set_epoch"):
        loader.sampler.set_epoch(epoch)
    data = CheckedBatches(loader, limit)
    successful = 0

    def count_step(optimizer, _args, _kwargs):
        nonlocal successful
        successful += 1
        if successful == 1:
            print(f"optimizer_step epoch={epoch + 1} lr={optimizer.param_groups[0]['lr']:.9g}", flush=True)

    hook = solver.optimizer.register_step_post_hook(count_step)
    scale_before = solver.scaler.get_scale()
    torch.cuda.reset_peak_memory_stats(solver.device)
    started = perf_counter()
    try:
        stats = train_one_epoch(
            True, scheduler, solver.model, solver.criterion, data, solver.optimizer,
            solver.device, epoch, max_norm=solver.cfg.clip_max_norm,
            print_freq=solver.cfg.print_freq, ema=solver.ema, scaler=solver.scaler,
            writer=solver.writer,
        )
    finally:
        hook.remove()
    torch.cuda.synchronize(solver.device)
    elapsed = perf_counter() - started
    if data.seen != (STEPS if limit is None else limit) or successful == 0:
        raise RuntimeError(f"Epoch {epoch + 1} produced {data.seen} batches and {successful} optimizer steps.")
    return {
        "epoch": epoch + 1, "augmentation": "weak" if epoch >= STOP_AUG else "regular",
        "batches": data.seen, "optimizer_steps": successful, "scaler_skips": data.seen - successful,
        "scaler_before": scale_before, "scaler_after": solver.scaler.get_scale(),
        "ema_updates": solver.ema.updates, "lr_by_group": [g["lr"] for g in solver.optimizer.param_groups],
        "seconds": elapsed, "images_per_second": data.seen * BATCH_SIZE / elapsed,
        "allocated_bytes": torch.cuda.max_memory_allocated(solver.device),
        "reserved_bytes": torch.cuda.max_memory_reserved(solver.device), "metrics": stats,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--resume", type=Path)
    args = parser.parse_args()
    source, config, output = (path.resolve() for path in (args.source_root, args.config, args.output_dir))
    args_resume = args.resume.resolve() if args.resume else None
    sys.path.insert(0, str(source))
    os.chdir(output)

    import torch
    from engine.core import YAMLConfig
    from engine.optim.lr_scheduler import FlatCosineLRScheduler
    from engine.solver import TASKS
    from engine.solver.ec_engine import train_one_epoch

    run_mode = "preflight" if args.preflight else "formal"
    cfg = YAMLConfig(str(config), device="cuda", output_dir=str(output), resume=None, tuning=None)
    contract = build_contract(cfg, source)
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
        raise RuntimeError("The approved ECDet-X recipe requires the SM75 CUDA server.")
    seed_epoch(torch, 0)
    solver = TASKS[cfg.yaml_cfg["task"]](cfg)
    solver.train()
    loader = solver.train_dataloader
    if len(loader.dataset) != 1400 or len(loader) != STEPS or loader.batch_size != BATCH_SIZE:
        raise RuntimeError("Effective Train1400 loader is not 700 batches of 2.")
    if solver.scaler is None or not solver.scaler.is_enabled() or solver.ema is None:
        raise RuntimeError("Expected enabled FP16 GradScaler and EMA.")
    if torch.get_autocast_dtype("cuda") != torch.float16:
        raise RuntimeError("CUDA autocast dtype differs from FP16.")
    scheduler, points = checked_schedule(solver, FlatCosineLRScheduler)
    if args_resume:
        restore(torch, solver, args_resume, contract)
    first = solver.last_epoch + 1
    if not 0 <= first < EPOCHS:
        raise RuntimeError(f"Invalid starting epoch {first}")
    write_json(output / "run.json", {
        "status": "running", "mode": run_mode, "device": torch.cuda.get_device_name(),
        "torch": torch.__version__, "initialization": "random", "recipe": contract,
        "resume": str(args_resume) if args_resume else None, "first_epoch": first + 1,
        "lr_reference_by_step": points,
    })

    epochs = (0, EPOCHS - 1) if args.preflight else range(first, EPOCHS)
    with (output / "epochs.jsonl").open("x", encoding="utf-8") as journal:
        for epoch in epochs:
            if args.preflight and epoch:
                scheduler.step(epoch * STEPS - 1, solver.optimizer)
            stats = run_epoch(torch, train_one_epoch, solver, scheduler, epoch,
                              limit=12 if args.preflight else None)
            latest = save_epoch(torch, solver, output, contract, run_mode, epoch)
            journal.write(json.dumps(stats, allow_nan=False) + "\n")
            journal.flush()
            print(json.dumps({"epoch_complete": stats}, allow_nan=False), flush=True)

    final = output / "final.pth"
    if not final.samefile(latest):
        raise RuntimeError("Final checkpoint does not match the completed last epoch.")
    if args.preflight:
        saved = torch.load(final, map_location="cpu", weights_only=True)
        if saved["last_epoch"] != EPOCHS - 1 or not STATE_KEYS <= saved.keys():
            raise RuntimeError("Bounded preflight could not restore the fixed final checkpoint metadata.")
    write_json(output / "complete.json", {
        "status": "passed" if args.preflight else "complete",
        "mode": run_mode, "last_epoch_zero_based": EPOCHS - 1, "checkpoint": final.name,
        "checkpoint_size_bytes": final.stat().st_size, "checkpoint_sha256": file_sha256(final),
    })


if __name__ == "__main__":
    main()
