"""Formal RPSB-minimal / RGB-only 60-epoch trainer (1024, batch 2, BF16) on real Train1400 RGB/IR.

Both arms share EVERYTHING except the IR bridge: same R38-C3 Final100 EMA mother, same frozen DINOv3 trunk, same optimizer
groups for the mother, same C3 slot sampler (350 fixed corner crops per epoch, RGB+IR cropped with the same window), same
IR-aware augmentation, same epoch-derived data RNG, same schedule, same budget.

Schedule decision (recorded in the receipt): C3 never used the config's MultiStepLR(500) / LinearWarmup(500); r38_train.schedule_for
replaces them with FlatCosineLRScheduler(total 100 epochs, warmup_iter 2100, flat 50, no-aug 8, per micro-iteration,
iter_per_epoch 700) and the matcher switches at epoch 83. This run is the LAST 60 epochs of that frozen schedule: run epoch e
uses absolute C3 epoch 40+e for LR, augmentation policy [4,50,92], MixUp/CopyBlend windows, crop-slot rotation and matcher epoch.
Nothing is rescaled. A fresh quadratic warmup (2100 iterations) is multiplied on top because the bridge is new.

No H600 evaluation, no best-checkpoint selection, no rollback to any best_stg1.pth: augmentation switches change data only.
A non-finite loss/gradient raises. Resume is exact at epoch boundaries only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import resource
import statistics
import subprocess
import sys
import time
import traceback
import weakref
from copy import deepcopy
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import research.rpsb_detect_admission as base  # noqa: E402  (helpers only)
from research.rpsb_batch2_admission import GpuSampler, stats  # noqa: E402

C3_EPOCHS, C3_OFFSET, ITERS = 100, 40, 700
WARMUP_ITERS = 2100  # C3 warmup_iter, reused as a fresh warmup of this run
DATA_SEED = 20261208
SCHEMA = "mmd-rpsb-formal-train-v1"


def sha256_bytes(*chunks) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c)
    return h.hexdigest()


# --------------------------------------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------------------------------------
def make_recompute_area(torch):
    class RecomputeArea(torch.nn.Module):
        """After ALL geometric augmentation and Sanitize, before ConvertBoxes: area := final PIXEL area of the final boxes.

        Upstream SanitizeBoundingBoxes drops boxes/labels but leaves 'area' (and 'iscrowd') misaligned; CopyBlend then indexes
        area with box indices. Boxes are still XYXY pixels on the 1024 canvas here, so normalized area is never mistaken for pixels.
        """

        def forward(self, *inputs):
            image, target, dataset = inputs if len(inputs) > 1 else inputs[0]
            target = dict(target)
            boxes = target["boxes"]
            fmt = str(getattr(boxes, "format", "XYXY")).upper()
            if "XYXY" not in fmt:
                raise RuntimeError(f"RecomputeArea expects XYXY pixel boxes, got {fmt}")
            b = boxes.as_subclass(torch.Tensor)
            target["area"] = ((b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)).to(torch.float32)
            if "iscrowd" in target and len(target["iscrowd"]) != len(target["labels"]):
                target["iscrowd"] = torch.zeros(len(target["labels"]), dtype=target["iscrowd"].dtype)
            if not (len(target["area"]) == len(b) == len(target["labels"])):
                raise RuntimeError("boxes/labels/area index mismatch after RecomputeArea")
            return image, target, dataset

    return RecomputeArea()


def build_data(root: Path, out: Path, args, epoch_for_policy=None):
    """Returns (loader, dataset, ctx). Imports the staged DEIMv2 source; must run before building the model."""
    import torch
    import torchvision
    from research.rpsb.preflight import install_unused_evaluator_alias, verify_and_copy_source

    complete = json.loads((root / base.COMPLETE_REL).read_bytes())
    if (out / "source").exists():  # resume: the staged copy is a derived artifact of the verified archive; rebuild it
        import shutil
        shutil.rmtree(out / "source")
    staged = verify_and_copy_source(root, root / base.SOURCE_REL, root / base.SOURCE_ARCHIVE_REL, out)
    sys.path.insert(0, str(staged.resolve()))
    install_unused_evaluator_alias(out)
    base.torch = torch
    from engine.data.dataloader import BatchImageCollateFunction
    from engine.data.transforms import Compose
    from r38_data import SlotCollate, SlotDataset, SlotLoader, SlotSampler
    from research.r37_scale.crop import corner_windows, crop_target

    route2 = root / "tools/route2_frozen"
    sys.path.insert(0, str(route2))
    import deimv2_rgbir_model  # noqa: F401  (registers IR-aware Mosaic/PhotometricDistort/StackIR under original names)

    if torchvision.__version__.split("+")[0] == "0.22.1":
        import r12_deim_transforms
        r12_deim_transforms.install()
    from r12_deim_transforms import initialize_worker

    config = json.loads((root / base.CONFIG_REL).read_text(encoding="utf-8"))
    tcfg = deepcopy(config["train_dataloader"])
    ds_cfg = tcfg["dataset"]
    img_folder = base.project_path(ds_cfg["img_folder"], root)
    ir_folder = img_folder.parent / "infrared"
    ann_file = base.project_path(ds_cfg["ann_file"], root)
    audit = base.audit_training_annotation(root, ann_file, complete)

    ops, area_inserted, last_sanitize = [], False, max(i for i, o in enumerate(ds_cfg["transforms"]["ops"]) if o["type"] == "SanitizeBoundingBoxes")
    for i, o in enumerate(ds_cfg["transforms"]["ops"]):
        if o["type"] == "Normalize":
            continue  # RGB is normalised inside the model wrapper, IR inside the bridge
        ops.append(deepcopy(o))
        if i == last_sanitize:
            ops.append(make_recompute_area(torch))
            area_inserted = True
    if not area_inserted:
        raise RuntimeError("Could not place RecomputeArea")
    ops.append({"type": "StackIR"})
    policy = deepcopy(ds_cfg["transforms"]["policy"])
    transform = Compose(ops, policy=policy, mosaic_prob=float(ds_cfg["transforms"].get("mosaic_prob", 0.5)))
    native = base.PairedCocoDataset(str(img_folder), str(ann_file), transform, str(ir_folder))

    by_name = {type(op).__name__: op for op in transform.transforms}
    crop_ops = [by_name[n] for n in ("Resize", "RecomputeArea", "ConvertPILImage", "ConvertBoxes", "StackIR")]
    crop_compose = Compose(ops=crop_ops)

    class RGBIRSlotDataset(SlotDataset):
        def __getitem__(self, token):
            index, corner, epoch = token
            if epoch != self.epoch:
                raise ValueError("Worker received a stale epoch/slot token")
            if corner < 0:
                image, target = self.native[index]
            else:
                image, target = self.native.load_item(index)
                ir = target["ir"]
                window = corner_windows(image.size)[corner]
                image, target = crop_target(image, target, window)
                target["ir"] = ir.crop(window)  # IR uses the SAME window and the same surviving boxes
                if target["ir"].size != image.size:
                    raise RuntimeError("RGB/IR crop size differs")
                image, target, _ = self.crop_transforms(image, target, self.native)
            target["r38_corner"] = torch.tensor(corner)
            target["r38_epoch"] = torch.tensor(epoch)
            return image, target

    collate_cfg = deepcopy(tcfg["collate_fn"])
    collate_cfg.pop("type")
    (out / "augmentation-vis").mkdir(exist_ok=True)
    collate_cfg.update(data_vis=False, vis_save=str(out / "augmentation-vis"))
    native_collate = BatchImageCollateFunction(**collate_cfg)

    class GenLoader(SlotLoader):
        def set_epoch(self, epoch):
            super().set_epoch(epoch)
            self.generator.manual_seed(DATA_SEED + epoch)  # worker seeds depend only on the absolute epoch

    n_total = len(native)
    smoke = int(getattr(args, "smoke_images", 0) or 0)
    order = None if not smoke else list(range(smoke))
    size = n_total if order is None else len(order)
    dataset = RGBIRSlotDataset(native, crop_compose)
    loader = GenLoader(dataset, batch_size=2, sampler=SlotSampler(size, 0, order), collate_fn=SlotCollate(native_collate),
                       num_workers=args.workers, drop_last=False, persistent_workers=False, worker_init_fn=initialize_worker,
                       generator=torch.Generator().manual_seed(DATA_SEED))
    ctx = dict(config=config, audit=audit, policy=policy, collate=collate_cfg, ann_file=ann_file, route2=route2,
               ops=[type(o).__name__ if not isinstance(o, dict) else o["type"] for o in ops], images=n_total, size=size)
    return loader, dataset, ctx


def batch_digest(samples, targets) -> str:
    chunks = [samples.contiguous().numpy().tobytes()]
    for t in targets:
        for k in ("boxes", "labels", "area"):
            chunks.append(t[k].contiguous().numpy().tobytes() if hasattr(t[k], "numpy") else bytes(str(t[k]), "utf8"))
    return sha256_bytes(*chunks)


# --------------------------------------------------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------------------------------------------------
def rebind_trunk(model) -> int:
    """Point the IR branch at the trunk inside the SAME module tree (deepcopy keeps the old weakref -> EMA/clones would
    silently use the original training trunk). The trunk stays registered once, under detector.backbone.dinov3."""
    bridge = getattr(model, "bridge", None)
    if bridge is None:
        return 0
    object.__setattr__(bridge.semantic, "_trunk_ref", weakref.ref(model.detector.backbone.dinov3))
    assert bridge.semantic.trunk is model.detector.backbone.dinov3
    return 1


def make_model(torch, root, cfg, arm, device):
    from engine.core import YAMLConfig
    detector = cfg.model.to(device)
    ck = torch.load(root / base.CHECKPOINT_REL, map_location="cpu", weights_only=False)
    load = detector.load_state_dict(ck["ema"]["module"], strict=True)
    if load.missing_keys or load.unexpected_keys:
        raise RuntimeError("R38 parent strict load failed")
    del ck
    trunk = detector.backbone.dinov3
    config = cfg.yaml_cfg
    taps = tuple(int(i) for i in config["DINOv3STAs"]["interaction_indexes"])
    rgb_channels = tuple(int(layer.out_channels) for layer in detector.backbone.convs)
    bridge = None
    if arm == "rpsb":
        from research.rpsb.model import RPSBSemanticBridge
        bridge = RPSBSemanticBridge(trunk=trunk, rgb_channels=rgb_channels, strides=(8, 16, 32), max_shift_px=80,
                                    points=4, interaction_indexes=taps).to(device)
    else:
        trunk.requires_grad_(False)  # identical frozen range for the RGB-only arm
        trunk.eval()
    mean = torch.tensor(base.IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(base.IMAGENET_STD, device=device).view(1, 3, 1, 1)

    class ArmDetector(torch.nn.Module):
        def __init__(self, parent, bridge_module):
            super().__init__()
            self.detector, self.bridge = parent, bridge_module
            self.register_buffer("rgb_mean", mean.clone(), persistent=False)
            self.register_buffer("rgb_std", std.clone(), persistent=False)
            self.ir_mode = "real"  # inference ablations: real | off | zero_keepmask | shuffle_keepmask

        def train(self, mode=True):
            super().train(mode)
            self.detector.backbone.dinov3.eval()  # frozen shared trunk is always in inference mode
            return self

        def rgb_features(self, rgb):
            return self.detector.backbone((rgb - self.rgb_mean) / self.rgb_std)

        def forward(self, rgb, ir, targets=None, ir_other=None):
            """ir_mode (inference ablations only; training always uses 'real'):
            real: normal.  off: whole bridge disabled (RGB features only).  zero_keepmask: IR content zeroed but the validity
            mask is still taken from the REAL IR (isolates the mask/bias contribution).  shuffle_keepmask: IR content replaced by
            `ir_other` (another image's IR; batch>=2 falls back to roll) while the mask still comes from the REAL IR."""
            feats = self.rgb_features(rgb)
            if self.bridge is not None and self.ir_mode != "off":
                valid = None
                if self.ir_mode != "real":
                    valid = (ir.mean(1, keepdim=True) > 8 / 255).to(ir.dtype)  # mask always from the REAL IR
                    if self.ir_mode == "zero_keepmask":
                        ir = torch.zeros_like(ir)
                    elif ir_other is not None:
                        ir = ir_other
                    else:
                        ir = ir.roll(1, 0)
                feats = self.bridge(feats, ir, valid) if valid is not None else self.bridge(feats, ir)
            return self.detector.decoder(self.detector.encoder(feats), targets)

    model = ArmDetector(detector, bridge).to(device)
    rebind_trunk(model)
    return model, detector, bridge, trunk


def load_ema_model(torch, root, cfg, arm, device, path):
    """Independent EMA/eval model: fresh detector+bridge, strict-load the EMA state, rebind the IR branch to ITS OWN trunk."""
    model, detector, bridge, trunk = make_model(torch, root, cfg, arm, device)
    st = torch.load(path, map_location="cpu", weights_only=False)
    res = model.load_state_dict(st["ema"]["module"], strict=True)
    if res.missing_keys or res.unexpected_keys:
        raise RuntimeError("EMA strict load failed")
    rebind_trunk(model)
    model.eval()
    return model, st


def build_groups(torch, YAMLConfig, optimizer_cfg, detector, bridge):
    mother = YAMLConfig.get_optim_params(optimizer_cfg, detector)
    base_lr, base_wd = float(optimizer_cfg["lr"]), float(optimizer_cfg.get("weight_decay", 0.0))
    groups = list(mother)
    patch_info = []
    if bridge is not None:
        rules = optimizer_cfg["params"]
        patch_ids, by_rule = set(), {}
        for name, p in bridge.semantic.ir_patch_embed.named_parameters():
            probe = "backbone.dinov3.patch_embed." + name  # weight and bias are matched SEPARATELY against the mother rules
            idx = next((i for i, g in enumerate(rules) if re.search(g["params"], probe)), None)
            if idx is None:
                raise RuntimeError(f"No mother optimizer rule for {probe}")
            by_rule.setdefault(idx, []).append((name, p))
            patch_ids.add(id(p))
        for idx, items in sorted(by_rule.items()):
            lr = float(rules[idx].get("lr", base_lr))
            wd = float(rules[idx].get("weight_decay", base_wd))
            groups.append({"params": [p for _, p in items], "lr": lr, "weight_decay": wd})
            patch_info.append({"rule_index": idx, "params": [n for n, _ in items], "lr": lr, "weight_decay": wd})
        others = [p for p in bridge.parameters() if p.requires_grad and id(p) not in patch_ids]
        groups.append({"params": others, "lr": base_lr, "weight_decay": base_wd})
    return groups, patch_info


def capture_rng(torch):
    import numpy as np
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all()}


def restore_rng(torch, state):
    import numpy as np
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def save_atomic(torch, obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


# --------------------------------------------------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------------------------------------------------
def run(args) -> dict:
    root = args.root.resolve(strict=True)
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Tianxuan Linux only")
    out = args.run.resolve()
    last_path = out / "last.pt"
    resuming = last_path.exists()
    if resuming and not args.resume:
        raise RuntimeError(f"{last_path} exists; pass --resume (never overwrite a run)")
    if args.resume and not resuming:
        raise RuntimeError("--resume without last.pt")
    out.mkdir(parents=True, exist_ok=True)
    gpu0 = base.gpu_snapshot()
    if any(g["memory_used_mib"] > 1024 for g in gpu0["gpus"]):
        raise RuntimeError(f"GPU is not idle: {gpu0}")
    if base.sha256(root / base.CHECKPOINT_REL) != base.EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError("Pinned R38 checkpoint SHA mismatch")

    import torch
    loader, dataset, dctx = build_data(root, out, args)
    from engine.core import YAMLConfig, create
    from engine.optim.lr_scheduler import flat_cosine_schedule

    torch.manual_seed(4702)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 unsupported")

    config = dctx["config"]
    cfg = YAMLConfig(str(root / base.CONFIG_REL))
    cfg.yaml_cfg = deepcopy(config)
    for key in list(cfg.__dict__):
        if not key.startswith("_") and key in config:
            setattr(cfg, key, deepcopy(config[key]))
    cfg.tuning = cfg.resume = None
    model, detector, bridge, trunk = make_model(torch, root, cfg, args.arm, device)
    mother_before, trunk_before = base.tensor_digest(detector), base.tensor_digest(trunk)
    criterion = cfg.criterion.to(device).train()
    groups, patch_info = build_groups(torch, YAMLConfig, deepcopy(config["optimizer"]), detector, bridge)
    optimizer = create("optimizer", cfg.global_cfg, params=groups)
    ids = [id(p) for g in optimizer.param_groups for p in g["params"]]
    if len(ids) != len(set(ids)) or set(ids) != {id(p) for p in model.parameters() if p.requires_grad}:
        raise RuntimeError("Optimizer groups do not cover each trainable parameter exactly once")
    if any(p.requires_grad for p in trunk.parameters()):
        raise RuntimeError("Shared DINOv3 trunk is not frozen")
    for g in optimizer.param_groups:
        g.setdefault("initial_lr", g["lr"])
    base_lrs = [g["initial_lr"] for g in optimizer.param_groups]
    min_lrs = [b * float(config["lr_gamma"]) for b in base_lrs]
    lr_func = partial(flat_cosine_schedule, C3_EPOCHS * ITERS, int(config["warmup_iter"]),
                      int(config["flat_epoch"]) * ITERS, int(config["no_aug_epoch"]) * ITERS)
    if int(config["warmup_iter"]) != WARMUP_ITERS:
        raise RuntimeError("C3 warmup_iter changed")
    matcher_epoch = int(config["DEIMCriterion"]["matcher"]["matcher_change_epoch"])
    ema = create("ema", cfg.global_cfg, model=model)
    rebind_trunk(ema.module)
    if args.arm == "rpsb":
        assert ema.module.bridge.semantic.trunk is ema.module.detector.backbone.dinov3
        assert ema.module.bridge.semantic.trunk is not trunk
    clip = float(config.get("clip_max_norm", 0.1))
    patch_params = list(bridge.semantic.ir_patch_embed.parameters()) if bridge is not None else []
    proj_params = ([l.proj.weight for l in bridge.fusion] + [l.proj.bias for l in bridge.fusion]) if bridge is not None else []
    spe = len(loader)  # updates per epoch (700 formal)

    src_files = ["research/rpsb_train.py", "research/rpsb/model.py", "research/rpsb_detect_admission.py",
                 "research/rpsb_batch2_admission.py", "r38_data.py", "research/r37_scale/crop.py", "r12_deim_transforms.py"]
    identity = dict(schema=SCHEMA, arm=args.arm, epochs=args.epochs, offset=C3_OFFSET, iters_per_epoch=spe, seed=DATA_SEED,
                    accumulate=1, batch=2, precision="bf16", smoke_images=int(args.smoke_images or 0),
                    sources={n: base.sha256(root / n) for n in src_files},
                    route2={n: base.sha256(dctx["route2"] / n) for n in ("deimv2_rgbir_model.py", "dfine_rgbir.py")},
                    checkpoint_sha256=base.EXPECTED_CHECKPOINT_SHA256)

    next_epoch, run_iter = 0, 0
    if resuming:
        st = torch.load(last_path, map_location="cpu", weights_only=False)
        if st["identity"] != identity:
            raise RuntimeError("Checkpoint identity differs from this run's code/args: " + json.dumps(
                {k: (st["identity"].get(k), identity[k]) for k in identity if st["identity"].get(k) != identity[k]})[:600])
        model.load_state_dict(st["model"], strict=True)
        ema.module.load_state_dict(st["ema"]["module"], strict=True)
        ema.updates = int(st["ema"]["updates"])
        optimizer.load_state_dict(st["optimizer"])
        restore_rng(torch, st["rng"])
        next_epoch, run_iter = int(st["next_epoch"]), int(st["run_iter"])
        rebind_trunk(model)
        rebind_trunk(ema.module)  # load_state_dict never touches the weakref, but be explicit
        loaded = dict(model=base.tensor_digest(model), ema=base.tensor_digest(ema.module))
        if loaded != st["digests"]:
            raise RuntimeError("Restored state digest differs from the saved digest")
        (out / "resume.jsonl").open("a").write(json.dumps(dict(next_epoch=next_epoch, run_iter=run_iter, ema_updates=ema.updates,
                                                               digests=loaded, time=time.time())) + "\n")
        del st
    else:
        (out / "identity.json").write_text(json.dumps(identity, indent=2))
        (out / "recipe.json").write_text(json.dumps(dict(
            arm=args.arm, schedule="last 60 epochs of the frozen C3 FlatCosine schedule (abs epoch 40..99); fresh quadratic warmup 2100 iterations",
            c3_flat_cosine=dict(total_epochs=C3_EPOCHS, iters_per_epoch=ITERS, warmup_iter=WARMUP_ITERS, flat_epochs=int(config["flat_epoch"]),
                                no_aug_epochs=int(config["no_aug_epoch"]), lr_gamma=float(config["lr_gamma"])),
            unused_config_entries={"lr_scheduler": config.get("lr_scheduler"), "lr_warmup_scheduler": config.get("lr_warmup_scheduler")},
            matcher_change_epoch_absolute=matcher_epoch, matcher_change_run_epoch=matcher_epoch - C3_OFFSET,
            policy=dctx["policy"], collate=dctx["collate"], ops=dctx["ops"], ema=config["ema"], clip_max_norm=clip,
            optimizer_groups=[dict(n=sum(p.numel() for p in g["params"]), lr=g["lr"], weight_decay=g.get("weight_decay")) for g in optimizer.param_groups],
            ir_patch_groups=patch_info, crop="C3 SlotSampler: 350 corner crops (0.625) per epoch; RGB+IR same window; shared by both arms",
            area="recomputed from final pixel boxes after Sanitize", best_reload="none; no validation in the loop",
            updates_per_epoch=spe, accumulate=1, c3_accumulate_for_reference=8), indent=2, default=str))

    lr_trace = []
    sampler = GpuSampler()
    log = out / "updates.jsonl"
    started = time.time()
    steps_done = 0
    for e in range(next_epoch, args.epochs):
        if (out / "stop.requested").exists() or (args.stop_after is not None and e >= args.stop_after):
            sampler.close()
            return {"status": "paused", "next_epoch": e}
        abs_e = C3_OFFSET + e
        loader.set_epoch(abs_e)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        model.train()
        t_epoch = time.time()
        times, losses, gnorms, first_digest, lr0 = [], [], [], None, None
        for i, (samples, targets) in enumerate(loader):
            if first_digest is None:
                first_digest = batch_digest(samples, targets)
            t0 = time.perf_counter()
            it_abs = abs_e * ITERS + i
            warm = min(1.0, (run_iter + 1) / WARMUP_ITERS) ** 2
            for g, b, m in zip(optimizer.param_groups, base_lrs, min_lrs):
                g["lr"] = lr_func(it_abs, b, m) * warm
            lr0 = lr0 or [g["lr"] for g in optimizer.param_groups]
            rgb, ir = samples[:, :3].to(device), samples[:, 3:].to(device)
            targets = [{k: v.to(device) if torch.is_tensor(v) else v for k, v in t.items()} for t in targets]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = model(rgb, ir, targets)

            def to_float(x):
                if torch.is_tensor(x):
                    return x.float() if x.is_floating_point() else x
                if isinstance(x, dict):
                    return {k: to_float(v) for k, v in x.items()}
                if isinstance(x, (list, tuple)):
                    return type(x)(to_float(v) for v in x)
                return x
            outputs = to_float(outputs)
            with torch.autocast(device_type="cuda", enabled=False):
                loss_dict = criterion(outputs, targets, epoch=abs_e, step=i, global_step=run_iter, epoch_step=spe)
                loss = sum(loss_dict.values())
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at run_iter {run_iter} (epoch {e}, batch {i}); BF16 steps are never skipped")
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip))
            if not math.isfinite(gn):
                raise RuntimeError(f"Non-finite gradient norm at run_iter {run_iter}; BF16 steps are never skipped")
            if any(p.grad is not None for p in trunk.parameters()):
                raise RuntimeError("Frozen shared DINOv3 trunk received gradients")
            patch_nz = sum(1 for p in patch_params if p.grad is not None and float(p.grad.abs().sum()) > 0)
            proj_nz = sum(1 for p in proj_params if p.grad is not None and float(p.grad.abs().sum()) > 0)
            if bridge is not None:
                if run_iter == 0 and (proj_nz == 0 or patch_nz != 0):
                    raise RuntimeError(f"First update must reach the zero-initialised projection and not the IR patch: {proj_nz}/{patch_nz}")
                if 3 <= run_iter < 40 and patch_nz == 0:
                    raise RuntimeError(f"IR patch embedding received no gradient at run_iter {run_iter}")
            optimizer.step()
            ema.update(model)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            times.append(dt), losses.append(float(loss.detach())), gnorms.append(gn)
            rec = dict(e=e, i=i, it=run_iter, s=round(dt, 4), loss=round(losses[-1], 5), gn=round(gn, 4), patch_nz=patch_nz, proj_nz=proj_nz)
            with log.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            run_iter += 1
            steps_done += 1
        if i + 1 != spe:
            raise RuntimeError(f"Epoch produced {i + 1} batches, expected {spe}")
        lr_trace.append(lr0)
        digests = dict(model=base.tensor_digest(model), ema=base.tensor_digest(ema.module))
        info = dict(epoch=e + 1, abs_epoch=abs_e, updates=spe, run_iter=run_iter, ema_updates=ema.updates,
                    first_batch_sha256=first_digest, lr_first=lr0, lr_last=[g["lr"] for g in optimizer.param_groups],
                    matcher_new_cost=abs_e >= matcher_epoch, loss=stats(losses), grad_norm=stats(gnorms), update_seconds=stats(times),
                    seconds=time.time() - t_epoch, peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2 ** 20,
                    peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2 ** 20, gpu=sampler.summary(t_epoch, time.time()),
                    digests=digests)
        (out / f"epoch-{e + 1:03}.json").write_text(json.dumps(info, indent=1, allow_nan=False))
        state = dict(identity=identity, next_epoch=e + 1, run_iter=run_iter, model=model.state_dict(),
                     ema=dict(module=ema.module.state_dict(), updates=ema.updates), optimizer=optimizer.state_dict(),
                     rng=capture_rng(torch), digests=digests, epoch_info=info)
        save_atomic(torch, state, last_path)
        if (e + 1) % args.keep_every == 0:
            save_atomic(torch, dict(ema=dict(module=ema.module.state_dict(), updates=ema.updates), epoch=e + 1, arm=args.arm),
                        out / f"ema-epoch{e + 1:03}.pth")
        del state
        remaining = (args.epochs - e - 1) * (time.time() - t_epoch)
        (out / "progress.json").write_text(json.dumps(dict(epoch=e + 1, of=args.epochs, eta_hours=remaining / 3600, last_epoch_seconds=time.time() - t_epoch)))
        print(json.dumps(dict(epoch=e + 1, loss=info["loss"]["mean"], sec=round(info["seconds"], 1), peakR=round(info["peak_reserved_mib"]))), flush=True)
    sampler.close()

    if base.tensor_digest(trunk) != trunk_before:
        raise RuntimeError("Frozen shared DINOv3 trunk changed")
    if base.tensor_digest(detector) == mother_before:
        raise RuntimeError("Training did not change the RGB mother")
    final = dict(arm=args.arm, last_epoch=args.epochs - 1, ema=dict(module=ema.module.state_dict(), updates=ema.updates), identity=identity)
    save_atomic(torch, final, out / "final-ema.pth")
    complete = dict(status="complete", exit_code=0, arm=args.arm, epochs=args.epochs, run_iter=run_iter, ema_updates=ema.updates,
                    final_ema_sha256=base.sha256(out / "final-ema.pth"), identity=identity, seconds=time.time() - started,
                    peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    (out / "complete.json").write_text(json.dumps(complete, indent=2))
    return complete


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--arm", choices=("rpsb", "rgb"), required=True)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-after", type=int, default=None, help="pause (exit 75) at this epoch boundary")
    p.add_argument("--smoke-images", type=int, default=0, help="use only the first N images per epoch (multiple of 8)")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--keep-every", type=int, default=10)
    args = p.parse_args()
    try:
        r = run(args)
        print(json.dumps({k: r[k] for k in r if k in ("status", "next_epoch", "epochs", "ema_updates")}), flush=True)
        sys.exit(75 if r["status"] == "paused" else 0)
    except SystemExit:
        raise
    except BaseException as exc:
        out = args.run.resolve()
        if out.exists():
            oom = type(exc).__name__ == "OutOfMemoryError"
            (out / "failure.json").write_text(json.dumps(dict(status="failed", oom=oom, error=repr(exc)[:2000], traceback=traceback.format_exc()), indent=2))
        raise


if __name__ == "__main__":
    main()
