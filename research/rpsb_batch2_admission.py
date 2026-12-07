"""RPSB-minimal 1024 batch-N BF16 admission on real Train1400 RGB/IR with the formal C3 augmentation pipeline.

Engineering admission only (no checkpoint written, no H600 image/annotation, no Test1000). Inherits the batch-1
admission (research/rpsb_detect_admission.py): same R38-C3 Final100 EMA mother, same RPSB bridge, same optimizer groups.
New here: BF16 autocast without GradScaler, batch size from --batch (default 2), IR-aware formal augmentation
(Mosaic / MixUp / CopyBlend / IoUCrop from tools/route2_frozen), a dense-object phase, continuous real optimizer updates
with EMA and the configured warmup/MultiStep schedulers, and GPU telemetry. A non-finite step is skipped and never
counted as a real update.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import resource
import statistics
import subprocess
import sys
import threading
import time
import traceback
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import research.rpsb_detect_admission as base  # noqa: E402  (helpers only; torch is injected below)


class GpuSampler:
    """nvidia-smi sampled every 500 ms in a background process."""

    def __init__(self):
        self.rows = []
        self.proc = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw,clocks.sm,temperature.gpu",
             "--format=csv,noheader,nounits", "-lms", "500"], stdout=subprocess.PIPE, text=True)
        threading.Thread(target=self._read, daemon=True).start()

    @staticmethod
    def _num(value):
        try:
            return float(value)
        except ValueError:
            return float("nan")

    def _read(self):
        for line in self.proc.stdout:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 5:
                self.rows.append((time.time(), *[self._num(p) for p in parts]))

    def summary(self, t0, t1):
        sel = [r for r in self.rows if t0 <= r[0] <= t1]
        if not sel:
            return {"samples": 0}

        def agg(i):
            vals = [r[i] for r in sel if not math.isnan(r[i])]
            return {"mean": statistics.fmean(vals), "max": max(vals)} if vals else None
        return {"samples": len(sel), "util_percent": agg(1), "memory_used_mib": agg(2), "power_w": agg(3),
                "sm_clock_mhz": agg(4), "temperature_c": agg(5)}

    def close(self):
        self.proc.terminate()


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q * (len(values) - 1))))]


def stats(values):
    return {"n": len(values), "mean": statistics.fmean(values), "median": statistics.median(values),
            "p95": pct(values, .95), "max": max(values), "min": min(values)} if values else None


def run(args) -> dict:
    root = args.root.resolve(strict=True)
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Tianxuan Linux only")
    gpu0 = base.gpu_snapshot()
    if not gpu0["gpus"] or any(g["memory_used_mib"] > 1024 for g in gpu0["gpus"]):  # idle desktop shows ~12% util; memory is the real signal
        raise RuntimeError(f"GPU is not idle before admission: {gpu0}")

    checkpoint, config_path = root / base.CHECKPOINT_REL, root / base.CONFIG_REL
    complete_path, source = root / base.COMPLETE_REL, root / base.SOURCE_REL
    archive = root / base.SOURCE_ARCHIVE_REL
    if base.sha256(checkpoint) != base.EXPECTED_CHECKPOINT_SHA256 or base.sha256(archive) != base.EXPECTED_SOURCE_ARCHIVE_SHA256:
        raise RuntimeError("Pinned R38 checkpoint or DEIMv2 source archive SHA mismatch")
    complete = json.loads(complete_path.read_bytes())
    if complete.get("ema_sha256") != base.EXPECTED_CHECKPOINT_SHA256 or complete.get("epochs") != 100:
        raise RuntimeError("R38 C3 completion receipt does not bind the Final100 checkpoint")

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.time()

    from research.rpsb.preflight import install_unused_evaluator_alias, verify_and_copy_source
    staged = verify_and_copy_source(root, source, archive, out)
    sys.path.insert(0, str(staged.resolve()))
    install_unused_evaluator_alias(out)
    import torch
    import torchvision
    base.torch = torch
    from engine.core import YAMLConfig, create
    from engine.data.dataloader import BatchImageCollateFunction
    from engine.data.transforms import Compose
    from research.rpsb.model import RPSBSemanticBridge

    # IR-aware Mosaic / PhotometricDistort / StackIR registered under the original names (tools/route2_frozen).
    route2 = root / "tools/route2_frozen"
    sys.path.insert(0, str(route2))
    import deimv2_rgbir_model  # noqa: F401,E402

    if torchvision.__version__.split("+")[0] == "0.22.1":
        import r12_deim_transforms
        r12_deim_transforms.install()
    torch.manual_seed(4702)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is not supported on this GPU/driver")

    effective = json.loads(config_path.read_text(encoding="utf-8"))
    cfg = YAMLConfig(str(config_path))
    cfg.yaml_cfg = deepcopy(effective)
    for key in list(cfg.__dict__):
        if not key.startswith("_") and key in effective:
            setattr(cfg, key, deepcopy(effective[key]))
    cfg.tuning = cfg.resume = None
    config = cfg.yaml_cfg
    if config.get("eval_spatial_size") != [1024, 1024] or int(config.get("num_classes", -1)) != 12:
        raise RuntimeError("Frozen C3 config is not the formal 1024/12-class contract")

    # ---- data: formal ops (Normalize removed, StackIR appended), policy and collate from the frozen config
    tcfg = deepcopy(config["train_dataloader"])
    ds_cfg = tcfg["dataset"]
    img_folder = base.project_path(ds_cfg["img_folder"], root)
    ir_folder = img_folder.parent / "infrared"
    ann_file = base.project_path(ds_cfg["ann_file"], root)
    audit = base.audit_training_annotation(root, ann_file, complete)
    ops = [deepcopy(o) for o in ds_cfg["transforms"]["ops"] if o["type"] != "Normalize"]
    ops.append({"type": "StackIR"})
    policy = deepcopy(ds_cfg["transforms"]["policy"])
    transform = Compose(ops, policy=policy, mosaic_prob=float(ds_cfg["transforms"].get("mosaic_prob", 0.5)))
    dataset = base.PairedCocoDataset(str(img_folder), str(ann_file), transform, str(ir_folder))
    collate_cfg = deepcopy(tcfg["collate_fn"])
    collate_cfg.pop("type")
    (out / "augmentation-vis").mkdir()
    collate_cfg.update(data_vis=False, vis_save=str(out / "augmentation-vis"))
    collate = BatchImageCollateFunction(**collate_cfg)

    def make_loader(indices=None, epoch=10):
        dataset.set_epoch(epoch)
        collate.set_epoch(epoch)
        kw = dict(batch_size=args.batch, num_workers=args.workers, drop_last=True, collate_fn=collate, persistent_workers=False)
        if indices is None:
            return torch.utils.data.DataLoader(dataset, shuffle=True, **kw)
        return torch.utils.data.DataLoader(dataset, sampler=torch.utils.data.SubsetRandomSampler(indices), **kw)

    coco = json.loads(ann_file.read_text(encoding="utf-8"))
    counts = {}
    for a in coco["annotations"]:
        counts[a["image_id"]] = counts.get(a["image_id"], 0) + 1
    order = sorted(range(len(dataset.ids)), key=lambda i: -counts.get(dataset.ids[i], 0))
    dense = order[:max(args.batch * 8, int(len(order) * args.dense_fraction))]
    density = {"images": len(order), "mean_gt": statistics.fmean(counts.get(i, 0) for i in dataset.ids),
               "max_gt": counts.get(dataset.ids[order[0]], 0), "dense_subset": len(dense),
               "dense_min_gt": counts.get(dataset.ids[dense[-1]], 0)}

    # ---- model: R38-C3 mother + RPSB bridge, identical to the batch-1 admission
    detector = cfg.model.to(device)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    load = detector.load_state_dict(ck["ema"]["module"], strict=True)
    if load.missing_keys or load.unexpected_keys:
        raise RuntimeError("R38 parent strict load failed")
    del ck
    mother_before = base.tensor_digest(detector)
    trunk = detector.backbone.dinov3
    trunk_before = base.tensor_digest(trunk)
    taps = tuple(int(i) for i in config["DINOv3STAs"]["interaction_indexes"])
    rgb_channels = tuple(int(layer.out_channels) for layer in detector.backbone.convs)
    bridge = RPSBSemanticBridge(trunk=trunk, rgb_channels=rgb_channels, strides=(8, 16, 32), max_shift_px=80,
                                points=4, interaction_indexes=taps).to(device)

    class RPSBDetector(torch.nn.Module):
        def __init__(self, parent, bridge_module):
            super().__init__()
            self.detector, self.bridge = parent, bridge_module
            self.register_buffer("rgb_mean", torch.tensor(base.IMAGENET_MEAN, device=device).view(1, 3, 1, 1), persistent=False)
            self.register_buffer("rgb_std", torch.tensor(base.IMAGENET_STD, device=device).view(1, 3, 1, 1), persistent=False)

        def train(self, mode=True):
            super().train(mode)
            self.bridge.semantic.trunk.eval()
            return self

        def rgb_features(self, rgb):
            return self.detector.backbone((rgb - self.rgb_mean) / self.rgb_std)

        def forward(self, rgb, ir, targets):
            fused = self.bridge(self.rgb_features(rgb), ir)
            return self.detector.decoder(self.detector.encoder(fused), targets)

    model = RPSBDetector(detector, bridge).to(device)
    criterion = cfg.criterion.to(device).train()

    optimizer_cfg = deepcopy(config["optimizer"])
    mother_groups = YAMLConfig.get_optim_params(optimizer_cfg, detector)
    base_lr, base_wd = float(optimizer_cfg["lr"]), float(optimizer_cfg.get("weight_decay", 0.0))
    import re
    rule = next(g for g in optimizer_cfg["params"] if re.search(g["params"], "backbone.dinov3.patch_embed.proj.weight"))
    patch_params = list(bridge.semantic.ir_patch_embed.parameters())
    patch_ids = {id(p) for p in patch_params}
    new_params = [p for p in bridge.parameters() if p.requires_grad and id(p) not in patch_ids]
    groups = list(mother_groups) + [
        {"params": patch_params, "lr": float(rule.get("lr", base_lr)), "weight_decay": float(rule.get("weight_decay", base_wd))},
        {"params": new_params, "lr": base_lr, "weight_decay": base_wd}]
    optimizer = create("optimizer", cfg.global_cfg, params=groups)
    opt_ids = [id(p) for g in optimizer.param_groups for p in g["params"]]
    if len(opt_ids) != len(set(opt_ids)) or set(opt_ids) != {id(p) for p in model.parameters() if p.requires_grad}:
        raise RuntimeError("Optimizer groups do not cover each trainable parameter exactly once")
    if any(p.requires_grad for p in trunk.parameters()):
        raise RuntimeError("Shared DINOv3 trunk is not fully frozen")
    lr_scheduler = create("lr_scheduler", cfg.global_cfg, optimizer=optimizer)
    warmup = create("lr_warmup_scheduler", cfg.global_cfg, lr_scheduler=lr_scheduler)
    ema = create("ema", cfg.global_cfg, model=model)
    # decoder anchors legitimately hold +inf for invalid cells, so buffers are compared by non-finite COUNT, parameters by value
    ema_init = {k: v.detach().clone() for k, v in ema.module.named_parameters()}
    ema_buf_nonfinite0 = {k: int((~torch.isfinite(v)).sum()) for k, v in ema.module.named_buffers() if v.dtype.is_floating_point}
    clip = float(config.get("clip_max_norm", 0.1))
    proj_w = bridge.fusion[0].proj.weight
    patch_w = bridge.semantic.ir_patch_embed.proj.weight
    sampler = GpuSampler()

    def to_float(x):
        if torch.is_tensor(x):
            return x.float() if x.is_floating_point() else x
        if isinstance(x, dict):
            return {k: to_float(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return type(x)(to_float(v) for v in x)
        return x

    def gnorm(params):
        sq, nz = 0.0, 0
        for p in params:
            if p.grad is not None:
                n = float(p.grad.detach().float().norm())
                sq += n * n
                nz += n > 0
        return math.sqrt(sq), nz

    # zero-initialised bridge must reproduce RGB features exactly (fp32, eval) before any update
    first_loader = make_loader()
    samples, _ = next(iter(first_loader))
    model.eval()
    with torch.no_grad():
        feats = model.rgb_features(samples[:, :3].to(device))
        fused = model.bridge(feats, samples[:, 3:].to(device))
        zero_init_max_diff = max(float((f - g).abs().max()) for f, g in zip(feats, fused))
    model.train()
    if zero_init_max_diff != 0.0:
        raise RuntimeError(f"Zero-initialised bridge changed RGB features: {zero_init_max_diff}")
    del first_loader, samples, feats, fused

    updates_path = out / "updates.jsonl"
    updates_path.write_text("")
    phases_out, total_done, skipped_total = [], 0, 0
    epoch_steps = len(dataset) // args.batch
    for spec in args.phases.split(","):
        name, count = spec.split(":")
        count = int(count)
        loader = make_loader(dense if name == "dense" else None, epoch=args.epoch)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        phase_t0, times, losses, gnorms, gts, skipped = time.time(), [], [], [], [], 0
        done, it = 0, iter(loader)
        while done < count:
            t0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            gt_now, loss_value, parts = 0, 0.0, {}
            for _ in range(args.accumulate):
                try:
                    samples, targets = next(it)
                except StopIteration:
                    it = iter(loader)
                    samples, targets = next(it)
                rgb, ir = samples[:, :3].to(device), samples[:, 3:].to(device)
                targets = [{k: v.to(device) if torch.is_tensor(v) else v for k, v in t.items()} for t in targets]
                gt_now += sum(len(t["labels"]) for t in targets)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    outputs = model(rgb, ir, targets)
                outputs = to_float(outputs)
                with torch.autocast(device_type="cuda", enabled=False):
                    loss_dict = criterion(outputs, targets, epoch=args.epoch, step=total_done,
                                          global_step=total_done, epoch_step=epoch_steps)
                    loss = sum(loss_dict.values())
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite detection loss at update {total_done + 1}")
                (loss / args.accumulate).backward()
                loss_value += float(loss.detach()) / args.accumulate
                parts = {k: float(v.detach()) for k, v in loss_dict.items()}
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip))
            if not math.isfinite(gn):
                skipped += 1
                skipped_total += 1
                optimizer.zero_grad(set_to_none=True)
                if skipped > 5:
                    raise RuntimeError("More than 5 non-finite BF16 steps in one phase")
                continue
            proj_g, proj_nz = gnorm([layer.proj.weight for layer in bridge.fusion] + [layer.proj.bias for layer in bridge.fusion])
            patch_g, patch_nz = gnorm(patch_params)
            sem_g, sem_nz = gnorm(bridge.semantic_projection.parameters())
            trunk_g, trunk_nz = gnorm(trunk.parameters())
            if any(p.grad is not None for p in trunk.parameters()):
                raise RuntimeError("Frozen shared DINOv3 trunk received gradients")
            before_proj, before_patch = proj_w.detach().clone(), patch_w.detach().clone()
            optimizer.step()
            ema.update(model)
            warmup.step()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            done += 1
            total_done += 1
            if total_done == 1 and (proj_nz == 0 or patch_nz != 0):
                raise RuntimeError(f"First real update must reach projection and not the IR patch: {proj_nz}/{patch_nz}")
            if total_done >= 2 and (patch_nz == 0 or not math.isfinite(patch_g)):
                raise RuntimeError(f"IR patch embedding got no finite gradient at update {total_done}")
            times.append(dt)
            losses.append(loss_value)
            gnorms.append(gn)
            gts.append(gt_now)
            rec = {"phase": name, "update": total_done, "seconds": dt, "images_per_s": args.batch * args.accumulate / dt,
                   "loss": loss_value, "grad_norm": gn, "gt_in_batch": gt_now, "lr": [g["lr"] for g in optimizer.param_groups[-3:]],
                   "proj_grad_norm": proj_g, "proj_nonzero": proj_nz, "patch_grad_norm": patch_g, "patch_nonzero": patch_nz,
                   "semantic_proj_grad_norm": sem_g, "trunk_grad_tensors": trunk_nz,
                   "proj_delta_max": float((proj_w.detach() - before_proj).abs().max()),
                   "patch_delta_max": float((patch_w.detach() - before_patch).abs().max()),
                   "cuda_allocated_mib": torch.cuda.memory_allocated(device) / 2**20,
                   "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
                   "cuda_peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20, "loss_parts_top": dict(
                       sorted(parts.items(), key=lambda kv: -kv[1])[:3])}
            with updates_path.open("a") as f:
                f.write(json.dumps(rec, allow_nan=False) + "\n")
        phase_t1 = time.time()
        warm = times[2:] if len(times) > 5 else times
        phases_out.append({
            "phase": name, "epoch_setting": args.epoch, "updates": done, "skipped_nonfinite": skipped,
            "update_seconds": stats(times), "update_seconds_excl_first2": stats(warm),
            "images_per_s_excl_first2": args.batch * args.accumulate / statistics.fmean(warm),
            "loss": stats(losses), "grad_norm": stats(gnorms), "gt_per_update": stats(gts),
            "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20,
            "gpu": sampler.summary(phase_t0, phase_t1), "wall_seconds": phase_t1 - phase_t0})
        print(json.dumps({k: phases_out[-1][k] for k in ("phase", "updates", "peak_allocated_mib", "peak_reserved_mib")}), flush=True)

    sampler.close()
    ema_moved = max(float((v - ema_init[k]).abs().max()) for k, v in ema.module.named_parameters())
    ema_finite = (all(bool(torch.isfinite(v).all()) for v in ema.module.parameters())
                  and all(int((~torch.isfinite(v)).sum()) == ema_buf_nonfinite0[k]
                          for k, v in ema.module.named_buffers() if v.dtype.is_floating_point))
    if ema.updates != total_done or not ema_finite or ema_moved == 0.0:
        raise RuntimeError(f"EMA contract failed: updates={ema.updates}/{total_done} finite={ema_finite} moved={ema_moved}")
    if base.tensor_digest(trunk) != trunk_before:
        raise RuntimeError("Frozen shared DINOv3 trunk changed")
    if base.tensor_digest(detector) == mother_before:
        raise RuntimeError("Optimizer updates did not change the RGB mother")
    if not all(bool(torch.isfinite(p).all()) for p in model.parameters() if p.requires_grad):
        raise RuntimeError("Trainable parameters became non-finite")

    receipt = {
        "schema": "mmd-rpsb-batchN-bf16-admission-v1", "status": "complete", "passed": True, "exit_code": 0,
        "batch": args.batch, "accumulate": args.accumulate, "effective_batch": args.batch * args.accumulate,
        "precision": "BF16 autocast, no GradScaler; criterion in FP32", "input_hw": [1024, 1024],
        "augmentation": "frozen C3 train ops (IR-aware Mosaic/PhotometricDistort/IoUCrop/ZoomOut/Flip), MixUp/CopyBlend collate, "
                        f"policy epoch setting {args.epoch}", "policy": policy, "collate": collate_cfg,
        "route2_frozen_sha256": {n: base.sha256(route2 / n) for n in ("deimv2_rgbir_model.py", "dfine_rgbir.py")},
        "data": {"annotation_audit": audit, "density": density}, "git_commit": subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "torch": torch.__version__, "device": torch.cuda.get_device_name(0), "gpu_before": gpu0,
        "total_real_updates": total_done, "skipped_nonfinite_total": skipped_total, "phases": phases_out,
        "contracts": {"zero_init_bridge_max_diff": zero_init_max_diff, "trunk_frozen_and_unchanged": True,
                      "mother_changed_by_training": True, "ema_updates": ema.updates, "ema_param_max_delta": ema_moved,
                      "ema_finite": ema_finite, "scheduler": "MultiStepLR + LinearWarmup(500) stepped once per real update",
                      "lr_after_run": [g["lr"] for g in optimizer.param_groups[-3:]],
                      "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                      "frozen_trunk_parameters": sum(p.numel() for p in trunk.parameters())},
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, "wall_seconds": time.time() - started,
        "limitations": ["engineering admission: no checkpoint, no scoring, no gain evidence",
                        "LR is inside the 500-update warmup, so step sizes are small; throughput and memory are the evidence",
                        "dense phase samples the top-N GT-count images; Mosaic caches draw from the full set"]}
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--accumulate", type=int, default=1)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--epoch", type=int, default=10, help="policy epoch: 4..50 = Mosaic+MixUp+CopyBlend (peak augmentation)")
    p.add_argument("--phases", default="formal:40,dense:40", help="name:updates,...; 'dense' samples the highest-GT images")
    p.add_argument("--dense-fraction", type=float, default=0.1)
    args = p.parse_args()
    try:
        r = run(args)
        print(json.dumps({"status": r["status"], "updates": r["total_real_updates"], "wall_seconds": r["wall_seconds"]}), flush=True)
    except BaseException as exc:
        out = args.output.resolve()
        if out.exists():
            oom = type(exc).__name__ == "OutOfMemoryError"
            (out / "failure.json").write_text(json.dumps({"status": "failed", "oom": oom, "error": repr(exc)[:2000],
                                                         "traceback": traceback.format_exc()}, indent=2))
            (out / "exit_code.txt").write_text("2\n" if oom else "1\n")
        raise


if __name__ == "__main__":
    main()
