"""Train / export the RGB+IR DEIMv2-L experiment. One entry for both arms; the ONLY difference between the RGB control and the RGB+IR model is
--ir-mode (none = same 6-channel pipeline, same augmentation stream, but no IR side branch; fuse = IR side branch).

Recipe = the captain's frozen DEIMv2-L Train1400 recipe (mmd_r15_deimv2.json on origin/main, read-only): fixed 1024 input, 100 epochs, flat 50,
no-aug tail 8 (stop 92), matcher switch 77, EMA .99995 / 2000 updates, every LR scaled by effective batch/32, 3 warm-up epochs, no multi-scale,
Mosaic 512 / MixUp [4,50) / CopyBlend [4,92). Differences: our server (RTX 2080 Ti 11 GB) so batch/accumulation are CLI options; the IR branch;
RGB normalisation moved into the model; no validation-driven rollback (the stock solver reloads best_stg1 at stop_epoch; this loop never does).
Gradient accumulation is not in DEIMv2: train_one_epoch's source is patched in memory (asserting every patch site), the stock file is untouched.

  train:   python tools/teammate/train_deimv2_rgbir.py train   --name RUN --ir-mode fuse|none
  collect: python tools/teammate/train_deimv2_rgbir.py collect --name RUN --checkpoint best.pth --candidate-name NAME
  smoke:   python tools/teammate/train_deimv2_rgbir.py smoke   --name RUN --ir-mode fuse   (real augmented steps at epochs 5 / 60 / 95, memory, EMA eval, save+resume)
"""

import argparse
import inspect
import json
import os
import random
import re
import sys
from copy import deepcopy
from math import ceil
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
RECIPE = dict(imgsz=1024, batch_size=2, accumulate=8, epochs=100, flat_epoch=50, no_aug_epoch=8, matcher_change_epoch=77, warmup_epochs=3,
              lr_reference_batch=32, ema_decay=0.99995, ema_warmups=2000, training_images=1400, workers=4, seed=0, max_shift_px=64, points=4,
              save_epochs=(25, 50, 75, 100))
ALIASES = {"decoder.up": "decoder.decoder.up", "decoder.reg_scale": "decoder.decoder.reg_scale"}
CLASS_HEAD = re.compile(r"decoder\.(?:denoising_class_embed\.weight|enc_score_head\.(?:weight|bias)|dec_score_head\.\d+\.(?:weight|bias))")
DERIVED = {"decoder.anchors", "decoder.valid_mask"}


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("train", "collect", "smoke"))
    p.add_argument("--src", type=Path, default=Path(os.environ.get("DEIMV2_ROOT", "/root/autodl-tmp/deimv2_work/DEIMv2-f005f50ce565e63f6c298feccb51901a98c3d035")))
    p.add_argument("--weights", type=Path, default=Path("/root/autodl-tmp/deimv2_work/ckpt/deimv2_l_coco_model.safetensors"))
    p.add_argument("--dataset", type=Path, default=Path("/root/autodl-tmp/mmd/datasets/Train2000"))
    p.add_argument("--coco", type=Path, default=Path("/root/autodl-tmp/dfine_work/coco"))
    p.add_argument("--runs", type=Path, default=Path("/root/autodl-tmp/deimv2_work/runs"))
    p.add_argument("--name", required=True)
    p.add_argument("--ir-mode", choices=("fuse", "none", "rgb_copy"), default="fuse")
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-amp", action="store_true")
    for k, v in RECIPE.items():
        if k != "save_epochs":
            p.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-after-epoch", type=int, default=0, help="train mode: exit 75 after this epoch (resume test)")
    p.add_argument("--batches", type=int, default=24, help="smoke: micro-batches per phase")
    p.add_argument("--smoke-val-images", type=int, default=24)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--candidate-name")
    p.add_argument("--ir-override", choices=("none", "zero", "prev"), default="none",
                   help="collect diagnostics: zero = IR channels set to 0; prev = IR of the previous holdout image (cross-image swap; the first image gets the last one's)")
    p.add_argument("--candidate-out", type=Path, default=Path("/root/autodl-tmp/mmd/runs/route2_f1/candidates"))
    p.add_argument("--holdout-list", type=Path, default=Path("/root/autodl-tmp/mmd/.e02-split/multimodal_val_30.txt"))
    return p.parse_args()


def build_config(a, run, write=True):
    """Effective config: upstream DEIMv2-L YAML with the captain's overrides, the RGB+IR model/dataset/transforms, and no Normalize op."""
    from engine.core import YAMLConfig
    from engine.core.yaml_utils import load_config

    d = deepcopy(load_config(str(a.src / "configs/deimv2/deimv2_dinov3_l_coco.yml"), {}))
    d.pop("__include__", None)
    d.pop("DEIM", None)
    d.update(model="DEIMRGBIR", num_classes=12, remap_mscoco_category=False, device=a.device, use_amp=not a.no_amp, use_ema=True, sync_bn=False,
             output_dir=str(run), epoches=a.epochs, seed=a.seed, flat_epoch=a.flat_epoch, no_aug_epoch=a.no_aug_epoch, print_freq=100)
    d["DEIMRGBIR"] = dict(backbone="DINOv3STAs", encoder="HybridEncoder", decoder="DEIMTransformer", ir_mode=a.ir_mode,
                          max_shift_px=a.max_shift_px, points=a.points)
    d["DINOv3STAs"].update(weights_path=None, finetune=True)
    d["HGNetv2"]["pretrained"] = False
    d["eval_spatial_size"] = [a.imgsz] * 2
    d["ema"].update(decay=a.ema_decay, warmups=a.ema_warmups, start=0)
    scale = a.batch_size * a.accumulate / a.lr_reference_batch
    d["optimizer"]["lr"] *= scale
    for group in d["optimizer"]["params"]:
        if "lr" in group:
            group["lr"] *= scale
    for key, split in (("train_dataloader", "train"), ("val_dataloader", "val")):
        loader = d[key]
        loader.pop("batch_size", None)
        loader.update(total_batch_size=a.batch_size if split == "train" else 1, num_workers=a.workers, persistent_workers=False)
        ds = loader["dataset"]
        ds.update(type="CocoDetectionRGBIR", img_folder=str(a.dataset / "visible"), ir_folder=str(a.dataset / "infrared"),
                  ann_file=str(a.coco / f"{split}.json"))
        ops = []
        for op in ds["transforms"]["ops"]:
            if op["type"] == "Normalize":
                continue  # moved into DEIMRGBIR.forward (RGB only)
            if op["type"] == "Resize":
                op["size"] = [a.imgsz] * 2
            if op["type"] == "Mosaic":
                op["output_size"] = a.imgsz // 2
            ops.append(op)
        ops.append({"type": "StackIR"})
        ds["transforms"]["ops"] = ops
    end = a.epochs - a.no_aug_epoch
    d["train_dataloader"]["dataset"]["transforms"]["policy"]["epoch"] = [4, a.flat_epoch, end]
    (run / "augmentation-vis").mkdir(parents=True, exist_ok=True)  # the collator wipes its vis dir when MixUp/CopyBlend are on: keep it run-local
    d["train_dataloader"]["collate_fn"].update(base_size=a.imgsz, base_size_repeat=None, mixup_epochs=[4, a.flat_epoch], copyblend_epochs=[4, end],
                                               stop_epoch=end, data_vis=False, vis_save=str(run / "augmentation-vis"))
    d["DEIMCriterion"]["matcher"]["matcher_change_epoch"] = a.matcher_change_epoch
    d["warmup_iter"] = a.warmup_epochs * (a.training_images // a.batch_size)
    path = run / "effective_config.yml"
    if write:
        path.write_text(json.dumps(d, indent=1), encoding="utf-8")  # JSON is valid YAML
    return YAMLConfig(str(path))


def transfer(model, weights):
    """Official COCO DEIMv2-L -> 12 classes. Everything must match except: class heads + size-derived anchors (13 tensors) and the new fusion.* keys."""
    from safetensors.torch import load_file

    state = load_file(str(weights), device="cpu")
    for alias, original in ALIASES.items():  # safetensors drops the shared-tensor aliases
        if alias in state or original not in state:
            raise ValueError("Unexpected shared tensor layout")
        state[alias] = state[original]
    matched, skipped, new = {}, [], []
    for key, target in model.state_dict().items():
        if key.startswith("fusion."):
            new.append(key)
        elif key in DERIVED:
            skipped.append(key)
        elif key not in state:
            raise ValueError("Pretrained tensor absent: " + key)
        elif state[key].shape == target.shape:
            matched[key] = state[key]
        elif CLASS_HEAD.fullmatch(key):
            skipped.append(key)
        else:
            raise ValueError("Pretrained non-class shape differs: " + key)
    extra = set(state) - set(model.state_dict())
    result = model.load_state_dict(matched, strict=False)
    if extra or set(result.missing_keys) != set(skipped) | set(new) or result.unexpected_keys or len(skipped) != 13:
        raise ValueError(f"Unexpected transfer omissions: extra={sorted(extra)[:3]} missing={result.missing_keys[:3]} skipped={len(skipped)}")
    return {"matched": len(matched), "skipped": skipped, "new_fusion_keys": len(new)}


def accumulating_epoch(det_engine):
    """det_engine.train_one_epoch with gradient accumulation (kwargs: accumulate, boundary). Every patch site is asserted."""
    source = inspect.getsource(det_engine.train_one_epoch)
    patches = [
        ("    cur_iters = epoch * len(data_loader)",
         '    accumulate = kwargs.pop("accumulate", 1)\n    boundary = kwargs.pop("boundary", lambda: None)\n    optimizer.zero_grad()\n    cur_iters = epoch * len(data_loader)', 1),
        ("        samples = samples.to(device)",
         "        boundary()\n        do_step = (i + 1) % accumulate == 0 or i + 1 == len(data_loader)\n"
         "        divisor = min(accumulate, len(data_loader) - (i // accumulate) * accumulate)\n        samples = samples.to(device)", 1),
        ("            loss = sum(loss_dict.values())\n            scaler.scale(loss).backward()",
         "            loss = sum(loss_dict.values()) / divisor\n            scaler.scale(loss).backward()", 1),
        ("            if max_norm > 0:", "            if max_norm > 0 and do_step:", 2),
        ("            scaler.step(optimizer)\n            scaler.update()\n            optimizer.zero_grad()",
         "            if do_step:\n                scaler.step(optimizer)\n                scaler.update()\n                optimizer.zero_grad()", 1),
        ("            loss : torch.Tensor = sum(loss_dict.values())\n            optimizer.zero_grad()\n            loss.backward()",
         "            loss : torch.Tensor = sum(loss_dict.values()) / divisor\n            loss.backward()", 1),
        ("            optimizer.step()", "            if do_step:\n                optimizer.step()\n                optimizer.zero_grad()", 1),
        ("        if ema is not None:", "        if ema is not None and do_step:", 1),
    ]
    for old, new, count in patches:
        if source.count(old) != count:
            raise ValueError("Pinned DEIMv2 train_one_epoch differs at patch site: " + old.strip()[:60])
        source = source.replace(old, new)
    namespace = dict(det_engine.__dict__)
    exec(compile(source, "<deimv2-accumulating-epoch>", "exec"), namespace)
    return namespace["train_one_epoch"], source


class Limited:
    """First n batches of a loader, with the len() the epoch function needs."""

    def __init__(self, loader, n):
        self.loader, self.n = loader, min(n, len(loader))
        self.dataset, self.batch_size = loader.dataset, loader.batch_size

    def __len__(self):
        return self.n

    def __iter__(self):
        for i, batch in enumerate(self.loader):
            if i >= self.n:
                return
            yield batch


def setup(a, run, tuning=True):
    sys.path[:0] = [str(a.src), str(HERE)]
    import deimv2_rgbir_model  # noqa: F401  registers DEIMRGBIR, CocoDetectionRGBIR, Mosaic, RandomPhotometricDistort, StackIR
    import torch
    from engine.misc import dist_utils
    from engine.solver import TASKS
    from engine.solver._solver import BaseSolver  # noqa: F401

    dist_utils.setup_seed(a.seed)
    cfg = build_config(a, run)
    cfg.tuning = None
    cfg.resume = None
    solver = TASKS["detection"](cfg)
    record = {}
    if tuning and not a.resume:
        solver.cfg.tuning = str(a.weights)
        solver.load_tuning_state = lambda path: record.update(transfer(solver.model, Path(path)))
    solver.train()
    return cfg, solver, record


def train(a):
    import torch
    from engine.optim.lr_scheduler import FlatCosineLRScheduler
    from engine.solver import det_engine

    run = a.runs / a.name
    run.mkdir(parents=True, exist_ok=a.resume)
    cfg, solver, record = setup(a, run)
    epoch_fn, source = accumulating_epoch(det_engine)
    (run / "epoch_lifecycle_source.py").write_text(source, encoding="utf-8")
    count = len(solver.train_dataloader)
    sched = FlatCosineLRScheduler(solver.optimizer, cfg.lr_gamma, count, a.epochs, cfg.warmup_iter, a.flat_epoch, a.no_aug_epoch)
    best, start = {"ap": -1.0, "epoch": -1}, 0
    if a.resume:
        state = torch.load(run / "last.pth", map_location="cpu", weights_only=False)
        solver.load_state_dict(state)
        start, best = state["last_epoch"] + 1, state.get("best", best)
        print(f"RESUME from epoch {start}", flush=True)
    else:
        (run / "provenance.json").write_text(json.dumps({"recipe": vars(a) | {"src": str(a.src), "weights": str(a.weights), "dataset": str(a.dataset),
            "coco": str(a.coco), "runs": str(a.runs)}, "transfer": record, "optimizer_groups": [{"n": len(g["params"]), "lr": g["lr"]} for g in solver.optimizer.param_groups],
            "iterations_per_epoch": count, "optimizer_updates_per_epoch": ceil(count / a.accumulate)}, indent=1, default=str), encoding="utf-8")
    start_time = perf_counter()
    for epoch in range(start, a.epochs):
        torch.cuda.reset_peak_memory_stats() if a.device.startswith("cuda") else None
        t0 = perf_counter()
        solver.train_dataloader.set_epoch(epoch)
        stats = epoch_fn(True, sched, solver.model, solver.criterion, solver.train_dataloader, solver.optimizer, solver.device, epoch,
                         max_norm=cfg.clip_max_norm, print_freq=cfg.print_freq, ema=solver.ema, scaler=solver.scaler, accumulate=a.accumulate)
        solver.last_epoch = epoch
        train_seconds = perf_counter() - t0
        test_stats, _ = det_engine.evaluate(solver.ema.module, solver.criterion, solver.postprocessor, solver.val_dataloader, solver.evaluator, solver.device)
        ap = float(test_stats["coco_eval_bbox"][0])
        row = {"epoch": epoch + 1, "train_seconds": train_seconds, "epoch_seconds": perf_counter() - t0, "coco_ap": ap, "coco_ap50": float(test_stats["coco_eval_bbox"][1]),
               "ema_updates": solver.ema.updates, "lrs": [g["lr"] for g in solver.optimizer.param_groups],
               "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20 if a.device.startswith("cuda") else None,
               "train": {k: float(v) for k, v in stats.items()}}
        if ap > best["ap"]:
            best = {"ap": ap, "epoch": epoch + 1}
            torch.save({"epoch": epoch + 1, "ap": ap, "ema": {"module": solver.ema.module.state_dict()}}, run / "best.pth.tmp")
            os.replace(run / "best.pth.tmp", run / "best.pth")
        full = solver.state_dict() | {"best": best}
        torch.save(full, run / "last.pth.tmp")
        os.replace(run / "last.pth.tmp", run / "last.pth")
        if epoch + 1 in RECIPE["save_epochs"]:
            torch.save(full, run / f"epoch{epoch + 1:03d}.pth")
        with open(run / "epochs.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        print("EPOCH " + json.dumps({k: row[k] for k in ("epoch", "epoch_seconds", "coco_ap", "peak_reserved_mib")}), flush=True)
        if a.stop_after_epoch and epoch + 1 == a.stop_after_epoch:
            raise SystemExit(75)
    (run / "complete.json").write_text(json.dumps({"epochs": a.epochs, "best": best, "elapsed_seconds": perf_counter() - start_time}), encoding="utf-8")


def smoke(a):
    """Real augmented steps in each augmentation regime, memory, EMA eval on a few val images, save and resume."""
    import torch
    from engine.optim.lr_scheduler import FlatCosineLRScheduler
    from engine.solver import det_engine

    run = a.runs / a.name
    run.mkdir(parents=True, exist_ok=False)
    cfg, solver, record = setup(a, run)
    epoch_fn, _ = accumulating_epoch(det_engine)
    count = len(solver.train_dataloader)
    sched = FlatCosineLRScheduler(solver.optimizer, cfg.lr_gamma, count, a.epochs, cfg.warmup_iter, a.flat_epoch, a.no_aug_epoch)
    out = {"transfer": {k: record[k] for k in ("matched", "new_fusion_keys")}, "iterations_per_epoch": count, "phases": []}
    cuda = a.device.startswith("cuda")
    for epoch in (5, 60, 95):  # Mosaic+MixUp+CopyBlend / CopyBlend only / no augmentation
        solver.train_dataloader.set_epoch(epoch)
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        before = solver.ema.updates
        t0 = perf_counter()
        stats = epoch_fn(True, sched, solver.model, solver.criterion, Limited(solver.train_dataloader, a.batches), solver.optimizer, solver.device, epoch,
                         max_norm=cfg.clip_max_norm, print_freq=10, ema=solver.ema, scaler=solver.scaler, accumulate=a.accumulate)
        seconds = perf_counter() - t0
        phase = {"epoch_index": epoch, "batches": a.batches, "seconds": seconds, "seconds_per_microbatch": seconds / a.batches, "ema_updates": solver.ema.updates - before,
                 "expected_ema_updates": ceil(a.batches / a.accumulate), "loss": float(stats["loss"]),
                 "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if cuda else None, "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20 if cuda else None,
                 "free_mib_after": torch.cuda.mem_get_info()[0] / 2**20 if cuda else None}
        out["phases"].append(phase)
        print("PHASE " + json.dumps(phase), flush=True)
    fusion = solver.model.fusion if hasattr(solver.model, "fusion") else solver.model.module.fusion
    if fusion is not None:
        gate = [float(torch.sigmoid(f.gate.bias).mean()) for f in fusion.fuse]
        out["fusion_after"] = {"proj_abs_mean": [float(f.proj.weight.abs().mean()) for f in fusion.fuse],
                               "offset_bias_abs_mean": [float(f.offset.bias.abs().mean()) for f in fusion.fuse], "gate_bias_sigmoid_mean": gate}
    # EMA evaluation on a few val images
    solver.val_dataloader = Limited(solver.val_dataloader, a.smoke_val_images)
    stats, _ = det_engine.evaluate(solver.ema.module, solver.criterion, solver.postprocessor, solver.val_dataloader, solver.evaluator, solver.device)
    out["ema_eval"] = {"coco_ap": float(stats["coco_eval_bbox"][0]), "images": a.smoke_val_images}
    # save + resume round trip
    state = solver.state_dict()
    torch.save(state, run / "last.pth")
    model_ref = {k: v.detach().cpu().clone() for k, v in solver.model.state_dict().items() if v.is_floating_point()}
    ema_ref = {k: v.detach().cpu().clone() for k, v in solver.ema.module.state_dict().items() if v.is_floating_point()}
    saved = torch.load(run / "last.pth", map_location="cpu", weights_only=False)
    solver.load_state_dict(saved)
    out["resume"] = {"model_equal": all(torch.equal(model_ref[k], v.detach().cpu()) for k, v in solver.model.state_dict().items() if k in model_ref),
                     "ema_equal": all(torch.equal(ema_ref[k], v.detach().cpu()) for k, v in solver.ema.module.state_dict().items() if k in ema_ref),
                     "ema_updates": solver.ema.updates, "file_bytes": (run / "last.pth").stat().st_size}
    (run / "smoke.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("SMOKE_DONE " + json.dumps({k: v for k, v in out.items() if k != "phases"}), flush=True)


def collect(a):
    """Candidates for the 600 holdout images from an EMA checkpoint, same cache format as dfine_collect.py: the dataset's own val pipeline (direct resize
    to imgsz x imgsz), FP32, query x class top-300, threshold 0, boxes clipped to the image and written as normalised cx cy w h."""
    import torch
    sys.path[:0] = [str(a.src), str(HERE), str(HERE.parent.parent)]
    from e05_competition_eval import Box, write_json
    from r4b_collect_candidates import HOLDOUT_HASH, digest, inputs, save_candidates
    run = a.runs / a.name
    run.mkdir(parents=True, exist_ok=True)
    a.workers = 0
    cfg = build_config(a, run, write=False) if (run / "effective_config.yml").exists() else build_config(a, run)
    import deimv2_rgbir_model  # noqa: F401
    model = cfg.model
    state = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    module = state["ema"]["module"]
    model.load_state_dict(module, strict=True)
    model = model.to(a.device).eval()
    post = cfg.postprocessor.to(a.device)
    loader = cfg.val_dataloader
    if a.ir_override == "zero":
        if a.ir_mode != "fuse":
            raise ValueError("--ir-override needs an --ir-mode fuse checkpoint")
        model.ir_override = "zero"
    prev_ir = None
    if a.ir_override == "prev":
        if a.ir_mode != "fuse":
            raise ValueError("--ir-override needs an --ir-mode fuse checkpoint")
        prev_ir = loader.dataset[len(loader.dataset) - 1][0][3:][None]
    images, image_hash = inputs("holdout", a.dataset.resolve(strict=True))
    names = {p.stem for p in images}
    candidate, sidecar = a.candidate_out / f"{a.candidate_name}.json.gz", a.candidate_out / f"{a.candidate_name}.json"
    if candidate.exists() or sidecar.exists():
        raise FileExistsError(candidate)
    predictions, t0 = {}, perf_counter()
    with torch.no_grad():
        for samples, targets in loader:
            w, h = (float(v) for v in targets[0]["orig_size"].tolist())
            name = Path(loader.dataset.coco.imgs[int(targets[0]["image_id"])]["file_name"]).stem
            x = samples.to(a.device)
            if prev_ir is not None:
                cur_ir = x[:, 3:].clone()
                x = torch.cat([x[:, :3], prev_ir.to(a.device)], 1)
                prev_ir = cur_ir
            result = post(model(x), torch.tensor([[w, h]], device=a.device))[0]
            rows = []
            for lab, box, sco in zip(result["labels"].tolist(), result["boxes"].tolist(), result["scores"].tolist()):
                x1, y1, x2, y2 = (min(1.0, max(0.0, box[0] / w)), min(1.0, max(0.0, box[1] / h)), min(1.0, max(0.0, box[2] / w)), min(1.0, max(0.0, box[3] / h)))
                if x2 > x1 and y2 > y1 and 0 <= int(lab) < 12:
                    rows.append(Box(int(lab), ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1), float(sco)))
            predictions[name] = rows
    if set(predictions) != names or len(predictions) != 600:
        raise ValueError("Prediction IDs differ from the 600 holdout images")
    a.candidate_out.mkdir(parents=True, exist_ok=True)
    staged = candidate.with_suffix(".gz.tmp")
    save_candidates(staged, predictions)
    staged.replace(candidate)
    counts = [len(r) for r in predictions.values()]
    write_json(sidecar, {"status": "complete", "run": a.candidate_name, "model": f"DEIMv2-L RGB+IR ({a.ir_mode})", "checkpoint": str(a.checkpoint), "checkpoint_sha256": digest(a.checkpoint),
                         "checkpoint_epoch": state.get("epoch", state.get("last_epoch")), "ir_mode": a.ir_mode, "ir_override": a.ir_override, "imgsz": a.imgsz, "image_count": 600, "image_list_sha256": image_hash, "holdout_sha256": HOLDOUT_HASH,
                         "candidate_sha256": digest(candidate), "candidates_total": sum(counts), "inference_seconds": perf_counter() - t0, "num_top_queries": 300,
                         "train_holdout_disjoint": {"train_images": 1400, "holdout_images": 600, "overlap": 0}})
    print(f"{a.candidate_name}: {sum(counts)} candidates, {perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    args = parse()
    sys.path[:0] = [str(args.src), str(HERE), str(HERE.parent.parent)]  # DEIMv2 `engine`, this dir, repo root (scorer helpers)
    {"train": train, "collect": collect, "smoke": smoke}[args.mode](args)
