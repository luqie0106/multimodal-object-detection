"""RPSB-v2 mechanism study runner (Tianxuan Linux, GPU): subcommands  train | export | gate-cf.

Mother = RGB-only Final60 EMA (shared by every arm, incl. the RGB-only continuation control). Bridge arms additionally load the
IR patch embedding + semantic_projection from the RPSB Final60 EMA (lineage recorded); the fusion modules are FRESH with a
zero-initialised final projection, so the initial output equals the RGB mother exactly (checked on the first batch).
Short schedule (docs/MMD_RPSB_Final60_next_round.md sec.3): 1000 real optimizer updates, 100-step linear warmup then constant LR;
mother groups = 0.1x the C3 group LR, bridge groups = 1e-4 (patch embedding 0.1x its C3 rule). All arms see identical data
(epoch-derived generator, data epochs 92/93 of the frozen C3 schedule), identical seed, BF16, batch 2, clip, EMA.
Resume = last.pt at the 700-update epoch boundary only; mid-epoch exactness is NOT claimed.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import resource
import sys
import time
import traceback
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import research.rpsb_detect_admission as base  # noqa: E402
import research.rpsb_train as T  # noqa: E402
from research.rpsb_batch2_admission import GpuSampler, stats  # noqa: E402

MOTHERS = {"rgb": Path("runs/ops/rpsb-train-20261208/rgb-60"), "rpsb": Path("runs/ops/rpsb-train-20261208/rpsb-60")}
TOTAL, DATA_EPOCHS, WARM, HEAD_LR, MOTHER_SCALE, STAT_EVERY = 1000, (92, 93), 100, 1e-4, 0.1, 50
MATRIX = Path(__file__).with_name("matrix.json")
TOTAL_DEFAULT = TOTAL
CLASSES = ["person", "boat", "animal", "seat", "sign", "bicycle", "car", "ball", "light", "garbage can", "uav", "tricycle"]


def variant_of(vid: str) -> dict:
    m = json.loads(MATRIX.read_text())
    table = {v["id"]: v for v in m["arms"]}
    table.update({v["id"]: v for v in m.get("conditional", [])})
    if vid.startswith("X-"):  # dynamically composed combination, passed as X-<gate>-<offset>-<sampling>
        _, g, o, s = vid.split("-")
        return dict(id=vid, kind="rpsb", gate=g, offset=o, sampling=s)
    return table[vid]


def mothers(root: Path) -> dict:
    out = {}
    for arm, rel in MOTHERS.items():
        c = json.loads((root / rel / "complete.json").read_text())
        p = root / rel / "final-ema.pth"
        if c.get("exit_code") != 0 or c.get("epochs") != 60 or base.sha256(p) != c["final_ema_sha256"]:
            raise RuntimeError(f"Final60 {arm} mother is not a verified complete 60-epoch run")
        out[arm] = dict(path=p, sha256=c["final_ema_sha256"], ema_updates=c["ema_updates"])
    return out


def make_cfg(root: Path, ctx: dict):
    from engine.core import YAMLConfig
    config = ctx["config"]
    cfg = YAMLConfig(str(root / base.CONFIG_REL))
    cfg.yaml_cfg = deepcopy(config)
    for key in list(cfg.__dict__):
        if not key.startswith("_") and key in config:
            setattr(cfg, key, deepcopy(config[key]))
    cfg.tuning = cfg.resume = None
    return cfg


def build_model(torch, root, cfg, variant, device, mo, load_mother=True):
    from torch import nn
    from research.rpsb_v2.model import EffectiveScaleFusionV2
    arm = "rgb" if variant["kind"] == "rgb" else "rpsb"
    model, detector, bridge, trunk = T.make_model(torch, root, cfg, arm, device)
    if load_mother:
        st = torch.load(mo["rgb"]["path"], map_location="cpu", weights_only=False)["ema"]["module"]
        detector.load_state_dict({k[9:]: v for k, v in st.items() if k.startswith("detector.")}, strict=True)
        del st
    if bridge is not None:
        if load_mother:
            rp = torch.load(mo["rpsb"]["path"], map_location="cpu", weights_only=False)["ema"]["module"]
            sub = {k[7:]: v for k, v in rp.items()
                   if k.startswith("bridge.semantic.ir_patch_embed.") or k.startswith("bridge.semantic_projection.")}
            res = bridge.load_state_dict(sub, strict=False)
            if res.unexpected_keys or any(not k.startswith("fusion.") for k in res.missing_keys):
                raise RuntimeError(f"IR lineage load mismatch: {res}")
            del rp
        bridge.fusion = nn.ModuleList(
            EffectiveScaleFusionV2(l.rgb_red.in_channels, l.proj.in_channels, s, 80, points=4, gate=variant["gate"],
                                   offset_act=variant["offset"], sampling=variant["sampling"])
            for l, s in zip(bridge.fusion, (8, 16, 32))).to(device)
    T.rebind_trunk(model)
    return model, detector, bridge, trunk


def paired_dataset(root, ctx, split):
    from engine.data.transforms import Compose
    config = ctx["config"]
    vcfg = deepcopy(config["val_dataloader"]["dataset"])
    src = vcfg if split == "h600" else deepcopy(config["train_dataloader"]["dataset"])
    img = base.project_path(src["img_folder"], root)
    ann = base.project_path(src["ann_file"], root)
    ops = [o for o in vcfg["transforms"]["ops"] if o["type"] != "Normalize"] + [{"type": "StackIR"}]
    return base.PairedCocoDataset(str(img), str(ann), Compose(ops, policy=None), str(img.parent / "infrared"))


def set_collect(bridge, on: bool) -> None:
    for layer in bridge.fusion:
        layer.collect = on


def collected(bridge) -> dict:
    return {f"s{int(80 / layer.limit)}": layer.last_stats for layer in bridge.fusion}


def grad_groups(bridge) -> dict:
    acc: dict[str, float] = {}
    for n, p in bridge.named_parameters():
        if p.grad is None:
            continue
        parts = n.split(".")
        key = ("patch_embed" if "ir_patch_embed" in n else "semantic_projection" if parts[0] == "semantic_projection"
               else f"{parts[2]}@s{(8, 16, 32)[int(parts[1])]}")
        acc[key] = acc.get(key, 0.0) + float(p.grad.float().pow(2).sum())
    return {k: math.sqrt(v) for k, v in acc.items()}


def agg_stats(rows: list[dict]) -> dict:
    out: dict = {}
    for scale in rows[0]:
        out[scale] = {k: sum(r[scale][k] for r in rows) / len(rows) for k in rows[0][scale] if all(k in r[scale] for r in rows)}
    return out


# ---------------------------------------------------------------------------------------------------------------- train
def run_train(a) -> dict:
    root = ROOT
    variant = variant_of(a.variant)
    total = int(a.total or TOTAL)
    out = a.run.resolve()
    last_path = out / "last.pt"
    resuming = last_path.exists()
    if resuming and not a.resume:
        raise RuntimeError(f"{last_path} exists; pass --resume")
    if a.resume and not resuming:
        raise RuntimeError("--resume without last.pt")
    out.mkdir(parents=True, exist_ok=True)
    gpu0 = base.gpu_snapshot()
    if any(g["memory_used_mib"] > 1024 for g in gpu0["gpus"]):
        raise RuntimeError(f"GPU is not idle: {gpu0}")
    mo = mothers(root)

    import torch
    loader, dataset, dctx = T.build_data(root, out, argparse.Namespace(workers=a.workers, smoke_images=0))
    from engine.core import YAMLConfig, create
    torch.manual_seed(4702)
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 unsupported")
    config = dctx["config"]
    cfg = make_cfg(root, dctx)
    model, detector, bridge, trunk = build_model(torch, root, cfg, variant, device, mo)
    criterion = cfg.criterion.to(device).train()
    groups, patch_info = T.build_groups(torch, YAMLConfig, deepcopy(config["optimizer"]), detector, bridge)
    optimizer = create("optimizer", cfg.global_cfg, params=groups)
    targets_lr = [g["lr"] * MOTHER_SCALE for g in optimizer.param_groups]  # optimizer fills default-group lr
    if bridge is not None:
        targets_lr[-1] = HEAD_LR  # last group = fusion + semantic_projection ("others")
    ids = [id(p) for g in optimizer.param_groups for p in g["params"]]
    if len(ids) != len(set(ids)) or set(ids) != {id(p) for p in model.parameters() if p.requires_grad}:
        raise RuntimeError("Optimizer groups do not cover each trainable parameter exactly once")
    if any(p.requires_grad for p in trunk.parameters()):
        raise RuntimeError("Shared DINOv3 trunk is not frozen")
    ema = create("ema", cfg.global_cfg, model=model)
    T.rebind_trunk(ema.module)
    clip = float(config.get("clip_max_norm", 0.1))
    spe = len(loader)
    matcher_epoch = int(config["DEIMCriterion"]["matcher"]["matcher_change_epoch"])
    identity = dict(schema="mmd-rpsb-v2-short-v1", variant=variant, total_updates=total, data_epochs=list(DATA_EPOCHS), warmup=WARM,
                    head_lr=HEAD_LR, mother_lr_scale=MOTHER_SCALE, seed=T.DATA_SEED, batch=2, precision="bf16",
                    mother_sha256={k: v["sha256"] for k, v in mo.items()}, target_lrs=targets_lr,
                    sources={n: base.sha256(root / n) for n in ("research/rpsb_v2/run.py", "research/rpsb_v2/model.py",
                                                                 "research/rpsb_train.py", "research/rpsb/model.py")})
    init0 = {n: p.detach().clone() for n, p in model.named_parameters() if bridge is not None and n.startswith("bridge.fusion")}

    next_epoch, run_iter, first_digests = 0, 0, {}
    if resuming:
        st = torch.load(last_path, map_location="cpu", weights_only=False)
        if st["identity"] != identity:
            raise RuntimeError("Checkpoint identity differs from this run's code/args")
        model.load_state_dict(st["model"], strict=True)
        ema.module.load_state_dict(st["ema"]["module"], strict=True)
        ema.updates = int(st["ema"]["updates"])
        optimizer.load_state_dict(st["optimizer"])
        T.restore_rng(torch, st["rng"])
        next_epoch, run_iter, first_digests = int(st["next_epoch"]), int(st["run_iter"]), st["first_digests"]
        T.rebind_trunk(model)
        T.rebind_trunk(ema.module)
        if dict(model=base.tensor_digest(model), ema=base.tensor_digest(ema.module)) != st["digests"]:
            raise RuntimeError("Restored state digest differs")
        (out / "resume.jsonl").open("a").write(json.dumps(dict(next_epoch=next_epoch, run_iter=run_iter, time=time.time(),
                                                               note="epoch-boundary restore; mid-epoch exactness not claimed")) + "\n")
        del st
    else:
        (out / "identity.json").write_text(json.dumps(identity, indent=2, default=str))
        if bridge is not None:  # initial RGB-mother equivalence (zero-initialised final projection)
            model.eval()
            loader.set_epoch(DATA_EPOCHS[0])
            with torch.no_grad():
                samples, _ = next(iter(loader))
                rgb, ir = samples[:, :3].to(device), samples[:, 3:].to(device)
                f = model.rgb_features(rgb)
                g = bridge(f, ir)
                diff = [float((x - y).abs().max()) for x, y in zip(f, g)]
            model.train()
            (out / "init_equivalence.json").write_text(json.dumps(dict(max_abs_diff_per_scale=diff)))
            if max(diff) != 0.0:
                raise RuntimeError(f"Initial RGB-mother equivalence violated: {diff}")

    if not resuming:  # identical denoising/dropout RNG for every arm regardless of how many modules consumed RNG at construction
        torch.manual_seed(4702)
        torch.cuda.manual_seed_all(4702)
    sampler = GpuSampler()
    started = time.time()
    mech_log, upd_log = out / "mech.jsonl", out / "updates.jsonl"
    for e in range(next_epoch, len(DATA_EPOCHS)):
        abs_e = DATA_EPOCHS[e]
        loader.set_epoch(abs_e)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        model.train()
        t_epoch, n_epoch, losses, times = time.time(), 0, [], []
        for i, (samples, targets) in enumerate(loader):
            if run_iter >= total:
                break
            if i == 0:
                first_digests[str(e)] = T.batch_digest(samples, targets)
            t0 = time.perf_counter()
            warm = min(1.0, (run_iter + 1) / WARM)
            for g, tl in zip(optimizer.param_groups, targets_lr):
                g["lr"] = tl * warm
            rgb, ir = samples[:, :3].to(device), samples[:, 3:].to(device)
            targets = [{k: v.to(device) if torch.is_tensor(v) else v for k, v in t.items()} for t in targets]
            optimizer.zero_grad(set_to_none=True)
            collect = bridge is not None and run_iter % STAT_EVERY == 0
            if collect:
                set_collect(bridge, True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = model(rgb, ir, targets)
            if collect:
                set_collect(bridge, False)
                mstats = collected(bridge)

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
                raise RuntimeError(f"Non-finite loss at run_iter {run_iter}")
            loss.backward()
            gg = grad_groups(bridge) if collect else None
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip))
            if not math.isfinite(gn):
                raise RuntimeError(f"Non-finite gradient norm at run_iter {run_iter}")
            if any(p.grad is not None for p in trunk.parameters()):
                raise RuntimeError("Frozen shared DINOv3 trunk received gradients")
            optimizer.step()
            ema.update(model)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            losses.append(float(loss.detach())), times.append(dt)
            with upd_log.open("a") as f:
                f.write(json.dumps(dict(e=e, i=i, it=run_iter, s=round(dt, 4), loss=round(losses[-1], 5), gn=round(gn, 4))) + "\n")
            if collect:
                with mech_log.open("a") as f:
                    f.write(json.dumps(dict(it=run_iter, loss=losses[-1], grad_norm_clipped_total=gn, stats=mstats, grads=gg,
                                            lr=[g["lr"] for g in optimizer.param_groups])) + "\n")
            run_iter += 1
            n_epoch += 1
            if run_iter % 10 == 0:
                (out / "progress.json").write_text(json.dumps(dict(update=run_iter, total=total, loss=losses[-1], time=time.time(),
                                                                   seconds=time.time() - started)))
        digests = dict(model=base.tensor_digest(model), ema=base.tensor_digest(ema.module))
        (out / f"epoch-{e + 1:03}.json").write_text(json.dumps(dict(
            epoch=e + 1, abs_epoch=abs_e, updates=n_epoch, run_iter=run_iter, first_batch_sha256=first_digests[str(e)],
            loss=stats(losses), update_seconds=stats(times), seconds=time.time() - t_epoch,
            peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2 ** 20,
            peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2 ** 20, gpu=sampler.summary(t_epoch, time.time()),
            digests=digests), indent=1, allow_nan=False))
        if run_iter < total:
            T.save_atomic(torch, dict(identity=identity, next_epoch=e + 1, run_iter=run_iter, model=model.state_dict(),
                                      ema=dict(module=ema.module.state_dict(), updates=ema.updates), optimizer=optimizer.state_dict(),
                                      rng=T.capture_rng(torch), digests=digests, first_digests=first_digests), last_path)
        if run_iter >= total:
            break
    sampler.close()
    if run_iter != total:
        raise RuntimeError(f"Run ended at {run_iter} updates, expected {total}")
    rel = {}
    for n, p in model.named_parameters():
        if n in init0:
            rel[n] = float((p.detach() - init0[n]).norm() / init0[n].norm().clamp_min(1e-12)) if init0[n].norm() > 0 else float(p.detach().norm())
    final = dict(variant=variant, ema=dict(module=ema.module.state_dict(), updates=ema.updates), identity=identity)
    T.save_atomic(torch, final, out / "final-ema.pth")
    complete = dict(status="complete", exit_code=0, variant=variant["id"], updates=run_iter, ema_updates=ema.updates,
                    final_ema_sha256=base.sha256(out / "final-ema.pth"), first_batch_sha256=first_digests,
                    fusion_param_relative_change=rel, seconds=time.time() - started,
                    peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                    resume_note="epoch-boundary restore only", identity=identity)
    (out / "complete.json").write_text(json.dumps(complete, indent=2, default=str))
    return complete


# --------------------------------------------------------------------------------------------------------------- export
def run_export(a) -> dict:
    root = ROOT
    variant = variant_of(a.variant)
    run = a.run.resolve()
    complete = json.loads((run / "complete.json").read_text())
    ema_path = run / "final-ema.pth"
    if complete.get("exit_code") != 0 or base.sha256(ema_path) != complete["final_ema_sha256"]:
        raise RuntimeError("Training run is not complete / final-ema.pth differs from complete.json")
    a.out.mkdir(parents=True, exist_ok=False)
    started = time.time()
    import torch
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    _, _, ctx = T.build_data(root, a.out, argparse.Namespace(workers=0, smoke_images=0))
    from r7_rtdetr import candidate_box
    cfg = make_cfg(root, ctx)
    dev = torch.device("cuda")
    model, _, bridge, _ = build_model(torch, root, cfg, variant, dev, None, load_mother=False)
    st = torch.load(ema_path, map_location="cpu", weights_only=False)
    res = model.load_state_dict(st["ema"]["module"], strict=True)
    if res.missing_keys or res.unexpected_keys:
        raise RuntimeError("EMA strict load failed")
    T.rebind_trunk(model)
    model.eval()
    post = cfg.postprocessor
    if post.num_classes != 12 or post.num_top_queries != 300 or post.deploy_mode or not post.use_focal_loss:
        raise RuntimeError("Postprocessor contract changed")
    ds = paired_dataset(root, ctx, "h600")
    n = len(ds)
    if n != 600:
        raise RuntimeError(f"H600 has {n} images")
    count = min(n, a.limit) if a.limit else n
    modes = ["real", "off", "zero_keepmask", "shuffle_keepmask"] if bridge is not None else ["real"]
    banks = {m: {} for m in modes}
    dims, stats_rows = {}, []

    def load(i):
        image, target = ds[i]
        x = image.as_subclass(torch.Tensor)
        if tuple(x.shape) != (6, 1024, 1024):
            raise RuntimeError(f"Unexpected sample shape {tuple(x.shape)}")
        return x, target

    prev_ir = load(1)[0][3:][None].to(dev)
    with torch.inference_mode():
        for i in range(count):
            x, target = load(i)
            rgb, ir = x[:3][None].to(dev), x[3:][None].to(dev)
            fname = ds.coco.loadImgs(ds.ids[i])[0]["file_name"]
            stem, (w, h) = Path(fname).stem, [int(v) for v in target["orig_size"].tolist()]
            size = target["orig_size"][None].to(dev)
            for mode in modes:
                model.ir_mode = mode
                want = bridge is not None and mode == "real" and i < 24
                if want:
                    set_collect(bridge, True)
                raw = model(rgb, ir, None, ir_other=prev_ir) if mode == "shuffle_keepmask" else model(rgb, ir, None)
                if want:
                    set_collect(bridge, False)
                    stats_rows.append(collected(bridge))
                if tuple(raw["pred_logits"].shape) != (1, 300, 12) or tuple(raw["pred_boxes"].shape) != (1, 300, 4):
                    raise RuntimeError("Detector output contract changed")
                if not (torch.isfinite(raw["pred_logits"]).all() and torch.isfinite(raw["pred_boxes"]).all()):
                    raise RuntimeError(f"Non-finite output: {stem}/{mode}")
                p = post(raw, size)[0]
                rows = []
                for (x1, y1, x2, y2), label, score in zip(p["boxes"].tolist(), p["labels"].tolist(), p["scores"].tolist()):
                    r = candidate_box(label, (x1 / w, y1 / h, x2 / w, y2 / h), score)
                    if r is not None:
                        rows.append([r.category, *r.xywh, r.confidence])
                banks[mode][stem] = rows
            dims[stem] = [w, h]
            prev_ir = ir
    for mode in modes:
        d = a.out / mode
        d.mkdir()
        path = d / "candidates.json.gz"
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(banks[mode], f, allow_nan=False)
        (d / "report.json").write_text(json.dumps(dict(
            split="H600" if not a.limit else f"H600-first{count}", variant=variant, ir_mode=mode, images=len(banks[mode]),
            candidate_sha256=base.sha256(path), final_ema_sha256=complete["final_ema_sha256"], ema_updates=int(st["ema"]["updates"]),
            candidate_contract=dict(precision="FP32", input_size=[1024, 1024], topk=300, nms=False, threshold=0.0),
            selection="fixed Final EMA, no H600 best selection", labels_read=False, seconds=time.time() - started), indent=1))
    if stats_rows:
        (a.out / "export_mechanism_stats.json").write_text(json.dumps(dict(images=len(stats_rows), mean=agg_stats(stats_rows)), indent=1))
    res = dict(variant=variant["id"], modes=modes, images=count, seconds=time.time() - started)
    print(json.dumps(res), flush=True)
    return res


# ------------------------------------------------------------------------------------------------------------- gate-cf
def run_gate_cf(a) -> dict:
    """Finite forward counterfactual on the trained RPSB Final60 EMA: swap ONLY the gate rule at inference (no retraining).
    A distribution jump after removing a trained gate is NOT evidence about a re-trained structure."""
    root = ROOT
    mo = mothers(root)
    a.out.mkdir(parents=True, exist_ok=False)
    started = time.time()
    import torch
    from torchvision.ops import box_iou
    torch.set_num_threads(2)
    _, _, ctx = T.build_data(root, a.out, argparse.Namespace(workers=0, smoke_images=0))
    cfg = make_cfg(root, ctx)
    dev = torch.device("cuda")
    variant = dict(id="M0", kind="rpsb", gate="sigmoid", offset="tanh", sampling="softmax")
    model, _, bridge, _ = build_model(torch, root, cfg, variant, dev, None, load_mother=False)
    st = torch.load(mo["rpsb"]["path"], map_location="cpu", weights_only=False)
    res = model.load_state_dict(st["ema"]["module"], strict=True)
    if res.missing_keys or res.unexpected_keys:
        raise RuntimeError("RPSB Final60 EMA strict load failed")
    T.rebind_trunk(model)
    model.eval()
    ds = paired_dataset(root, ctx, "train")
    import numpy as np
    idx = np.linspace(0, len(ds) - 1, a.images).round().astype(int).tolist()
    post = cfg.postprocessor
    settings = [("A0_sigmoid_trained", dict(gate_mode="sigmoid")), ("fixed_0.01", dict(gate_mode="fixed", gate_value=0.01)),
                ("A1_fixed_0.1", dict(gate_mode="fixed", gate_value=0.1)), ("A2_none", dict(gate_mode="none")),
                ("A3_floor_0.05", dict(gate_mode="floor", gate_floor=0.05))]
    results = {name: dict(residual=[], real_vs_zero=[], real_vs_shuffle=[], iou=[], gate=[]) for name, _ in settings}
    ref_pred = {}

    def predict(raw, size):
        p = post(raw, size)[0]
        order = p["scores"].argsort(descending=True)[:50]
        return p["boxes"][order], p["labels"][order], p["scores"][order]

    with torch.inference_mode():
        prev = None
        for n_i, i in enumerate(idx):
            image, target = ds[i]
            x = image.as_subclass(torch.Tensor)
            rgb, ir = x[:3][None].to(dev), x[3:][None].to(dev)
            size = target["orig_size"][None].to(dev)
            other = prev if prev is not None else ir.flip(-1)
            prev = ir
            valid = (ir.mean(1, keepdim=True) > 8 / 255).to(ir.dtype)
            feats = model.rgb_features(rgb)
            for name, kw in settings:
                for layer in bridge.fusion:
                    layer.gate_mode = kw["gate_mode"]
                    layer.gate_value = kw.get("gate_value", layer.gate_value)
                    layer.gate_floor = kw.get("gate_floor", layer.gate_floor)
                outs = {}
                for mode, src in (("real", ir), ("zero", torch.zeros_like(ir)), ("shuffle", other)):
                    for layer in bridge.fusion:
                        layer.collect = True
                    o = bridge(feats, src, valid)
                    outs[mode] = o
                    if mode == "real":
                        results[name]["residual"].append([l.last_stats["residual_over_rgb"] for l in bridge.fusion])
                        results[name]["gate"].append([l.last_stats.get("gate_mean") for l in bridge.fusion])
                    for layer in bridge.fusion:
                        layer.collect = False
                for mode in ("zero", "shuffle"):
                    results[name]["real_vs_" + mode].append(
                        [float((r - z).norm() / f.norm().clamp_min(1e-12)) for r, z, f in zip(outs["real"], outs[mode], feats)])
                raw = model.detector.decoder(model.detector.encoder(outs["real"]), None)
                box, lab, sc = predict(raw, size)
                if name == "A0_sigmoid_trained":
                    ref_pred[i] = (box, lab, sc)
                else:
                    rb, rl, rs = ref_pred[i]
                    iou = box_iou(rb, box)
                    iou = torch.where(rl[:, None] == lab[None, :], iou, torch.zeros_like(iou))
                    results[name]["iou"].append(float(iou.max(1).values.mean()))
    for layer in bridge.fusion:
        layer.gate_mode = "sigmoid"

    def mean_cols(rows):
        arr = np.array([[np.nan if v is None else v for v in r] for r in rows], dtype=float)
        return np.nanmean(arr, 0).tolist() if arr.size else []
    summary = {name: dict(residual_over_rgb_per_scale=mean_cols(r["residual"]), gate_mean_per_scale=mean_cols(r["gate"]),
                          real_vs_zero_rel_l2_per_scale=mean_cols(r["real_vs_zero"]),
                          real_vs_shuffle_rel_l2_per_scale=mean_cols(r["real_vs_shuffle"]),
                          top50_mean_best_iou_vs_trained_gate=(float(np.mean(r["iou"])) if r["iou"] else None))
               for name, r in results.items()}
    out = dict(schema="mmd-rpsb-v2-gate-cf-v1", images=len(idx), image_indices=idx, split="Train1400 (val transforms, no labels read)",
               rpsb_final60_sha256=mo["rpsb"]["sha256"], settings=summary, seconds=time.time() - started,
               caution="gate swapped at inference on a trained model: distribution shift is not evidence about retrained structures")
    (a.out / "gate_cf.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(dict(images=len(idx), seconds=out["seconds"])), flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--variant", required=True)
    t.add_argument("--run", type=Path, required=True)
    t.add_argument("--resume", action="store_true")
    t.add_argument("--total", type=int, default=0, help="smoke only: fewer updates than the frozen 1000")
    t.add_argument("--workers", type=int, default=2)
    t.add_argument("--threads", type=int, default=2)
    e = sub.add_parser("export")
    e.add_argument("--variant", required=True)
    e.add_argument("--run", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--limit", type=int, default=0)
    g = sub.add_parser("gate-cf")
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--images", type=int, default=24)
    a = p.parse_args()
    try:
        r = {"train": run_train, "export": run_export, "gate-cf": run_gate_cf}[a.cmd](a)
        if a.cmd == "train":
            print(json.dumps({k: r[k] for k in ("status", "updates", "ema_updates")}), flush=True)
    except BaseException as exc:
        if a.cmd == "train" and a.run.exists():
            oom = type(exc).__name__ == "OutOfMemoryError"
            (a.run / "failure.json").write_text(json.dumps(dict(status="failed", oom=oom, error=repr(exc)[:2000],
                                                                traceback=traceback.format_exc()), indent=2))
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
