"""Standalone gated C3 entrypoint. Importing this module does not stage or launch."""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import math
import random
import resource
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from research import rpsb_detect_admission as parent, rpsb_train as old
from .model import ARMS, RegIR8

SOURCE = "0e16be893a39e59b4a41058b28a86b55e4025fe2"
SEED, STEPS, ITERS = 20261216, 1400, 700
CAP = int(6.6 * 2**30)
GPU_MAX, CPU_MAX, WALL_MAX = 3600, 6000, 5400


def cpu_clock():
    scopes = (resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN))
    return sum(s.ru_utime + s.ru_stime for s in scopes)


def receipt(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def lr(n):
    if n <= 200:
        return 2e-4 * n / 200
    return 2e-6 + .5 * (2e-4 - 2e-6) * (1 + math.cos(math.pi * (n - 200) / 1200))


def float_outputs(v):
    if torch.is_tensor(v):
        return v.float() if v.is_floating_point() else v
    if isinstance(v, (list, tuple)):
        return type(v)(float_outputs(x) for x in v)
    if isinstance(v, dict):
        return {k: float_outputs(x) for k, x in v.items()}
    return v


def setup(root, arm):
    from engine.core import YAMLConfig  # available only once the pinned source has been staged

    cfg_path = root / parent.CONFIG_REL
    cfg = YAMLConfig(str(cfg_path))
    config = json.loads(cfg_path.read_text())
    cfg.yaml_cfg = copy.deepcopy(config)
    for key in cfg.__dict__:
        if not key.startswith("_") and key in config:
            setattr(cfg, key, copy.deepcopy(config[key]))
    cfg.tuning = cfg.resume = None
    tap_set = cfg.yaml_cfg["DINOv3STAs"]["interaction_indexes"]
    if list(tap_set) != [5, 8, 11] or not cfg.yaml_cfg["DINOv3STAs"]["finetune"]:
        raise RuntimeError("The pinned C3 frozen-trunk gradient interface changed")
    native = cfg.model
    cp = root / parent.CHECKPOINT_REL
    if parent.sha256(cp) != parent.EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError("C3 Final100 EMA SHA mismatch")
    ck = torch.load(cp, map_location="cpu", weights_only=False)
    native.load_state_dict(ck["ema"]["module"], strict=True)
    del ck
    torch.manual_seed(SEED)
    net = RegIR8(native, arm).to("cuda").eval()
    return net, cfg


def emit_post(net, cfg, rgb, ir, h, w, candidate_box):
    raw = net(rgb, ir)
    if raw["pred_boxes"].shape != (1, 300, 4) or raw["pred_logits"].shape != (1, 300, 12):
        raise RuntimeError("C3 native output shape changed")
    for k in ("pred_logits","pred_boxes"):
        if not bool(raw[k].isfinite().all()):
            raise RuntimeError(f"nonfinite {k} in native output")
    p = cfg.postprocessor(raw, torch.tensor([[w, h]], device=rgb.device))[0]
    rows = []
    for (x1, y1, x2, y2), label, score in zip(p["boxes"].tolist(), p["labels"].tolist(), p["scores"].tolist()):
        r = candidate_box(label, (x1 / w, y1 / h, x2 / w, y2 / h), score)
        if r is not None:
            rows.append([r.category, *r.xywh, r.confidence])
    return rows


def probe(net, cfg, rgb, ir, left_steps, left_rows):
    """Checks on first TRAIN1400 samples. Does not open H600."""
    from r7_rtdetr import candidate_box
    rgb, ir = rgb[:1], ir[:1]
    net.eval()
    peak_train = torch.cuda.max_memory_reserved()
    # The single held-out format probe is timed from actual training pixels, using
    # the same native FP32 export entry; it is not a scientific score.
    t0 = time.monotonic()
    with torch.no_grad():
        for _ in range(8):
            emit_post(net, cfg, rgb, ir, 1024, 1024, candidate_box)
    torch.cuda.synchronize()
    row_s = (time.monotonic() - t0) / 8
    # C3 native intermediate indexes are consumed by the actual detector.
    captures = []
    def save_tap(_m, _i, output):
        captures.append(output[:, 5:].detach().clone())
    h = net.trunk.blocks[11].register_forward_hook(save_tap)
    try:
        with torch.no_grad():
            net(rgb, ir, enabled=False)
            net(rgb, ir)
    finally:
        h.remove()
    if len(captures) != 2 or torch.equal(*captures):
        raise RuntimeError("learned bridge does not reach the final native RGB patch tap")
    return {"native_fp32_export_sec_per_image": row_s,
            "changed_final_patch_fp32": float((captures[1]-captures[0]).abs().max()),
            "peak_train_reserved_bytes": peak_train, "left_updates": left_steps, "left_rows": left_rows}


def admission_before_updates(net, rgb, ir):
    net.eval()
    stats = {}
    with torch.no_grad():
        for amp in (False, True):
            with torch.autocast("cuda", enabled=amp, dtype=torch.bfloat16):
                r, m = net(rgb, ir, enabled=False), net(rgb, ir)
            for key in ("pred_logits", "pred_boxes"):
                if not torch.equal(r[key], m[key]):
                    raise RuntimeError(f"zero bridge changed native {key}, BF16={amp}")
            stats[f"native_exact_BF16_{amp}"] = True
    return stats


def train(args, out, loader, net, cfg):
    if args.arm != ARMS[0]:
        for prev in ARMS[:ARMS.index(args.arm)]:
            if not (args.run_dir / prev / "trained.json").is_file():
                raise RuntimeError(f"missing earlier trained arm {prev}")
    if len(loader) != ITERS:
        raise RuntimeError("Train1400 must be 700 paired batch-2 updates per epoch")
    criterion = cfg.criterion.to("cuda").train()
    opt = torch.optim.AdamW(net.bridge.parameters(), lr=lr(1), weight_decay=1e-4)
    native_digest = parent.tensor_digest(net.native)
    init = parent.tensor_digest(net.bridge)
    ema = copy.deepcopy(net.bridge).requires_grad_(False).eval()
    if args.arm != "I":
        other = json.loads((args.run_dir / "I" / "trained.json").read_text())
        if other["native_digest"] != native_digest or other["bridge_init"] != init:
            raise RuntimeError("unpaired frozen checkpoint or bridge initialization")
    random.seed(SEED)
    torch.manual_seed(SEED)
    # The original slot-level seed is set by the reused GenLoader each epoch.
    digest = hashlib.sha256()
    stat = {"bridge_init": init, "native_digest": native_digest}
    n, train_s, train_cpu = 0, 0., 0.
    begin = time.monotonic()
    post_init_start = None
    for e in range(2):
        absolute_epoch = 92 + e  # anchored to C3 no-augmentation tail
        loader.set_epoch(absolute_epoch)
        for i, (data, target) in enumerate(loader):
            if tuple(data.shape) != (2, 6, 1024, 1024):
                raise RuntimeError(f"unexpected native paired sample: {data.shape}")
            digest.update(bytes.fromhex(old.batch_digest(data, target)))
            rgb, ir = data[:, :3].to("cuda"), data[:, 3:].to("cuda")
            tensors = [{k: v.cuda() if torch.is_tensor(v) else v for k, v in t.items()} for t in target]
            if n == 0:
                stat.update(admission_before_updates(net, rgb, ir))
                post_init_start = time.monotonic()
            net.train()
            for g in opt.param_groups:
                g["lr"] = lr(n+1)
            t0, c0 = time.monotonic(), cpu_clock()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = net(rgb, ir, tensors)
            with torch.autocast("cuda", enabled=False):
                losses = criterion(float_outputs(pred), tensors, epoch=absolute_epoch, step=i, global_step=n, epoch_step=ITERS)
                loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite native loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.bridge.parameters(), .1, error_if_nonfinite=True)
            if n in (0, 4, 19):
                gn = {k: float(v.grad.norm()) for k, v in net.bridge.named_parameters()}
                stat[f"grads_update_{n+1}"] = gn
                if gn["out.weight"] <= 0 or any(p.grad is not None for p in net.native.parameters()):
                    raise RuntimeError("gradient blocked in bridge or leaked into mother")
                if n == 0 and any(gn[k] != 0 for k in ("q.weight", "k.weight", "v.weight")):
                    raise RuntimeError("gradient reaches donor Q/K/V before zero gate opens")
                if n > 0 and any(gn[k] <= 0 for k in ("q.weight", "k.weight", "v.weight")):
                    raise RuntimeError("gradient does not reach donor Q/K/V after gate opening")
            opt.step()
            n += 1
            decay = .999 * (1 - math.exp(-n/200))
            with torch.no_grad():
                for dst, src in zip(ema.parameters(), net.bridge.parameters()):
                    dst.lerp_(src, 1 - decay)
            norm, loss = float(norm), float(loss)
            train_s += time.monotonic() - t0
            train_cpu += cpu_clock() - c0
            if n % 20 == 0:
                with (out / "updates.jsonl").open("a") as f:
                    f.write(json.dumps(dict(step=n, loss=loss, grad=norm, elapsed=time.monotonic()-begin,
                                            cpu=cpu_clock(), reserved=torch.cuda.max_memory_reserved())) + "\n")
            if n == 20:
                remaining_steps = STEPS * (len(ARMS) - ARMS.index(args.arm)) - n
                remaining_rows = 600 * len(ARMS)
                wall_per = (time.monotonic()-post_init_start)/20
                stat.update(probe(net, cfg, rgb, ir, remaining_steps, remaining_rows))
                # Chiefly real first20 compute; full wall incl. loader/identity + post.
                per = max(train_s/20, wall_per)
                export_per = max(.39, stat["native_fp32_export_sec_per_image"] + .05)
                stat["projected_gpu_seconds"] = (time.monotonic()-begin +
                    1.2*(remaining_steps*per + remaining_rows*export_per + 30))
                stat["projected_cpu_seconds"] = cpu_clock() + 1.2*(remaining_steps*train_cpu/20 + 600.)
                stat["passed"] = (stat["projected_gpu_seconds"] <= args.gpu_remaining_seconds
                    and stat["projected_cpu_seconds"] <= args.cpu_remaining_seconds
                    and torch.cuda.max_memory_reserved() <= CAP)
                receipt(out/"admission20.json", stat)
                if not stat["passed"]:
                    raise RuntimeError("frozen budget projection failed; do not change precision or dosage")
            if n % 20 == 0 and (time.monotonic()-begin > args.gpu_remaining_seconds
                                or cpu_clock() > args.cpu_remaining_seconds
                                or torch.cuda.max_memory_reserved() > CAP):
                raise RuntimeError("hard resource budget exhausted")
    if n != STEPS or parent.tensor_digest(net.native) != native_digest:
        raise RuntimeError("terminal step count or frozen mother changed")
    ds = digest.hexdigest()
    if args.arm != "I" and ds != other["sample_label_digest"]:
        raise RuntimeError("history-paired data stream mismatch")
    cp = out/"bridge-ema.pth"
    torch.save(dict(arm=args.arm, updates=n, mother=parent.EXPECTED_CHECKPOINT_SHA256,
                    module=ema.state_dict()), cp)
    receipt(out/"trained.json", dict(stat, ok=True, arm=args.arm, updates=n,
        sample_label_digest=ds, checkpoint_sha256=parent.sha256(cp), training_s=time.monotonic()-begin,
        cpu_s=cpu_clock(), reserved=torch.cuda.max_memory_reserved()))


def export(args, out, net, cfg):
    """Locked H600 export only. Never writes labels or opens Test1000."""
    from engine.data.transforms import Compose
    from r7_rtdetr import candidate_box
    trained = {}
    for arm in ARMS:
        folder = args.run_dir/arm
        r = json.loads((folder/"trained.json").read_text())
        if not r["ok"] or r["updates"] != STEPS or r["checkpoint_sha256"] != parent.sha256(folder/"bridge-ema.pth"):
            raise RuntimeError(f"unsealed train arm {arm}")
        trained[arm] = r
    if len({r["sample_label_digest"] for r in trained.values()}) != 1:
        raise RuntimeError("paired training streams differ")
    ck = torch.load(args.run_dir/args.arm/"bridge-ema.pth", map_location="cpu", weights_only=True)
    if (ck["arm"], ck["updates"], ck["mother"]) != (args.arm, STEPS, parent.EXPECTED_CHECKPOINT_SHA256):
        raise RuntimeError("wrong bridge EMA identity")
    net.bridge.load_state_dict(ck["module"], strict=True)
    post = cfg.postprocessor
    if post.num_classes != 12 or post.num_top_queries != 300 or post.deploy_mode or not post.use_focal_loss:
        raise RuntimeError("C3 native postprocessor contract changed")
    val = cfg.yaml_cfg["val_dataloader"]["dataset"]
    img = parent.project_path(val["img_folder"], args.root)
    annotation = parent.project_path(val["ann_file"], args.root)
    ops = [o for o in val["transforms"]["ops"] if o["type"] != "Normalize"] + [{"type": "StackIR"}]
    ds = parent.PairedCocoDataset(str(img), str(annotation), Compose(ops, policy=None), str(img.parent/"infrared"))
    manifest = args.root/".e02-split/multimodal_val_30.txt"
    from pathlib import PureWindowsPath
    expected = {PureWindowsPath(s.strip()).stem for s in manifest.read_text(encoding="utf-8-sig").splitlines() if s.strip()}
    stems = [Path(ds.coco.loadImgs(k)[0]["file_name"]).stem for k in ds.ids]
    if len(ds) != 600 or len(expected) != 600 or set(stems) != expected:
        raise RuntimeError("wrong signed H600 filename set")
    net.eval()
    rows, started = {}, time.monotonic()
    with torch.inference_mode():
        for i, stem in enumerate(stems):
            data, meta = ds[i]
            x = data.as_subclass(torch.Tensor).unsqueeze(0).to("cuda")
            if tuple(x.shape) != (1, 6, 1024, 1024):
                raise RuntimeError("wrong C3 export native shape")
            native_size = ds.coco.loadImgs(ds.ids[i])[0]
            w, h = int(native_size["width"]), int(native_size["height"])
            if tuple(map(int, meta["orig_size"].tolist())) != (w, h):
                raise RuntimeError("C3 native export geometry mismatch")
            rows[stem] = emit_post(net, cfg, x[:, :3], x[:, 3:], h, w, candidate_box)
            if (i+1) % 32 == 0 and (time.monotonic()-started > args.gpu_remaining_seconds
                    or cpu_clock() > args.cpu_remaining_seconds or torch.cuda.max_memory_reserved() > CAP):
                raise RuntimeError("hard H600 export resource limit exhausted")
    cp = out/"candidates.json.gz"
    with gzip.open(cp, "wt", encoding="utf-8") as f:
        json.dump(rows, f, allow_nan=False)
    receipt(out/"exported.json", dict(ok=True, arm=args.arm, split="H600", images=len(rows),
        checkpoint_sha256=trained[args.arm]["checkpoint_sha256"], candidate_sha256=parent.sha256(cp),
        precision="fp32", raw_topk=300, nms=False, shape=[1024,1024], elapsed=time.monotonic()-started, cpu_s=cpu_clock(),
        reserved=torch.cuda.max_memory_reserved()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--phase", choices=("train", "export-h600"), required=True)
    p.add_argument("--gpu-remaining-seconds", type=float, required=True)
    p.add_argument("--cpu-remaining-seconds", type=float, required=True)
    p.add_argument("--authorized-execution", action="store_true")
    a = p.parse_args()
    if not a.authorized_execution:
        p.error("Formal GPU compute is not authorized by the CPU preparation handoff")
    if not 0 < a.gpu_remaining_seconds <= GPU_MAX or not 0 < a.cpu_remaining_seconds <= CPU_MAX:
        p.error("pass the remaining cumulative seconds, not the original budget on each arm")
    start = time.monotonic()
    a.root = a.root.resolve()
    out = a.run_dir/(a.arm if a.phase=="train" else f"{a.arm}-h600")
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if torch.cuda.device_count() != 1 or "5050" not in torch.cuda.get_device_name(0) or not torch.cuda.is_bf16_supported():
        raise RuntimeError("requires the authorized single RTX 5050 BF16 execution environment")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_per_process_memory_fraction(CAP / torch.cuda.get_device_properties(0).total_memory)
    loader, _, _ = old.build_data(a.root, out, SimpleNamespace(workers=2 if a.phase=="train" else 0, smoke_images=0))
    net, cfg = setup(a.root, a.arm)
    a.gpu_remaining_seconds -= time.monotonic()-start
    if a.gpu_remaining_seconds <= 0:
        raise RuntimeError("setup consumed the remaining budget")
    (train if a.phase=="train" else lambda a,o,l,m,c: export(a,o,m,c))(a,out,loader,net,cfg)
    receipt(out/"receipt.json", dict(status="complete", wall_s=time.monotonic()-start, cpu_s=cpu_clock(),
                                    peak_reserved_bytes=torch.cuda.max_memory_reserved()))


if __name__ == "__main__":
    main()
