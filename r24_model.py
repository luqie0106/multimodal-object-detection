"""Frozen ResNet18 RGB features and the two independent R24 heads."""
from contextlib import nullcontext
import hashlib
import inspect
import json
from pathlib import Path
import os
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18
from torchvision.ops import roi_align, generalized_box_iou_loss

from r24_data import crop_extent, from_crop, geometry, read, save, sha, to_crop


def atomic_torch(path, value):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    torch.save(value, tmp); os.replace(tmp, p)


def load_torch(path, device="cpu"):
    # Only our own research checkpoints, containing optimizer/RNG state.
    return torch.load(path, map_location=device, weights_only=False)


class FrozenFeatures(nn.Module):
    def __init__(self, cfg, test_weights=False):
        super().__init__()
        if cfg["backbone"] != "resnet18":
            raise ValueError("R24 freezes ResNet18; no implicit backbone substitution")
        torch.manual_seed(cfg["seed"])
        backbone = resnet18(weights=None)
        if not test_weights:
            p = Path(cfg["weight_path"])
            if not p.is_file():
                raise FileNotFoundError(f"Explicit pretrained weight required: {p}; official source {cfg['weight_url']}")
            if sha(p) != cfg["weight_sha256"]:
                raise ValueError("Pretrained checkpoint full SHA256 mismatch")
            backbone.load_state_dict(load_torch(p), strict=True)
        self.layers = nn.ModuleList([nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool, backbone.layer1), backbone.layer2])
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, x, arch):
        x = self.layers[0](x)
        if arch == "A":
            x = self.layers[1](x)
        # Fixed channel reduction permits immutable reusable caches (not a randomly initialized trainable projection).
        n, c, h, w = x.shape
        return x.reshape(n, 32, c // 32, h, w).mean(2)


def crop_tensor(image, record, cfg, arch):
    opts = np.asarray(record["options"] if arch == "A" else [record["anchor"]], dtype=float)
    extent = crop_extent(opts, cfg["context"])
    pixel_extent = extent * np.tile(image.size, 2)
    crop = image.transform((cfg["crop_size"], cfg["crop_size"]), Image.Transform.EXTENT,
                           tuple(pixel_extent), Image.Resampling.BILINEAR, fillcolor=(0, 0, 0))
    x = torch.from_numpy(np.array(crop, copy=True)).permute(2, 0, 1).float() / 255
    x = (x - torch.tensor([.485, .456, .406])[:, None, None]) / torch.tensor([.229, .224, .225])[:, None, None]
    mapped = to_crop(opts, extent, cfg["crop_size"])
    assert np.max(np.abs(from_crop(mapped, extent, cfg["crop_size"]) - opts) * np.tile(image.size, 2)) < 1
    if arch == "B":
        x1, y1, x2, y2 = mapped[0]; w, h = x2-x1, y2-y1
        # Horizontal edges use the same output shape; explicit edge id is carried by the head position.
        mapped = np.asarray([[x1-.1*w, y1, x1+.1*w, y2], [x1, y1-.1*h, x2, y1+.1*h],
                             [x2-.1*w, y1, x2+.1*w, y2], [x1, y2-.1*h, x2, y2+.1*h]])
    return x, mapped


@torch.no_grad()
def extract_image(backbone, image, records, cfg, arch, device):
    visual = []
    start = time.monotonic()
    for left in range(0, len(records), cfg["crop_batch"]):
        batch = records[left:left+cfg["crop_batch"]]
        crops, rois = [], []
        for i, r in enumerate(batch):
            crop, xy = crop_tensor(image, r, cfg, arch)
            crops.append(crop)
            rois.append(torch.tensor(np.c_[np.full(len(xy), i), xy], dtype=torch.float32, device=device))
        x = torch.stack(crops).to(device)
        ctx = torch.autocast("cuda", dtype=torch.float16) if str(device).startswith("cuda") else nullcontext()
        with ctx:
            fmap = backbone(x, arch)
        # Float32 RoIAlign avoids mixed dtype ambiguity across torchvision releases.
        v = roi_align(fmap.float(), torch.cat(rois), output_size=(7, 7) if arch == "A" else (4, 16),
                      spatial_scale=1/8 if arch == "A" else 1/4, aligned=True, sampling_ratio=2).cpu().half()
        offset = 0
        for r in batch:
            count = len(r["options"]) if arch == "A" else 4
            item = v[offset:offset+count]; offset += count
            if arch == "A" and count < 9:
                # Pad visual group with last option for well-defined group-level donor transfers; mask excludes padding.
                item = torch.cat([item, item[-1:].expand(9-count, -1, -1, -1)])
            visual.append(item)
        if str(device).startswith("cuda") and torch.cuda.max_memory_reserved() > cfg["reserved_gib_limit"] * 1024**3:
            raise RuntimeError("Feature extraction exceeded reserved VRAM limit; lower crop batch and rerun Smoke")
    return torch.stack(visual), time.monotonic()-start


def extract(cfg, arch, data_root, device, check_budget=lambda: None, test_weights=False):
    manifest = read(data_root / "manifest.json")
    weight_hash = "TEST-RANDOM-NOT-PERFORMANCE" if test_weights else sha(cfg["weight_path"])
    feature_code = hashlib.sha256("\n".join(inspect.getsource(fn) for fn in (FrozenFeatures,crop_tensor,extract_image)).encode()).hexdigest()
    identity = dict(config=cfg, data_sha256=sha(data_root/"manifest.json"), arch=arch, weight_sha256=weight_hash,feature_code_sha256=feature_code,
                    precision="cuda-amp-fp16-roialign-fp32" if str(device).startswith("cuda") else "cpu-fp32")
    version = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    cache = data_root.parent / (data_root.name + "-features-" + arch) / version
    cache.mkdir(parents=True, exist_ok=True)
    meta_path = cache / "index.json"
    index = read(meta_path) if meta_path.exists() else dict(identity=identity, shards={})
    assert index["identity"] == identity, "Feature cache identity mismatch"
    used_bytes = sum(p.stat().st_size for p in Path(cfg["cache_root"]).rglob("*.pt"))
    backbone = FrozenFeatures(cfg, test_weights=test_weights).to(device)
    for stem in manifest["train"] + manifest["holdout"]:
        check_budget()
        output = cache / (stem + ".pt")
        if stem in index["shards"]:
            assert output.is_file() and sha(output) == index["shards"][stem]["sha256"], output
            continue
        source = manifest["images"][stem]
        assert sha(source) == manifest["inputs"][source], "RGB data changed"
        record_path = data_root/"records"/(stem+".json")
        assert sha(record_path) == manifest["record_sha256"][stem]
        records = read(record_path)
        if not records:
            raise ValueError(f"Empty record shard {stem}")
        with Image.open(source) as image:
            visual, seconds = extract_image(backbone, image.convert("RGB"), records, cfg, arch, device)
        geos, masks, options, targets, pos, qs, descriptors = [], [], [], [], [], [], []
        for r in records:
            n = len(r["options"])
            opts = torch.tensor(r["options"], dtype=torch.float32)
            geo = torch.from_numpy(geometry(r, manifest["dims"][stem]))
            if n < 9:
                opts = torch.cat([opts, opts[-1:].expand(9-n, -1)])
                geo = torch.cat([geo, geo[-1:].expand(9-n, -1)])
            geos.append(geo); options.append(opts); masks.append(torch.arange(9) < n)
            targets.append(r.get("target", r["anchor"])); pos.append(r.get("positive", False))
            q = r.get("quality", [0.] * n); qs.append(q + [0.] * (9-n))
            wh = np.asarray(r["anchor"])[2:] - np.asarray(r["anchor"])[:2]
            side = np.sqrt(np.prod(wh * np.asarray(manifest["dims"][stem])))
            descriptors.append(dict(stem=stem, scene=r["scene"], category=r["category"],
                                    band=0 if side<32 else 1 if side<96 else 2))
        payload = dict(visual=visual, geo=torch.stack(geos), options=torch.stack(options), mask=torch.stack(masks),
                       target=torch.tensor(targets, dtype=torch.float32), positive=torch.tensor(pos),
                       quality=torch.tensor(qs, dtype=torch.float32), descriptors=descriptors)
        old_size=output.stat().st_size if output.exists() else 0
        atomic_torch(output, payload)
        used_bytes += output.stat().st_size-old_size
        index["shards"][stem] = dict(sha256=sha(output), groups=len(records), seconds=seconds, bytes=output.stat().st_size)
        save(meta_path, index)
        if used_bytes > cfg["cache_gib_limit"] * 1024**3:
            raise RuntimeError("Feature disk budget exceeded; keep shards and report, do not reduce image quality")
    del backbone
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return cache


class Head(nn.Module):
    def __init__(self, arch, mode):
        super().__init__()
        self.arch, self.mode = arch, mode
        self.has_visual, self.has_geo = mode != "G", mode != "I"
        if arch == "A":
            size = (32*7*7 if self.has_visual else 0) + (20 if self.has_geo else 0)
            self.net = nn.Sequential(nn.Linear(size, 128), nn.ReLU(), nn.Linear(128, 10))
        else:
            if self.has_visual:
                self.edge = nn.Sequential(nn.Conv2d(32, 16, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(16*4*16, 32), nn.ReLU())
            size = (4*32 if self.has_visual else 0) + (20 if self.has_geo else 0)
            self.net = nn.Sequential(nn.Linear(size, 128), nn.ReLU(), nn.Linear(128, 4))
            nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, visual, geo):
        features = []
        if self.has_visual:
            if self.arch == "A":
                features.append(visual.float().flatten(2))
            else:
                n = len(visual)
                features.append(self.edge(visual.float().flatten(0, 1)).reshape(n, -1))
        if self.has_geo:
            features.append(geo if self.arch == "A" else geo[:, 0])
        return self.net(torch.cat(features, -1))


def corrected(anchor, raw, cfg):
    wh = (anchor[:, 2:] - anchor[:, :2]).repeat(1, 2)
    xy = (anchor + torch.tanh(raw) * cfg["residual_bound"] * cfg["residual_k"] * wh).clamp(0, 1)
    valid = ((xy[:, 2:] - xy[:, :2]) > 0).all(1)
    return torch.where(valid[:, None], xy, anchor), ~valid


def loss(head, batch, cfg):
    logits = head(batch["visual"], batch["geo"])
    if head.arch == "A":
        thresholds = torch.arange(50, 100, 5, device=logits.device) / 100
        target = (batch["quality"][..., None] >= thresholds).float()
        values = F.binary_cross_entropy_with_logits(logits, target, reduction="none").mean(-1)
        return (values * batch["mask"]).sum() / batch["mask"].sum()
    anchor = batch["options"][:, 0]
    target = batch["target"]
    wh = (anchor[:, 2:] - anchor[:, :2]).repeat(1, 2).clamp_min(1e-6)
    pos = batch["positive"]
    raw_rel = torch.tanh(logits) * cfg["residual_bound"]
    desired = ((target-anchor) / wh).clamp(-cfg["residual_bound"], cfg["residual_bound"])
    xy, _ = corrected(anchor, logits, cfg)
    desired = torch.where(pos[:,None],desired,torch.zeros_like(desired))
    per_sample = F.smooth_l1_loss(raw_rel,desired,reduction="none").mean(1)
    if pos.any():
        per_sample = per_sample.clone()
        per_sample[pos] += generalized_box_iou_loss(xy[pos],target[pos],reduction="none")
    return per_sample.mean()


@torch.no_grad()
def refine(head, visual, geo, options, mask, cfg):
    """No GT parameters: unchanged candidate identity/order is the caller's contract."""
    if head is None:
        return options[:, 0].clone(), dict(identity=len(options), invalid=0)
    raw = head(visual, geo)
    if head.arch == "A":
        quality = raw.sigmoid().mean(-1).masked_fill(~mask, -float("inf"))
        chosen = quality.argmax(1)  # torch argmax picks index0 on ties: identity.
        xy = options[torch.arange(len(options), device=options.device), chosen]
        return xy, dict(identity=int((chosen == 0).sum()), invalid=0)
    xy, invalid = corrected(options[:, 0], raw, cfg)
    return xy, dict(identity=int((xy == options[:, 0]).all(1).sum()), invalid=int(invalid.sum()))
