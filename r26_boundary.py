"""Trainable stride-2 RGB boundary distributions. One residual definition for labels and deployment."""
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18
from torchvision.ops import generalized_box_iou_loss

from e05_competition_eval import Box, valid_box
from r24_data import read, save, sha, unpack, write_predictions, crop_extent, to_crop, from_crop
from r24_model import atomic_torch, load_torch
from r26_data import visual_donors

MODES = ("Geometry", "Image-aware", "Image-shuffle")
SIGNS = (-1., -1., 1., 1.)


def pair_iou(a, b):
    inter = (torch.minimum(a[:, 2:], b[:, 2:]) - torch.maximum(a[:, :2], b[:, :2])).clamp_min(0).prod(1)
    area = (a[:, 2:] - a[:, :2]).clamp_min(0).prod(1) + (b[:, 2:] - b[:, :2]).clamp_min(0).prod(1)
    return inter / (area - inter).clamp_min(1e-12)


def buckets(target, bound, count):
    """Target and decoded residual have SAME outward-normal, anchor-wh units; no hidden k."""
    step = 2 * bound / (count - 1)
    t = target.clamp(-bound, bound)
    index = ((t + bound) / step).round().long().clamp(0, count-1)
    fine = (t - (-bound + index * step)) / step
    return index, fine


def decode(logits, offsets, bound):
    count = logits.shape[-1]
    step = 2 * bound / (count - 1)
    index = logits.argmax(-1)
    fine = offsets.tanh().gather(-1, index[..., None]).squeeze(-1) * .5
    return (-bound + index * step + fine * step).clamp(-bound, bound)


def apply_residual(anchor, residual):
    wh = (anchor[:, 2:] - anchor[:, :2]).repeat(1, 2)
    xy = (anchor + residual * anchor.new_tensor(SIGNS) * wh).clamp(0, 1)
    valid = (xy[:, 2:] > xy[:, :2]).all(1)
    return torch.where(valid[:, None], xy, anchor)


def edge_grid(cfg, device, dtype):
    """All four edges: tangent increases along side, normal increases OUTWARD; grid (T,N,xy)."""
    t = torch.linspace(0, 1, cfg["tangent_samples"], device=device, dtype=dtype)
    n = torch.linspace(-cfg["bound"], cfg["bound"], cfg["normal_bins"], device=device, dtype=dtype)
    tt, nn_ = torch.meshgrid(t, n, indexing="ij")
    # Anchor occupies centered 1/context of the crop. grid_sample align_corners=False uses pixel centers.
    def unit(v):
        return (v - .5) * (2 / cfg["context"])
    grids = [torch.stack([unit(-nn_), unit(tt)], -1),
             torch.stack([unit(tt), unit(-nn_)], -1),
             torch.stack([unit(1 + nn_), unit(tt)], -1),
             torch.stack([unit(tt), unit(1 + nn_)], -1)]
    return torch.stack(grids)


class BoundaryHead(nn.Module):
    def __init__(self, cfg, mode, initialize=True):
        super().__init__()
        self.cfg, self.mode = cfg["B"], mode
        self.visual = mode != "Geometry"
        if self.visual:
            net = resnet18(weights=None)
            if initialize:
                assert sha(cfg["weight_path"]) == cfg["weight_sha256"]
                net.load_state_dict(load_torch(cfg["weight_path"]), strict=True)
            # Remove maxpool: official conv1 + layer1 weights now maintain stride2 spatial detail.
            self.backbone = nn.Sequential(net.conv1, net.bn1, net.relu, net.layer1)
            self.project = nn.Conv2d(64, 32, 1)  # learned, all 64 channels available
            self.profile = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1), nn.ReLU())
            self.context = nn.Sequential(nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(64*4, 32), nn.ReLU())
        self.geo = nn.Sequential(nn.Linear(18, 32), nn.ReLU())
        channels = 32 + 4 + 1 + (32 + 32 if self.visual else 0)
        self.edge = nn.Sequential(nn.Conv1d(channels, 64, 1), nn.ReLU(), nn.Conv1d(64, 2, 1))
        self.position = nn.Parameter(torch.zeros(4, self.cfg["normal_bins"]))
        # Position bias favors identity only as initialization, not an enforced candidate replacement.
        with torch.no_grad():
            self.position[:, self.cfg["normal_bins"] // 2] = 1
        self.keep = nn.Sequential(nn.Linear(32 + (32 if self.visual else 0) + 8, 64), nn.ReLU(), nn.Linear(64, 1))

    def train(self, mode=True):
        super().train(mode)
        # Stable pretrained BN statistics with small crops; affine and all convolution weights train.
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        return self

    def forward(self, image, geo):
        b = len(geo); bins = self.cfg["normal_bins"]
        g = self.geo(geo)
        token = [g[:, None, :, None].expand(-1, 4, -1, bins),
                 torch.eye(4, device=g.device)[None, :, :, None].expand(b, -1, -1, bins),
                 torch.linspace(-1,1,bins,device=g.device)[None,None,None,:].expand(b,4,1,-1)]
        context = []
        if self.visual:
            fmap = self.backbone(image)
            ctx = self.context(fmap); context = [ctx]
            fmap = self.project(fmap)
            grid = edge_grid(self.cfg, fmap.device, fmap.dtype).repeat(b, 1, 1, 1)
            side = F.grid_sample(fmap.repeat_interleave(4, 0), grid, align_corners=False, padding_mode="zeros")
            side = self.profile(side).mean(2).reshape(b, 4, 32, bins)
            token += [side, ctx[:, None, :, None].expand(-1, 4, -1, bins)]
        raw = self.edge(torch.cat(token, 2).reshape(b*4, -1, bins)).reshape(b, 4, 2, bins)
        logits, offset = raw[:, :, 0].float() + self.position, raw[:, :, 1].float()
        residual = decode(logits, offset, self.cfg["bound"])
        entropy = -(logits.softmax(-1) * logits.log_softmax(-1)).sum(-1)
        gate = self.keep(torch.cat([g, *context, residual.detach(), entropy.detach()], 1)).squeeze(1)
        return logits, offset, residual, gate


def boundary_loss(model, batch):
    logits, offset, residual, gate = model(batch["image"], batch["geo"])
    cfg = model.cfg
    anchor, target = batch["anchor"], batch["target"]
    wh = (anchor[:, 2:] - anchor[:, :2]).repeat(1, 2).clamp_min(1e-6)
    desired = (target - anchor) / wh * anchor.new_tensor(SIGNS)
    desired = torch.where(batch["positive"][:, None], desired, torch.zeros_like(desired))
    index, fine = buckets(desired, cfg["bound"], cfg["normal_bins"])
    ce = F.cross_entropy(logits.flatten(0, 1), index.flatten())
    fine_pred = offset.tanh().gather(-1, index[..., None]).squeeze(-1) * .5
    fine_loss = F.smooth_l1_loss(fine_pred, fine, beta=.1)
    proposal = apply_residual(anchor, residual)
    actual = (proposal - anchor) / wh * anchor.new_tensor(SIGNS)
    continuous = F.smooth_l1_loss(actual / cfg["bound"], desired.clamp(-cfg["bound"], cfg["bound"]) / cfg["bound"], beta=.1)
    pos = batch["positive"]
    giou = generalized_box_iou_loss(proposal[pos], target[pos], reduction="mean") if pos.any() else proposal.sum()*0
    beneficial = pos & (pair_iou(proposal.detach(), target) > pair_iou(anchor, target) + cfg["gain_target_epsilon"])
    gate_loss = F.binary_cross_entropy_with_logits(gate, beneficial.float())
    return ce + fine_loss + continuous + giou + gate_loss


@torch.no_grad()
def refine(model, batch):
    _, _, residual, gate = model(batch["image"], batch["geo"])
    proposal = apply_residual(batch["anchor"], residual)
    take = gate.sigmoid() > model.cfg["keep_threshold"]
    return torch.where(take[:, None], proposal, batch["anchor"]), proposal, take


def jitter(target, rng, cfg):
    """Predeclared center/log-size + fine-edge mixture. No empirical H600 scales or labels."""
    target = np.asarray(target)
    wh = target[2:] - target[:2]; center = (target[:2] + target[2:]) / 2
    scale = rng.choice(cfg["jitter_scales"])
    dc = np.clip(rng.laplace(0, scale, 2), -cfg["jitter_center_clip"], cfg["jitter_center_clip"])
    ds = np.clip(rng.laplace(0, scale, 2), -cfg["jitter_logsize_clip"], cfg["jitter_logsize_clip"])
    new_wh = wh * np.exp(ds); c = center + dc * wh
    xy = np.r_[c-new_wh/2, c+new_wh/2]
    xy += np.clip(rng.laplace(0, scale*cfg["fine_edge_scale_fraction"], 4), -.04, .04) * np.tile(wh, 2)
    xy = np.clip(xy, 0, 1)
    return xy if np.all(xy[2:] > xy[:2]) else target.copy()


def crop(image, anchor, cfg, native_size=None):
    extent = crop_extent([anchor], cfg["context"])
    mapped = to_crop([anchor], extent, cfg["crop_size"])
    assert np.max(np.abs(from_crop(mapped, extent, cfg["crop_size"])-anchor)) < 1e-6
    pixels = tuple(extent * np.tile(image.size, 2))
    size = (cfg["crop_size"],)*2
    im = image.transform(size if native_size is None else native_size, Image.Transform.EXTENT, pixels,
                         Image.Resampling.BILINEAR, fillcolor=(0, 0, 0))
    if native_size is not None:
        im = im.resize(size,Image.Resampling.BILINEAR)
    x = torch.from_numpy(np.array(im, copy=True)).permute(2, 0, 1).float()/255
    return (x - x.new_tensor([.485,.456,.406])[:,None,None]) / x.new_tensor([.229,.224,.225])[:,None,None]


class OnlineRows(Dataset):
    def __init__(self, cfg, root, partition, mode, epoch=0):
        self.cfg, self.mode, self.partition, self.epoch = cfg, mode, partition, epoch
        self.man = read(Path(root) / "data/manifest.json")
        if partition == "holdout":
            bank = unpack(read(Path(root) / "data/baseline.json.gz"))
            self.records = [dict(stem=s, scene=self.man["scenes"][s], category=b.category,
                                 candidate_id=j, anchor=list(b.xyxy)) for s in self.man["holdout"] for j,b in enumerate(bank[s])]
        else:
            self.records = [r for r in read(Path(root) / "data/train_objects.json") if r["partition"] == partition]
        self.by_stem = {}
        if partition != "holdout":
            for r in self.records:
                self.by_stem.setdefault(r["stem"], []).append(r)
        self.donors = visual_donors(self.records, self.man["dims"], cfg["seed"]) if mode == "Image-shuffle" else None
        from r26_data import band
        self.donor_cross_band = sum(band(r.get("anchor",r.get("target")),self.man["dims"][r["stem"]]) !=
                                   band(self.records[j].get("anchor",self.records[j].get("target")),self.man["dims"][self.records[j]["stem"]])
                                   for r,j in zip(self.records,self.donors)) if self.donors else 0

    def __len__(self):
        if self.partition == "train":
            return self.cfg["B"]["samples_per_epoch"]
        return len(self.records) * (self.cfg["B"]["validation_repeats"] if self.partition == "val" else 1)

    @lru_cache(maxsize=8)
    def image(self, stem):
        with Image.open(self.man["images"][stem]) as im:
            return im.convert("RGB")

    def sample(self, r, rng):
        if self.partition == "holdout":
            return np.asarray(r["anchor"], np.float32), r["category"], True, False
        anchor = jitter(r["target"], rng, self.cfg["B"])
        category, positive, fallback = r["category"], True, False
        if rng.random() < self.cfg["B"]["negative_fraction"]:
            from r9_cpu.util import iou_matrix
            # Alternate background and wrong-class identity supervision; test against ALL same-class GT.
            peers = self.by_stem[r["stem"]]
            background = rng.random() < .5
            if background:
                wh = anchor[2:]-anchor[:2]
                for _ in range(200):
                    lo = rng.uniform(0, np.maximum(1-wh,0), 2)
                    box = np.r_[lo,lo+wh]
                    gx = np.asarray([q["target"] for q in peers if q["category"] == category]).reshape(-1,4)
                    if iou_matrix(box[None],gx).max(initial=0) < .1:
                        anchor = box
                        break
                else:
                    # A near-full-image object has no valid same-size background position.
                    # Retain this negative slot using the already-defined wrong-class branch;
                    # never weaken IoU<.1, resize the box, drop the sample, or change keep supervision.
                    fallback = True
            if fallback or not background:
                choices = []
                for c in range(12):
                    gx = np.asarray([q["target"] for q in peers if q["category"] == c]).reshape(-1,4)
                    if c != category and iou_matrix(anchor[None],gx).max(initial=0) < .1:
                        choices.append(c)
                if not choices:
                    raise ValueError("Cannot construct wrong-class negative")
                category = int(rng.choice(choices))
            positive = False
        return anchor.astype(np.float32), category, positive, fallback

    def __getitem__(self, i):
        offset = self.epoch * 1000003 if self.partition == "train" else 900000007
        rng = np.random.default_rng(self.cfg["seed"] + offset + i)
        j = int(rng.integers(len(self.records))) if self.partition == "train" else i % len(self.records)
        r = self.records[j]
        anchor, category, positive, fallback = self.sample(r, rng)
        wh = anchor[2:] - anchor[:2]
        geo = np.r_[np.log1p(wh*np.asarray(self.man["dims"][r["stem"]]))/10, anchor, np.eye(12)[category]].astype(np.float32)
        if self.mode == "Geometry":
            x = torch.zeros(3, 1, 1)
        else:
            dr, da = r, anchor
            if self.donors is not None:
                dr = self.records[self.donors[j]]
                # Independent donor perturbation: reusing recipient jitter would leak its target residual.
                da, _, _, _ = self.sample(dr, np.random.default_rng(self.cfg["seed"] + offset + i + 2000000011))
            # Both real/shuffled crops traverse the same recipient-native-size resampling path.
            native = tuple(np.maximum(1,np.rint(wh*np.asarray(self.man["dims"][r["stem"]])*self.cfg["B"]["context"])).astype(int))
            x = crop(self.image(dr["stem"]), da, self.cfg["B"], native_size=native)
        target = np.asarray(r.get("target", anchor), np.float32) if positive else anchor.copy()
        return dict(image=x, geo=torch.from_numpy(geo), anchor=torch.from_numpy(anchor),
                    target=torch.from_numpy(target), positive=torch.tensor(positive), row=torch.tensor(j),
                    negative_fallback=torch.tensor(fallback))


def loader(rows, cfg, device):
    return DataLoader(rows, batch_size=cfg["B"]["batch_size"], shuffle=False, num_workers=cfg["B"]["workers"],
                      pin_memory=device == "cuda", persistent_workers=False)


def move(batch, device):
    return {k: v.to(device) for k,v in batch.items()}


def optimizer_step(model, optimizer, scaler):
    """Clip only finite unscaled gradients; let AMP perform its documented overflow skip/backoff."""
    scaler.unscale_(optimizer)
    finite = all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
    old_scale = scaler.get_scale()
    if finite:
        nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
    elif not scaler.is_enabled():
        raise FloatingPointError("Nonfinite FP32 gradient")
    scaler.step(optimizer); scaler.update()
    if not finite and scaler.get_scale() >= old_scale:
        raise FloatingPointError("AMP overflow did not lower the loss scale")
    return not finite


def train(cfg, root, mode, device="cuda"):
    root = Path(root); case = root / "B/cases" / mode; case.mkdir(parents=True, exist_ok=True)
    if (case / "train.json").exists():
        return
    torch.manual_seed(cfg["seed"])
    model = BoundaryHead(cfg, mode).to(device)
    backbone = list(model.backbone.parameters()) if model.visual else []
    ids = {id(p) for p in backbone}
    opt = torch.optim.AdamW([dict(params=backbone, lr=cfg["B"]["backbone_lr"]),
                            dict(params=[p for p in model.parameters() if id(p) not in ids], lr=cfg["B"]["lr"])],
                           weight_decay=cfg["B"]["weight_decay"])
    scaler = torch.cuda.amp.GradScaler(enabled=device == "cuda")
    start, history = 0, []
    if (case / "last.pt").exists():
        ck = load_torch(case / "last.pt", device)
        assert ck["config"] == cfg and ck["mode"] == mode
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"]); scaler.load_state_dict(ck["scaler"])
        start, history = ck["epoch"], ck["history"]
    begin = time.monotonic()
    rows = OnlineRows(cfg, root, "train", mode, start)
    for ep in range(start, cfg["B"]["epochs"]):
        torch.manual_seed(cfg["seed"]+ep)
        rows.epoch = ep
        model.train(); total, n, fallbacks, overflow_skips, applied = 0., 0, 0, 0, 0
        for batch in loader(rows, cfg, device):
            batch = move(batch, device); opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16) if device == "cuda" else nullcontext():
                loss = boundary_loss(model, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite R26 boundary loss")
            scaler.scale(loss).backward()
            skipped = optimizer_step(model,opt,scaler)
            overflow_skips += int(skipped); applied += int(not skipped)
            if skipped:
                print(dict(event="amp_overflow_skip",epoch=ep+1,batch_examples_seen=n,loss_scale=scaler.get_scale()),flush=True)
            total += float(loss)*len(batch["geo"]); n += len(batch["geo"])
            fallbacks += int(batch["negative_fallback"].sum())
            if device == "cuda" and torch.cuda.max_memory_reserved() > cfg["reserved_gib_limit"] * 2**30:
                raise RuntimeError("R26 B exceeded reserved memory budget")
        if not applied:
            raise FloatingPointError("No finite optimizer update in the epoch")
        history.append(dict(epoch=ep+1, loss=total/n, examples=n, impossible_background_to_wrongclass=fallbacks,
                            amp_overflow_skips=overflow_skips, optimizer_updates=applied,loss_scale=scaler.get_scale()))
        print(history[-1], flush=True)
        atomic_torch(case / "last.pt", dict(model=model.state_dict(), optimizer=opt.state_dict(), scaler=scaler.state_dict(),
                     epoch=ep+1, history=history, config=cfg, mode=mode))
    atomic_torch(case / "model.pt", dict(model=model.state_dict(), config=cfg, mode=mode, epoch=cfg["B"]["epochs"]))
    save(case / "train.json", dict(mode=mode, history=history, seconds=time.monotonic()-begin, weight_sha256=sha(case / "model.pt"),
         selection="fixed final epoch; no H600 or internal-val checkpoint selection", exit_code=0,
         data_manifest_sha256=sha(root / "data/manifest.json"), model_source_sha256=sha(__file__),
         shuffle_cross_band_objects=rows.donor_cross_band,
         torch_version=torch.__version__, config=cfg,
         peak_reserved_bytes=torch.cuda.max_memory_reserved() if device == "cuda" else 0))


def residual_metrics(anchor, target, pred, positive, cfg):
    mask = positive.bool()
    a, t, p = anchor[mask], target[mask], pred[mask]
    wh = (a[:, 2:]-a[:, :2]).repeat(1, 2)
    y, h = (t-a)/wh, (p-a)/wh
    denom = ((y-y.mean(0))**2).sum()
    sign = y.abs() > 1e-4
    q0, q1 = pair_iou(a, t), pair_iou(p, t)
    delta = q1-q0; high = q0 >= cfg["high_iou_anchor"]
    return dict(n=len(a), r2=float(1-(y-h).square().sum()/denom.clamp_min(1e-12)),
                r2_per_edge=(1-(y-h).square().sum(0)/(y-y.mean(0)).square().sum(0).clamp_min(1e-12)).tolist(),
                direction_accuracy=float((y[sign].sign()==h[sign].sign()).float().mean()),
                direction_per_edge=[float((y[:,e][sign[:,e]].sign()==h[:,e][sign[:,e]].sign()).float().mean()) for e in range(4)],
                mean_abs_pred=float(h.abs().mean()), median_abs_pred=float(h.abs().median()),
                mean_abs_need=float(y.abs().mean()), median_abs_need=float(y.abs().median()),
                rms_ratio=float(h.square().mean().sqrt()/y.square().mean().sqrt().clamp_min(1e-12)),
                per_edge_mae_ratio=((y-h).abs().mean(0)/y.abs().mean(0).clamp_min(1e-12)).tolist(),
                high_anchor_count=int(high.sum()), high_anchor_mean_iou_gain=float(delta[high].mean()) if high.any() else None,
                mean_iou_gain=float(delta.mean()), improved=int((delta>1e-6).sum()), worsened=int((delta < -1e-6).sum()),
                improved_rate=float((delta>1e-6).float().mean()), worsened_rate=float((delta < -1e-6).float().mean()),
                unchanged=int((delta.abs()<=1e-6).sum()), need_outside_bound=float((y.abs()>cfg["bound"]).float().mean()),
                negative_changed=int(((pred[~mask]-anchor[~mask]).abs().sum(1)>1e-7).sum()))


@torch.no_grad()
def infer(cfg, root, mode, partition="val", device="cuda"):
    root = Path(root); case = root / "B/cases" / mode
    marker = case / ("internal.json" if partition == "val" else "inference.json")
    if marker.exists():
        return
    model = None
    if mode != "Identity":
        model = BoundaryHead(cfg, mode, initialize=False).to(device)
        model.load_state_dict(load_torch(case / "model.pt", device)["model"]); model.eval()
    rows = OnlineRows(cfg, root, partition, "Geometry" if mode == "Identity" else mode)
    accum = {k: [] for k in ("anchor", "target", "positive", "pred", "proposal", "row")}
    begin = time.monotonic()
    for batch in loader(rows, cfg, device):
        batch = move(batch, device)
        if model is None:
            pred = proposal = batch["anchor"]
        else:
            with torch.autocast("cuda", dtype=torch.float16) if device == "cuda" else nullcontext():
                pred, proposal, _ = refine(model, batch)
        for k in accum:
            value = pred if k == "pred" else proposal if k == "proposal" else batch[k]
            accum[k].append(value.cpu())
    accum = {k: torch.cat(v) for k,v in accum.items()}
    if partition == "val":
        report = residual_metrics(accum["anchor"], accum["target"], accum["pred"], accum["positive"], cfg["B"])
        report["proposal_without_keep"] = residual_metrics(accum["anchor"], accum["target"], accum["proposal"], accum["positive"], cfg["B"])
        atomic_torch(case / "internal_predictions.pt", accum)
    else:
        base = unpack(read(root / "data/baseline.json.gz")); pred_bank = {s: list(v) for s,v in base.items()}
        for j, xy, a in zip(accum["row"].tolist(), accum["pred"].numpy(), accum["anchor"].numpy()):
            r = rows.records[j]; old = base[r["stem"]][r["candidate_id"]]
            if not np.array_equal(xy, a):
                x1,y1,x2,y2 = map(float, xy)
                b = Box(old.category, ((x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1), old.confidence)
                if valid_box(b):
                    pred_bank[r["stem"]][r["candidate_id"]] = b
        write_predictions(case / "predictions.json.gz", pred_bank)
        report = dict(prediction_sha256=sha(case / "predictions.json.gz"), score_class_order_unchanged=True)
    report.update(mode=mode, partition=partition, seconds=time.monotonic()-begin, exit_code=0,
                  shuffle_cross_band_objects=rows.donor_cross_band, model_source_sha256=sha(__file__))
    save(marker, report)


def internal_gate(root, cfg):
    root = Path(root)
    rows = {m: read(root / "B/cases" / m / "internal.json") for m in ("Identity", *MODES)}
    main, shuffle, geo = (rows[m] for m in ("Image-aware", "Image-shuffle", "Geometry"))
    checks = dict(r2=main["r2"] >= cfg["B"]["r2_min"],
                  visual_increment=main["r2"]-shuffle["r2"] >= cfg["B"]["r2_shuffle_delta_min"],
                  geometry_increment=main["r2"]-geo["r2"] > cfg["B"]["r2_geometry_delta_min"],
                  high_anchor=(main["high_anchor_mean_iou_gain"] or 0) > 0,
                  no_systematic_edge_degradation=max(main["per_edge_mae_ratio"]) <= cfg["B"]["per_edge_mae_ratio_max"])
    report = dict(passed=all(checks.values()), checks=checks, cases=rows,
                  decision="frozen H600 transfer allowed" if all(checks.values()) else "stop current R26-B; no extra epochs/capacity/search",
                  scope="Scene-isolated Train1400 synthetic online task. Not real parent OOF, not evidence of H600 gain.")
    save(root / "B/internal_gate.json", report)
    return report
