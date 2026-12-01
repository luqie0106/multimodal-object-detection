"""Read-only DEIMv2 eval export. Imported only in the existing DEIM environment."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import time

import numpy as np
import torch
from r24_data import read, save, sha


class NativeCapture:
    def __init__(self, model):
        self.model = model
        self.decoder = model.decoder.decoder
        self.handles = []
        self.value = {}

    def __enter__(self):
        assert not self.model.training

        def decoder_hook(module, args, output):
            assert not module.training
            # These are native eval intermediates, not reconstructed final-box distributions.
            self.value.update(corners=output[2][-1].detach().clone(), refs=output[3][-1].detach().clone())

        def lqe_hook(module, args, output):
            self.value.update(pre_lqe=args[0].detach().clone(), lqe_delta=(output - args[0]).detach().clone())

        def integral_hook(module, args, output):
            self.value["support"] = args[1].detach().clone()

        self.handles = [self.decoder.register_forward_hook(decoder_hook),
                        self.decoder.lqe_layers[self.decoder.eval_idx].register_forward_hook(lqe_hook),
                        self.model.decoder.integral.register_forward_hook(integral_hook)]
        return self

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()


def distribution_stats(logits, refs, support, scale):
    """Coordinates are normalized original-image xyxy, BEFORE clipping. No calibrated-variance claim."""
    p = torch.softmax(logits.float(), -1)
    support = support.flatten().float()
    center = refs[..., [0, 1, 0, 1]]
    factor = refs[..., [2, 3, 2, 3]] / abs(float(scale))
    signs = logits.new_tensor([-1, -1, 1, 1])
    positions = center[..., None] + signs[None, :, None] * factor[..., None] * (abs(float(scale)) / 2 + support)
    mean = (p * positions).sum(-1)
    variance = (p * (positions - mean[..., None]).square()).sum(-1)
    cdf = p.cumsum(-1)
    quantiles = []
    for q in (.1, .9):
        idx = (cdf < q).sum(-1).clamp_max(len(support) - 1)
        quantiles.append(positions.gather(-1, idx[..., None]).squeeze(-1))
    return dict(mean=mean, variance=variance, std=variance.sqrt(),
                width80=(quantiles[1] - quantiles[0]).abs(),
                entropy=-(p * p.clamp_min(1e-30).log()).sum(-1),
                concentration=p.square().sum(-1), max_probability=p.max(-1).values)


def export(cfg, root, smoke=False):
    import r15_deimv2 as D
    from r7_rtdetr import candidate_box
    from r12_deim_transforms import configure_workers
    from r24_model import atomic_torch
    root = Path(root)
    recipe = read(cfg["recipe"])
    args = SimpleNamespace(config=Path(recipe["training_config"]), name=recipe["run"])
    p = D.plan(args)
    D.runtime(p)
    path = D.ROOT / "runs/rgbdt" / recipe["run"] / "best.pth"
    assert sha(path) == recipe["deimv2"]["checkpoint_sha256"]
    ck = D.load_checkpoint(path, D.identity(args, p), p)
    conf = D.configuration(p, path.parent)
    model = conf.model
    model.load_state_dict(ck["ema"]["module"], strict=True)
    fp = hashlib.sha256()
    for name, value in model.state_dict().items():
        fp.update(name.encode()); fp.update(value.contiguous().numpy().tobytes())
    assert fp.hexdigest() == recipe["deimv2"]["loaded_ema_sha256"]
    del ck
    assert torch.cuda.is_available(), "CUDA required only for native export"
    model = model.cuda().float().eval()
    torch.cuda.reset_peak_memory_stats()
    configure_workers(conf)
    conf.yaml_cfg["val_dataloader"].update(num_workers=0, persistent_workers=False)
    annotation = read(Path(p["data_root"]) / "val.json")
    images = {x["id"]: x for x in annotation["images"]}
    reference = read(Path(recipe["reference_report"]).parent / "candidates.json.gz")
    # R15 save_candidates writes a direct packed bank.
    folder = root / "A" / ("native-smoke" if smoke else "native")
    folder.mkdir(parents=True, exist_ok=True)
    manifest = read(root / "data/manifest.json")
    wanted = set(manifest["holdout"][:3] if smoke else manifest["holdout"])
    shards = {}
    started = time.monotonic()
    with torch.inference_mode():
        for samples, targets in conf.val_dataloader:
            image = images[int(targets[0]["image_id"].item())]
            stem = Path(image["file_name"]).stem
            if stem not in wanted:
                continue
            dest = folder / (stem + ".pt")
            if dest.exists():
                shards[stem] = sha(dest)
                if set(shards) == wanted:
                    break
                continue
            x = samples.cuda().float()
            sizes = torch.stack([t["orig_size"] for t in targets]).cuda()
            w, h = image["width"], image["height"]
            assert sizes.tolist() == [[w, h]] and tuple(x.shape) == (1, 3, 1024, 1024)
            # Smoke repeats the same eval forward with and without hooks; never train/deploy().
            plain = model(x) if smoke else None
            with NativeCapture(model) as capture:
                raw = model(x)
            if plain is not None:
                assert all(torch.equal(plain[k], raw[k]) for k in ("pred_logits", "pred_boxes"))
            post = conf.postprocessor(raw, sizes)[0]
            score, flat = raw["pred_logits"].sigmoid().flatten(1).topk(300, dim=-1)
            query, category = flat[0] // 12, flat[0] % 12
            assert torch.equal(score[0], post["scores"]) and torch.equal(category, post["labels"])
            rows, kept = [], []
            for j, (box, label, value) in enumerate(zip(post["boxes"].tolist(), post["labels"].tolist(), post["scores"].tolist())):
                b = candidate_box(label, (box[0]/w, box[1]/h, box[2]/w, box[3]/h), value)
                if b is not None:
                    rows.append([b.category, *b.xywh, b.confidence]); kept.append(j)
            assert rows == reference[stem], f"Native candidate/order parity failed: {stem}; do not match approximately"
            v = capture.value
            reg_max = model.decoder.reg_max
            corners = v["corners"][0].reshape(-1, 4, reg_max + 1)
            refs = v["refs"][0]
            scale = float(model.decoder.reg_scale.item())
            stats = distribution_stats(corners, refs, v["support"], scale)
            cx = raw["pred_boxes"][0]
            xy = torch.cat([cx[:, :2] - cx[:, 2:] / 2, cx[:, :2] + cx[:, 2:] / 2], -1)
            assert torch.allclose(stats["mean"], xy, atol=2e-6, rtol=1e-5)
            data = dict(stem=stem, reg_max=reg_max, support=v["support"].cpu(), reg_scale=scale,
                        up=model.decoder.up.detach().cpu(), eval_idx=model.decoder.eval_idx,
                        logits=corners.cpu(), refs=refs.cpu(), query_id=torch.arange(len(corners)),
                        pred_logits=raw["pred_logits"][0].cpu(), pred_boxes=raw["pred_boxes"][0].cpu(),
                        pre_lqe=v["pre_lqe"][0].cpu(), lqe_delta=v["lqe_delta"][0].cpu(),
                        top300_flat_id=flat[0].cpu(), top300_query=query.cpu(), top300_category=category.cpu(),
                        candidate_top300_index=kept, rows=rows, stats={k: a.cpu() for k, a in stats.items()},
                        hook_exact_parity=bool(smoke), checkpoint_sha256=recipe["deimv2"]["checkpoint_sha256"])
            atomic_torch(dest, data)
            shards[stem] = sha(dest)
            if torch.cuda.max_memory_reserved() > cfg["reserved_gib_limit"] * 2**30:
                raise RuntimeError("R26 native export exceeded reserved memory budget")
            if set(shards) == wanted:
                break
    assert set(shards) == wanted
    save(folder / "index.json", dict(shards=shards, images=len(shards), seconds=time.monotonic()-started,
         peak_reserved_bytes=torch.cuda.max_memory_reserved(), checkpoint=recipe["deimv2"],
         reg_max=reg_max if 'reg_max' in locals() else torch.load(str(folder / (next(iter(wanted)) + '.pt')), weights_only=False)["reg_max"],
         torch_version=torch.__version__, all_native_rows_exact=True, smoke=smoke))
