"""Minimal evidence for the reviewer's P1 items on the formal trainer (data contract + EMA independence). CPU data, small GPU use."""
import argparse, copy, gc, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import research.rpsb_train as T  # noqa: E402
import research.rpsb_detect_admission as base  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ema", type=Path, required=True, help="ema-epochNNN.pth from a smoke run")
    ap.add_argument("--epochs-to-check", default="10,60,95")
    ap.add_argument("--items", type=int, default=240)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    root = a.root.resolve()
    import torch
    args = argparse.Namespace(workers=0, smoke_images=0)
    loader, dataset, ctx = T.build_data(root, a.out, args)
    report = {"data": {}, "ema": {}}
    sampler = loader.sampler
    for e in [int(x) for x in a.epochs_to_check.split(",")]:
        loader.set_epoch(e)
        tokens = list(iter(sampler))
        crops = sum(1 for _, c, _ in tokens if c >= 0)
        checked = bad_area = bad_idx = crop_checked = 0
        max_rel = 0.0
        step = max(1, len(tokens) // a.items)
        for tok in tokens[::step]:
            img, tgt = dataset[tok]
            # per-sample dataset output (before collate): boxes are normalized cxcywh, area must be the PIXEL area of the final box
            b, ar, lb = tgt["boxes"].as_subclass(torch.Tensor), tgt["area"], tgt["labels"]
            if not (len(b) == len(ar) == len(lb)):
                bad_idx += 1
                continue
            if len(b):
                expect = b[:, 2] * b[:, 3] * 1024 * 1024
                rel = float(((ar - expect).abs() / expect.clamp(min=1e-6)).max())
                max_rel = max(max_rel, rel)
                bad_area += rel > 1e-3
            checked += 1
            crop_checked += tok[1] >= 0
            assert tuple(img.shape) == (6, 1024, 1024), img.shape
        report["data"][str(e)] = dict(slots=len(tokens), crop_slots=crops, expected_crop_slots=len(tokens) // 4, samples_checked=checked,
                                      crop_samples_checked=crop_checked, index_mismatch=bad_idx, area_mismatch=int(bad_area),
                                      max_rel_area_error=max_rel)
    # EMA independence
    config = ctx["config"]
    from engine.core import YAMLConfig
    cfg = YAMLConfig(str(root / base.CONFIG_REL))
    cfg.yaml_cfg = copy.deepcopy(config)
    for key in list(cfg.__dict__):
        if not key.startswith("_") and key in config:
            setattr(cfg, key, copy.deepcopy(config[key]))
    cfg.tuning = cfg.resume = None
    dev = torch.device("cuda")
    loader.set_epoch(10)
    samples, targets = next(iter(loader))
    rgb, ir = samples[:, :3].to(dev), samples[:, 3:].to(dev)
    model, _ = T.load_ema_model(torch, root, cfg, "rpsb", dev, a.ema)
    assert model.bridge.semantic.trunk is model.detector.backbone.dinov3
    clone = copy.deepcopy(model)  # exactly how ModelEMA copies the model
    stale = clone.bridge.semantic.trunk is model.detector.backbone.dinov3  # the reviewed bug: weakref survives deepcopy
    T.rebind_trunk(clone)
    fixed = clone.bridge.semantic.trunk is clone.detector.backbone.dinov3 and clone.bridge.semantic.trunk is not model.detector.backbone.dinov3
    registered = sum(1 for n, _ in clone.named_parameters() if "dinov3.blocks.0." in n and "attn" in n and "qkv" in n)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ref = model.detector.decoder(model.detector.encoder(model.bridge(model.rgb_features(rgb), ir)))["pred_boxes"].float()
    del model
    gc.collect(); torch.cuda.empty_cache()  # original object gone: the clone must run on its own trunk
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        got = clone.detector.decoder(clone.detector.encoder(clone.bridge(clone.rgb_features(rgb), ir)))["pred_boxes"].float()
    report["ema"] = dict(weakref_stale_after_deepcopy=bool(stale), rebound_to_own_trunk=bool(fixed), trunk_qkv_params_registered_once=registered,
                         forward_after_deleting_original_max_diff=float((ref - got).abs().max()), finite=bool(torch.isfinite(got).all()))
    (a.out / "checks.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
