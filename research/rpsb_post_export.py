"""Export fixed Final60 EMA H600 candidates (single-model, native contract) for an RPSB / RGB-only run, plus IR ablations.

Contract = the C3 export (r38_export.py): FP32, 1024x1024 official validation resize, ImageNet normalisation inside the model,
raw 300 queries x 12 classes through the configured postprocessor (top300, threshold 0, no NMS), clip + candidate_box, original-image
normalised cxcywh. IR is fed through the validation pipeline (same resize) for the RPSB arm.

Ablation modes (RPSB arm only; same weights, inference-time only):
  real              normal.
  off               whole bridge disabled (RGB features go straight to the encoder).
  zero_keepmask     IR content zeroed, validity mask still computed from the REAL IR (isolates the mask/bias path).
  shuffle_keepmask  IR content replaced by another image's IR (previous H600 image in manifest order; first uses the second),
                    validity mask still from the REAL IR (isolates IR semantics from the mask).
"""
import argparse
import copy
import gzip
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--arm", choices=("rpsb", "rgb"), required=True)
    ap.add_argument("--run", type=Path, required=True, help="training run dir with final-ema.pth and complete.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="smoke: first N images only")
    ap.add_argument("--allow-short", action="store_true", help="smoke only: accept a run with fewer than 60 epochs")
    a = ap.parse_args()
    root = a.root.resolve()
    sys.path.insert(0, str(root))
    import torch
    import research.rpsb_detect_admission as base
    import research.rpsb_train as T

    complete = json.loads((a.run / "complete.json").read_text())
    if complete.get("exit_code") != 0 or complete.get("arm") != a.arm or (complete.get("epochs") != 60 and not a.allow_short):
        raise RuntimeError(f"Training run is not a complete 60-epoch {a.arm} run: {complete.get('status')}")
    ema_path = a.run / "final-ema.pth"
    if sha(ema_path) != complete["final_ema_sha256"]:
        raise RuntimeError("final-ema.pth differs from complete.json")
    a.out.mkdir(parents=True, exist_ok=False)
    started = time.time()
    dev = torch.device(a.device)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    _, _, ctx = T.build_data(root, a.out, argparse.Namespace(workers=0, smoke_images=0))  # stages DEIMv2 source, registers StackIR
    from engine.core import YAMLConfig
    from engine.data.transforms import Compose
    from r7_rtdetr import candidate_box

    config = ctx["config"]
    cfg = YAMLConfig(str(root / base.CONFIG_REL))
    cfg.yaml_cfg = copy.deepcopy(config)
    for key in list(cfg.__dict__):
        if not key.startswith("_") and key in config:
            setattr(cfg, key, copy.deepcopy(config[key]))
    cfg.tuning = cfg.resume = None
    model, st = T.load_ema_model(torch, root, cfg, a.arm, dev, ema_path)
    if int(st["ema"]["updates"]) != complete["ema_updates"]:
        raise RuntimeError("EMA update count differs from complete.json")
    post = cfg.postprocessor
    if post.num_classes != 12 or post.num_top_queries != 300 or post.deploy_mode or not post.use_focal_loss:
        raise RuntimeError("Postprocessor contract changed")

    vcfg = copy.deepcopy(config["val_dataloader"]["dataset"])
    img_folder = base.project_path(vcfg["img_folder"], root)
    ann = base.project_path(vcfg["ann_file"], root)
    ops = [o for o in vcfg["transforms"]["ops"] if o["type"] != "Normalize"] + [{"type": "StackIR"}]
    ds = base.PairedCocoDataset(str(img_folder), str(ann), Compose(ops, policy=None), str(img_folder.parent / "infrared"))
    n = len(ds)
    if n != 600:
        raise RuntimeError(f"Validation annotation has {n} images, expected the 600-image H600")
    count = min(n, a.limit) if a.limit else n
    modes = ["real", "off", "zero_keepmask", "shuffle_keepmask"] if a.arm == "rpsb" else ["real"]
    banks = {m: {} for m in modes}
    dims = {}

    def load(i):
        image, target = ds[i]
        x = image.as_subclass(torch.Tensor)
        if tuple(x.shape) != (6, 1024, 1024):
            raise RuntimeError(f"Unexpected sample shape {tuple(x.shape)}")
        return x, target

    prev_ir = load(1)[0][3:][None].to(dev)  # first image shuffles with the second's IR
    with torch.inference_mode():
        for i in range(count):
            x, target = load(i)
            rgb, ir = x[:3][None].to(dev), x[3:][None].to(dev)
            fname = ds.coco.loadImgs(ds.ids[i])[0]["file_name"]
            stem, (w, h) = Path(fname).stem, [int(v) for v in target["orig_size"].tolist()]
            size = target["orig_size"][None].to(dev)
            for mode in modes:
                model.ir_mode = mode
                raw = model(rgb, ir, None, ir_other=prev_ir) if mode == "shuffle_keepmask" else model(rgb, ir, None)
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
    stems = list(banks["real"])
    for mode in modes:
        d = a.out / mode
        d.mkdir()
        path = d / "candidates.json.gz"
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(banks[mode], f, allow_nan=False)
        (d / "report.json").write_text(json.dumps(dict(
            split="H600" if not a.limit else f"H600-first{count}", arm=a.arm, ir_mode=mode, images=len(stems), image_stems=stems,
            candidate_sha256=sha(path), final_ema_sha256=sha(ema_path), complete_sha256=sha(a.run / "complete.json"),
            ema_updates=int(st["ema"]["updates"]), train_identity=complete["identity"], dimensions=dims,
            classes=["person", "boat", "animal", "seat", "sign", "bicycle", "car", "ball", "light", "garbage can", "uav", "tricycle"],
            candidate_contract=dict(precision="FP32" if a.device == "cuda" else "FP32-cpu", input_size=[1024, 1024], topk=300, nms=False,
                                    threshold=0.0, coordinates="clipped-original-normalized-cxcywh", color="RGB(+IR)"),
            row_format=["class", "cx", "cy", "w", "h", "confidence"], selection="fixed Final60 EMA, no H600 best selection",
            h600_training_overlap=False, labels_read=False, device=a.device, seconds=time.time() - started), indent=1, allow_nan=False))
    print(json.dumps(dict(arm=a.arm, modes=modes, images=len(stems), seconds=time.time() - started)), flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
