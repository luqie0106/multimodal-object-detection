"""Paired Final10 EMA Test1000 candidate export (GPU, inference only), real mode only.

Same per-image path and candidate contract as research/rpsb_post_export.py (H600): FP32, 1024x1024 validation resize, ImageNet
normalisation inside the model, raw 300 queries x 12 classes through the configured postprocessor (no NMS, threshold 0), clip +
candidate_box, original-image normalised cxcywh. RPSB runs with its original learned gate (ir_mode=real), RGB-only without IR.
Only the image list differs: the frozen Test1000 identity (visible + infrared verified file-by-file). No labels, no AP, no tuning.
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

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ["person", "boat", "animal", "seat", "sign", "bicycle", "car", "ball", "light", "garbage can", "uav", "tricycle"]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--arm", choices=("rgb",), required=True)
    ap.add_argument("--run", type=Path, required=True, help="training run dir with final-ema.pth and complete.json")
    ap.add_argument("--test-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="smoke: first N images only")
    a = ap.parse_args()
    root = a.root.resolve()
    sys.path.insert(0, str(root))
    import torch
    from PIL import Image
    import research.rpsb_detect_admission as base
    import research.rpsb_train as T

    complete = json.loads((a.run / "complete.json").read_text())
    plan=json.loads(Path(__file__).with_name("frozen-plan.json").read_text())
    label=complete["identity"]["arm"]
    if not (label in ("kd","ordinary") and complete["mode"]=="train" and complete["status"]=="complete" and
            complete["exit_code"]==0 and complete["arm"]==a.arm and complete["epochs_completed"]==10 and
            complete["global_update"]==complete["ema_updates"]==7000 and complete["no_h600_supervision"] and
            complete["no_test1000_read"] and complete["identity"]["student_sha256"]==plan["extra"]["RGB60"]["ema"] and
            complete["final_ema_sha256"]==plan["extra"][label]["ema"] and a.out.name==label):
        raise RuntimeError(f"Training run is not a complete ten-epoch {a.arm} run: {complete.get('status')}")
    ema_path = a.run / "final-ema.pth"
    if sha(ema_path) != complete["final_ema_sha256"]:
        raise RuntimeError("final-ema.pth differs from complete.json")

    identity_path = root / "runs/data/mmd-test1000-identity/identity.json"
    identity = json.loads(identity_path.read_text())
    ids = identity["official_visible_ids"]
    if len(ids) != 1000 or len(set(ids)) != 1000:
        raise RuntimeError("Test1000 identity must list 1000 distinct visible images")
    if a.limit:
        ids = ids[:a.limit]
    for name in ids:
        for rel in (name, name.replace("visible/", "infrared/", 1)):
            rec, p = identity["files"][rel], a.test_root / rel
            if not p.is_file() or p.stat().st_size != rec["bytes"] or sha(p) != rec["sha256"]:
                raise RuntimeError(f"Test1000 file differs from identity: {rel}")

    a.out.mkdir(parents=True, exist_ok=False)
    started = time.time()
    dev = torch.device(a.device)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    images = []
    for i, name in enumerate(ids):
        w, h = Image.open(a.test_root / name).size
        images.append(dict(id=i + 1, file_name=Path(name).name, width=w, height=h))
    ann = a.out / "test1000_images_no_labels.json"
    ann.write_text(json.dumps(dict(images=images, annotations=[], categories=[dict(id=i, name=n) for i, n in enumerate(CLASSES)])))

    _, _, ctx = T.build_data(root, a.out, argparse.Namespace(workers=0, smoke_images=0))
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
    ops = [o for o in vcfg["transforms"]["ops"] if o["type"] != "Normalize"] + [{"type": "StackIR"}]
    ds = base.PairedCocoDataset(str(a.test_root / "visible"), str(ann), Compose(ops, policy=None), str(a.test_root / "infrared"))
    if len(ds) != len(ids):
        raise RuntimeError(f"Dataset has {len(ds)} images, expected {len(ids)}")
    model.ir_mode = "real"
    values, dims = {}, {}
    with torch.inference_mode():
        for i in range(len(ids)):
            image, target = ds[i]
            x = image.as_subclass(torch.Tensor)
            if tuple(x.shape) != (6, 1024, 1024):
                raise RuntimeError(f"Unexpected sample shape {tuple(x.shape)}")
            rgb, ir = x[:3][None].to(dev), x[3:][None].to(dev)
            fname = ds.coco.loadImgs(ds.ids[i])[0]["file_name"]
            if fname != Path(ids[i]).name:
                raise RuntimeError(f"Image order differs from identity at {i}: {fname}")
            stem, (w, h) = Path(fname).stem, [int(v) for v in target["orig_size"].tolist()]
            raw = model(rgb, ir, None)
            if tuple(raw["pred_logits"].shape) != (1, 300, 12) or tuple(raw["pred_boxes"].shape) != (1, 300, 4):
                raise RuntimeError("Detector output contract changed")
            if not (torch.isfinite(raw["pred_logits"]).all() and torch.isfinite(raw["pred_boxes"]).all()):
                raise RuntimeError(f"Non-finite output: {stem}")
            p = post(raw, target["orig_size"][None].to(dev))[0]
            rows = []
            for (x1, y1, x2, y2), label, score in zip(p["boxes"].tolist(), p["labels"].tolist(), p["scores"].tolist()):
                r = candidate_box(label, (x1 / w, y1 / h, x2 / w, y2 / h), score)
                if r is not None:
                    rows.append([r.category, *r.xywh, r.confidence])
            values[stem] = rows
            dims[stem] = [w, h]
            if (i + 1) % 100 == 0:
                (a.out / "progress.json").write_text(json.dumps(dict(done=i + 1, of=len(ids), seconds=time.time() - started)))
    d = a.out / "real"
    d.mkdir()
    path = d / "candidates.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(values, f, allow_nan=False)
    report = dict(
        split="Test1000" if not a.limit else f"Test1000-first{len(ids)}", arm=a.arm, ir_mode="real", images=len(values),
        image_stems=list(values), candidate_sha256=sha(path), final_ema_sha256=sha(ema_path), complete_sha256=sha(a.run / "complete.json"),
        ema_updates=int(st["ema"]["updates"]), train_identity=complete["identity"], dimensions=dims, classes=CLASSES,
        identity_path=str(identity_path.relative_to(root)), identity_sha256=sha(identity_path), source_sha256=sha(__file__),
        emitted_rows={s: len(r) for s, r in values.items()},
        candidate_contract=dict(precision="FP32", input_size=[1024, 1024], topk=300, nms=False, threshold=0.0,
                                coordinates="clipped-original-normalized-cxcywh", color="RGB(+IR)" if a.arm == "rpsb" else "RGB"),
        row_format=["class", "cx", "cy", "w", "h", "confidence"], selection="paired Final10 EMA", paired_arm=label,
        labels_read=False, device=a.device, peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2 ** 20,
        seconds=time.time() - started, exit_code=0)
    (d / "report.json").write_text(json.dumps(report, indent=1, allow_nan=False))
    print(json.dumps(dict(arm=a.arm, images=len(values), candidate_sha256=report["candidate_sha256"], seconds=report["seconds"])), flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
