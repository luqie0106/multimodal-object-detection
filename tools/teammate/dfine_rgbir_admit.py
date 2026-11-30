"""CPU lifecycle admission of the RGB+IR D-FINE-L experiment through its REAL config, dataloader, criterion, optimizer and solver.
No CUDA. Uses a handful of real Train2000 images (never holdout), 640 input. Writes a json with every check.

  1 pretrained inheritance      COCO checkpoint vs model keys (only the class heads may differ; only `fusion.*` may be new)
  2 zero-init equivalence       fused model == RGB-only D-FINE with the same weights
  3 data pipeline               one batch from the real train dataloader: shape (B,6,H,W), values in [0,1];
                                IR file replaced by a COPY of the RGB file + photometric off => channels 0-2 == 3-5 (same geometry for both);
                                photometric distortion changes RGB only
  4 real loss / gradients       criterion on a real batch; gradient on proj at step 0, on IR/offset/weight/gate from step 1
  5 optimizer groups            fusion parameters fall in the default group (base lr), nothing is left out
  6 inference core              deploy mode, direct resize, boxes back in RGB pixel coordinates
  7 checkpoint round trip       save, rebuild, strict load, identical outputs
  8 solver smoke                the unmodified train.py through train_rgbir.py: 1 epoch, EMA, save, evaluation, on CPU

Not covered (needs the GPU): memory, speed, AMP, multi-step stability, detection quality.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from PIL import Image

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--dfine-src", type=Path, required=True)
p.add_argument("--checkpoint", type=Path, required=True)
p.add_argument("--dataset", type=Path, default=Path("D:/mmd-data"))
p.add_argument("--train-list", type=Path, default=Path(".e02-split/multimodal_train_70.txt"))
p.add_argument("--images", type=int, default=6)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
here = Path(__file__).resolve().parent
sys.path[:0] = [str(a.dfine_src), str(here)]
torch.manual_seed(0)
res = {}

# ---------------------------------------------------------------- mini COCO from real training images
work = Path(tempfile.mkdtemp(prefix="rgbir_admit_"))
ir_copy = work / "ir_copy"
ir_copy.mkdir()
stems = [Path(x.strip().replace("\\", "/")).stem for x in a.train_list.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
images, anns, picked = [], [], []
for s in stems:
    vis = next((a.dataset / "visible" / f"{s}{e}" for e in (".jpg", ".png") if (a.dataset / "visible" / f"{s}{e}").exists()), None)
    rows = [l.split() for l in (a.dataset / "labels" / f"{s}.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    if vis is None or not (a.dataset / "infrared" / vis.name).exists() or not 2 <= len(rows) <= 8:
        continue
    w, h = Image.open(vis).size
    if Image.open(a.dataset / "infrared" / vis.name).size != (w, h):
        continue
    shutil.copy(vis, ir_copy / vis.name)
    iid = len(images) + 1
    images.append({"id": iid, "file_name": vis.name, "width": w, "height": h})
    for r in rows:
        c, cx, cy, bw, bh = int(r[0]), *map(float, r[1:5])
        anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": c, "bbox": [(cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h],
                     "area": bw * w * bh * h, "iscrowd": 0})
    picked.append(s)
    if len(images) == a.images:
        break
coco = {"images": images, "annotations": anns, "categories": [{"id": i, "name": str(i)} for i in range(12)]}
ann = work / "mini.json"
ann.write_text(json.dumps(coco), encoding="utf-8")
res["images"] = picked
print("mini COCO:", len(images), "images,", len(anns), "boxes:", picked)

cfgdir = a.dfine_src / "configs/dfine/custom"
shutil.copy(here / "dfine_l_rgbir_b8.yml", cfgdir / "dfine_l_rgbir_b8.yml")


def smoke_yml(name, ir_folder, train_ops=""):
    path = cfgdir / name
    ds = f"    img_folder: {a.dataset.as_posix()}/visible\n    ir_folder: {ir_folder.as_posix()}\n    ann_file: {ann.as_posix()}\n"
    path.write_text("__include__: ['dfine_l_rgbir_b8.yml']\n"
                    f"output_dir: {(work / 'solver_out').as_posix()}\nepochs: 1\n"
                    f"train_dataloader:\n  dataset:\n{ds}{train_ops}  num_workers: 0\n  total_batch_size: 2\n"
                    f"val_dataloader:\n  dataset:\n{ds}  num_workers: 0\n  total_batch_size: 2\n", encoding="utf-8")
    return path


copy_ops = """    transforms:
      ops:
        - {type: RandomPhotometricDistortRGB, p: 0.0}
        - {type: RandomZoomOut, fill: 0}
        - {type: RandomIoUCrop, p: 0.8}
        - {type: SanitizeBoundingBoxes, min_size: 1}
        - {type: RandomHorizontalFlip}
        - {type: Resize, size: [640, 640]}
        - {type: SanitizeBoundingBoxes, min_size: 1}
        - {type: ConvertPILImage, dtype: 'float32', scale: True}
        - {type: ConvertBoxes, fmt: 'cxcywh', normalize: True}
        - {type: StackIR}
"""
real_yml = smoke_yml("_smoke_real.yml", a.dataset / "infrared")
copy_yml = smoke_yml("_smoke_copy.yml", ir_copy, copy_ops)

import dfine_rgbir_model  # noqa: E402,F401
from src.core import YAMLConfig  # noqa: E402
from src.misc import dist_utils  # noqa: E402

torch.set_num_threads(4)
cfg = YAMLConfig(str(real_yml), num_classes=12)
model = cfg.model

# ---------------------------------------------------------------- 1 inheritance
ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
state = ckpt["ema"]["module"] if "ema" in ckpt else ckpt["model"]
cur = model.state_dict()
shape_bad = sorted(k for k, v in state.items() if k in cur and cur[k].shape != v.shape)
ckpt_only = sorted(k for k in state if k not in cur)
model_only = sorted(k for k in cur if k not in state)
new_fusion = [k for k in model_only if k.startswith("fusion.")]
new_lab = [k for k in model_only if k.startswith("backbone.") and ".lab." in k]  # use_lab: True (as in the L control runs); the official L checkpoint has none
unexplained = [k for k in model_only if k not in set(new_fusion) | set(new_lab)]
res["inheritance"] = {"ckpt_keys": len(state), "model_keys": len(cur), "ckpt_only": ckpt_only, "new_fusion_keys": len(new_fusion), "new_lab_keys": len(new_lab),
                      "unexplained_new_keys": unexplained, "shape_mismatch": shape_bad}
print("1 inheritance: ckpt-only", len(ckpt_only), "| new fusion", len(new_fusion), "| new LAB (identity init)", len(new_lab), "| unexplained", len(unexplained),
      "| shape mismatches", len(shape_bad), "(class heads only)")
assert not ckpt_only and not unexplained, res["inheritance"]
assert all(k.startswith("decoder.") and ("score_head" in k or "denoising_class_embed" in k) for k in shape_bad), shape_bad
model.load_state_dict({k: v for k, v in state.items() if k in cur and k not in shape_bad}, strict=False)

# ---------------------------------------------------------------- 2 zero-init equivalence
base = YAMLConfig(str(a.dfine_src / "configs/dfine/dfine_hgnetv2_l_coco.yml"), num_classes=12, HGNetv2={"pretrained": False, "use_lab": True}).model
base.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("fusion.")}, strict=True)
x = torch.rand(1, 6, 640, 640)
model.eval(), base.eval()
with torch.no_grad():
    ob, of = base(x[:, :3]), model(x)
res["init_equivalence_max_abs_diff"] = max((ob[k] - of[k]).abs().max().item() for k in ("pred_logits", "pred_boxes"))
print("2 init equivalence max|diff|:", res["init_equivalence_max_abs_diff"])
assert res["init_equivalence_max_abs_diff"] == 0.0

# ---------------------------------------------------------------- 3 data pipeline
loader = dist_utils.warp_loader(cfg.train_dataloader, shuffle=True)
loader.set_epoch(0)
batch, targets = next(iter(loader))
res["batch"] = {"shape": list(batch.shape), "min": float(batch.min()), "max": float(batch.max()), "n_boxes": [len(t["boxes"]) for t in targets],
                "target_keys": sorted(targets[0].keys())}
print("3 batch:", res["batch"])
assert batch.shape[1] == 6 and 0 <= batch.min() and batch.max() <= 1 and "ir" not in targets[0]
ds_copy = YAMLConfig(str(copy_yml), num_classes=12).train_dataloader.dataset
ds_copy.set_epoch(0)
same = []
for i in range(len(ds_copy)):
    img, _ = ds_copy[i]
    same.append(bool(torch.equal(img[:3], img[3:])))
res["same_geometry_copy_test"] = same
print("3 IR = copy of RGB, photometric off -> channels equal:", same)
assert all(same)
from dfine_rgbir_model import RandomPhotometricDistortRGB  # noqa: E402

pil_rgb = Image.open(a.dataset / "visible" / images[0]["file_name"]).convert("RGB")
pil_ir = Image.open(a.dataset / "infrared" / images[0]["file_name"]).convert("RGB")
dist = RandomPhotometricDistortRGB(p=1.0)
changed_rgb, ir_untouched = [], []
for _ in range(5):
    out_img, out_t, _ = dist(pil_rgb, {"ir": pil_ir}, None)
    changed_rgb.append(out_img.tobytes() != pil_rgb.tobytes())
    ir_untouched.append(out_t["ir"].tobytes() == pil_ir.tobytes())
res["photometric"] = {"rgb_changed": changed_rgb, "ir_untouched": ir_untouched}
print("3 photometric: RGB changed", changed_rgb, "| IR untouched", ir_untouched)
assert any(changed_rgb) and all(ir_untouched)

# ---------------------------------------------------------------- 4/5 loss, gradients, optimizer
crit, opt = cfg.criterion, cfg.optimizer
fusion_ids = {id(q) for q in model.fusion.parameters()}
groups = [{"n": len(g["params"]), "lr": g.get("lr", opt.defaults["lr"]), "has_fusion": any(id(q) in fusion_ids for q in g["params"])} for g in opt.param_groups]
n_opt = sum(g["n"] for g in groups)
n_train = sum(q.requires_grad for q in model.parameters())
res["optimizer_groups"] = {"groups": groups, "params_in_optimizer": n_opt, "trainable_params": n_train}
print("5 optimizer groups:", groups, "| in optimizer", n_opt, "of", n_train, "trainable")
assert n_opt == n_train and all(g["lr"] == 6.25e-05 for g in groups if g["has_fusion"])
watch = {"proj": model.fusion.fuse[0].proj.weight, "ir_stem": model.fusion.ir.stem[0][0].weight, "offset": model.fusion.fuse[0].offset.weight,
         "weight": model.fusion.fuse[0].weight.weight, "gate": model.fusion.fuse[0].gate.weight}
before = {k: v.detach().clone() for k, v in watch.items()}
model.train()
steps = []
for i in range(3):
    out = model(batch, [dict(t) for t in targets])
    losses = crit(out, [dict(t) for t in targets], epoch=0, step=i, global_step=i, epoch_step=100)
    loss = sum(losses.values())
    opt.zero_grad()
    loss.backward()
    g = {k: (float(v.grad.abs().sum()) if v.grad is not None else None) for k, v in watch.items()}
    steps.append({"loss": float(loss), "finite": bool(torch.isfinite(loss)), "grad_abs_sum": g})
    opt.step()
    print(f"4 step {i}: loss {float(loss):.3f} grads " + " ".join(f"{k}={v:.2e}" for k, v in g.items()))
res["steps"] = steps
res["weight_change_abs_sum"] = {k: float((watch[k].detach() - before[k]).abs().sum()) for k in watch}
assert all(s["finite"] for s in steps) and steps[0]["grad_abs_sum"]["ir_stem"] == 0 and steps[1]["grad_abs_sum"]["ir_stem"] > 0
assert steps[1]["grad_abs_sum"]["weight"] > 0 and steps[1]["grad_abs_sum"]["offset"] > 0

# ---------------------------------------------------------------- 6 inference core
from dfine_rgbir_model import predict_image  # noqa: E402

import copy  # noqa: E402

model.eval()
deployed = copy.deepcopy(model).deploy()  # deploy() fuses conv+BN in place; keep `model` untouched for the round trip in step 7
post = copy.deepcopy(cfg.postprocessor).deploy()
vis = a.dataset / "visible" / images[0]["file_name"]
labels, boxes, scores = predict_image(deployed, post, vis, a.dataset / "infrared" / vis.name, 640, "cpu")
w0, h0 = images[0]["width"], images[0]["height"]
res["inference"] = {"image": [w0, h0], "n": len(scores), "box_x_max": float(boxes[:, [0, 2]].max()), "box_y_max": float(boxes[:, [1, 3]].max()),
                    "label_max": int(labels.max()), "score_range": [float(scores.min()), float(scores.max())]}
print("6 inference:", res["inference"])
assert len(scores) == 300 and 0 <= int(labels.min()) and int(labels.max()) < 12

# ---------------------------------------------------------------- 7 checkpoint round trip
model.eval()
tmp = work / "rt.pt"
torch.save(model.state_dict(), tmp)
m2 = YAMLConfig(str(real_yml), num_classes=12).model
res["roundtrip_load"] = str(m2.load_state_dict(torch.load(tmp, map_location="cpu"), strict=True))
m2.eval()
with torch.no_grad():
    d = max((model(x)[k] - m2(x)[k]).abs().max().item() for k in ("pred_logits", "pred_boxes"))
res["roundtrip_max_abs_diff"] = d
print("7 round trip:", res["roundtrip_load"], d)
assert d == 0.0

# ---------------------------------------------------------------- 8 solver smoke through train_rgbir.py (real train.py)
env = {**os.environ, "DFINE_ROOT": str(a.dfine_src)}
cmd = [sys.executable, "-B", str(here / "train_rgbir.py"), "-c", str(real_yml), "--seed=0", "-t", str(a.checkpoint), "-d", "cpu", "--output-dir", str(work / "solver_out")]
log = work / "solver.log"
with open(log, "w", encoding="utf-8") as fh:
    code = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=str(a.dfine_src))
out_dir = work / "solver_out"
saved = sorted(f.name for f in out_dir.glob("*.pth")) if out_dir.exists() else []
log_rows = [json.loads(l) for l in (out_dir / "log.txt").read_text().splitlines()] if (out_dir / "log.txt").exists() else []
res["solver_smoke"] = {"exit_code": code, "saved": saved, "epochs_logged": len(log_rows),
                       "train_loss": log_rows[-1]["train_loss"] if log_rows else None, "coco_ap": log_rows[-1]["test_coco_eval_bbox"][0] if log_rows else None}
if saved:
    saved_state = torch.load(out_dir / saved[0], map_location="cpu", weights_only=False)
    ema_keys = saved_state["ema"]["module"].keys() if "ema" in saved_state else []
    res["solver_smoke"]["ema_has_fusion_keys"] = any(k.startswith("fusion.") for k in ema_keys)
print("8 solver smoke:", res["solver_smoke"])
if code:
    print("---- solver log tail ----\n" + "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]))

a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
for f in ("_smoke_real.yml", "_smoke_copy.yml"):
    (cfgdir / f).unlink()
shutil.rmtree(work, ignore_errors=True)
sys.exit(1 if code else 0)
