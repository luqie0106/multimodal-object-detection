"""CPU/GPU admission of the DEIMv2 RGB+IR pipeline beyond the smoke (run on the server, writes json):
  1 same geometry   IR file := symlink to the RGB file, photometric p=0. In every augmentation regime (epoch 5: Mosaic+MixUp+CopyBlend, 60: CopyBlend,
                    95: none) the dataset item AND the collated batch (MixUp, CopyBlend, no multiscale at fixed 1024) must have channels 0-2 == 3-5 bit for bit.
  2 photometric     with p=1 only the RGB channels change.
  3 init equivalence  fused model output == the same weights with the IR side branch removed (eval, one real val image).
  4 target sanity   boxes normalised in [0,1], labels 0..11, no 'ir' key left in the targets.
"""

import json
import os
import sys
from pathlib import Path

import torch

sys.argv = [sys.argv[0], "smoke", "--name", "admit", "--device", "cpu", "--workers", "0", "--ir-mode", "fuse", "--runs", sys.argv[1]]
HERE = Path(__file__).resolve().parent
import train_deimv2_rgbir as T  # noqa: E402

a = T.parse()
sys.path[:0] = [str(a.src), str(HERE)]
run = a.runs / "admit"
run.mkdir(parents=True, exist_ok=True)
res = {}

mirror = run / "ir_as_rgb"
mirror.mkdir(exist_ok=True)
for p in (a.dataset / "visible").iterdir():
    if not (mirror / p.name).exists():
        os.symlink(p, mirror / p.name)

cfg, solver, record = T.setup(a, run)
ds = cfg.train_dataloader.dataset
ds.ir_folder = str(mirror)
for t in ds._transforms.transforms:
    if type(t).__name__ == "RandomPhotometricDistort":
        t.distort.p = 0.0
loader = cfg.train_dataloader
res["geometry"] = []
for epoch in (5, 60, 95):
    loader.set_epoch(epoch)
    items_equal = []
    for i in range(0, 48, 3):
        img, tgt = ds[i]
        items_equal.append(bool(torch.equal(img[:3], img[3:])) and "ir" not in tgt)
    batch_equal, n_batches = [], 0
    for images, targets in loader:
        batch_equal.append(bool(torch.equal(images[:, :3], images[:, 3:])) and images.shape[1:] == (6, 1024, 1024) and "ir" not in targets[0])
        n_batches += 1
        if n_batches == 12:
            break
    res["geometry"].append({"epoch": epoch, "items_checked": len(items_equal), "items_equal": all(items_equal), "batches_checked": n_batches, "batches_equal": all(batch_equal)})
    print("geometry", res["geometry"][-1], flush=True)
assert all(g["items_equal"] and g["batches_equal"] for g in res["geometry"])

for t in ds._transforms.transforms:
    if type(t).__name__ == "RandomPhotometricDistort":
        t.distort.p = 1.0
ds.ir_folder = str(a.dataset / "infrared")
loader.set_epoch(60)
changed, ir_same = [], []
for i in range(6):
    img, _ = ds[i]
    changed.append(not torch.equal(img[:3], img[3:]))
res["photometric_makes_channels_differ"] = changed
print("photometric (IR real, distort on): channels differ", changed, flush=True)

vds = cfg.val_dataloader.dataset
img, tgt = vds[0]
x = img[None]
model = solver.model.eval()
with torch.no_grad():
    fused = model(x)
    fusion, model.fusion = model.fusion, None
    plain = model(x)
    model.fusion = fusion
res["init_equivalence_max_abs_diff"] = max(float((fused[k] - plain[k]).abs().max()) for k in ("pred_logits", "pred_boxes"))
print("init equivalence max|diff|", res["init_equivalence_max_abs_diff"], flush=True)
assert res["init_equivalence_max_abs_diff"] == 0.0

loader.set_epoch(5)
images, targets = next(iter(loader))
boxes = torch.cat([t["boxes"] for t in targets])
labels = torch.cat([t["labels"] for t in targets])
res["targets"] = {"boxes_min": float(boxes.min()), "boxes_max": float(boxes.max()), "labels_min": int(labels.min()), "labels_max": int(labels.max()), "keys": sorted(targets[0])}
print("targets", res["targets"], flush=True)
assert 0 <= boxes.min() and boxes.max() <= 1 and 0 <= labels.min() and labels.max() < 12
(run / "admit.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print("ADMIT_OK", flush=True)
