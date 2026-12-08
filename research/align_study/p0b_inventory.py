"""P0-B step 1: Train1400 inventory (sizes, scene, classes, box sizes). CPU, header-only reads. Run on tx."""
import json, sys
from pathlib import Path, PureWindowsPath
from PIL import Image

ROOT = Path.home() / "projects/mmd"
DS = ROOT / "datasets/Train2000"
split = [PureWindowsPath(l.strip()).stem for l in (ROOT / ".e02-split/multimodal_train_70.txt").read_text().splitlines() if l.strip()]
hold = [PureWindowsPath(l.strip()).stem for l in (ROOT / ".e02-split/multimodal_val_30.txt").read_text().splitlines() if l.strip()]
scene = json.loads((ROOT / "runs/val/mmd-r4a-scene-reviewed.json").read_text())["scene_groups"]
vis = {p.stem: p for p in (DS / "visible").iterdir()}
ir = {p.stem: p for p in (DS / "infrared").iterdir()}
out = {"n_train": len(split), "n_hold": len(hold), "overlap": len(set(split) & set(hold)), "items": []}
for s in split:
    v, i = vis[s], ir[s]
    with Image.open(v) as a, Image.open(i) as b:
        vs, isz, vm, im = a.size, b.size, a.mode, b.mode
    boxes = []
    lp = DS / "labels" / f"{s}.txt"
    for line in lp.read_text().splitlines():
        f = line.split()
        if len(f) >= 5:
            boxes.append([int(float(f[0]))] + [float(x) for x in f[1:5]])
    out["items"].append({"stem": s, "vis": v.name, "ir": i.name, "vis_size": vs, "ir_size": isz, "vis_mode": vm, "ir_mode": im, "scene": scene.get(s), "boxes": boxes})
json.dump(out, open(sys.argv[1], "w"))
from collections import Counter
print("train", len(split), "hold", len(hold), "overlap", out["overlap"])
print("size pairs", Counter((tuple(x["vis_size"]), tuple(x["ir_size"])) for x in out["items"]).most_common(10))
print("modes", Counter((x["vis_mode"], x["ir_mode"]) for x in out["items"]).most_common(10))
print("classes", sorted(Counter(b[0] for x in out["items"] for b in x["boxes"]).items()))
print("n scenes", len({x["scene"] for x in out["items"]}))
