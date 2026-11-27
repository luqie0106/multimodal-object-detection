"""RT class-aware NMS(.7, preregistered = YOLO members' NMS) before WBF: official scores, per-class/scene, paired scene bootstrap.
Variants and names mirror E0 (replace-r0-w1 / add-w1 / add-w0.5) so r8_e0.bootstrap can be reused unchanged."""
import pickle
import sys
from collections import defaultdict
from statistics import mean

import numpy as np
from postproc_eval import fuse, submit
from r8_e0 import VARIANTS, bootstrap, delta, metrics, subset_comparison
from r9_cpu.base import load
from r9_cpu.d2_rt_duplicates_lib import nms
from r9_cpu.util import CLASSES, dump, novel_set, scene_map

REPEATS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
d = load()
stems, channels, weights = d["stems"], d["channels"], d["weights"]
rt = {s: nms(d["rt"][s], .7) for s in stems}
slot = channels.index("r0_1024")
cases = {"F1": {}, **{v: {} for v in VARIANTS}}
for s in stems:
    base = [d["members"][c][s] for c in channels]
    cases["F1"][s] = submit(fuse(base, .75, weights), 0)
    b = list(base); b[slot] = rt[s]
    cases[VARIANTS[0]][s] = submit(fuse(b, .75, weights), 0)
    for n, w in zip(VARIANTS[1:], (1, .5)):
        cases[n][s] = submit(fuse(base + [rt[s]], .75, list(weights) + [w]), 0)
pickle.dump(cases, open("runs/val/mmd-r9-cpu/d3_cases.pkl", "wb"))
scores = {n: metrics(d["truth"], r) for n, r in cases.items()}
single = {"RT_nms.7": metrics(d["truth"], rt), "RT_raw": metrics(d["truth"], d["rt"])}
iou_keys = ["0.50", "0.75", "0.90", "0.95"]
for n, sc in {**scores, **single}.items():
    print(f"{n:14s} mAP {sc['mAP50-95']*100:6.2f} AP50 {sc['mAP50']*100:6.2f} AP75 {sc['AP75']*100:6.2f} AP90 {sc['AP90']*100:6.2f} AP95 {sc['by_iou']['0.95']*100:6.2f} macro9 {sc['macro9']*100:6.2f}")
perclass = {n: {c: (scores[n]["per_class"][c]["AP50-95"] - scores["F1"]["per_class"][c]["AP50-95"]) * 100 for c in CLASSES} for n in VARIANTS}
for n in VARIANTS:
    print(n, {c: round(v, 2) for c, v in perclass[n].items()})
scenes = scene_map()
novel = novel_set()
sub = subset_comparison(d["truth"], cases, novel)
for k, v in sub["subsets"].items():
    print(k, v["images"], {n: round(x["same_class_macro"] * 100, 2) for n, x in v["scores"].items()})
# per-scene sign consistency of the replace variant (images-weighted share of positive scene deltas)
grouped = defaultdict(list)
for s in stems:
    grouped[scenes[s]].append(s)
pos = neg = 0
scene_delta = {}
for g, ss in grouped.items():
    tr = {s: d["truth"][s] for s in ss}
    if not any(tr.values()):
        continue
    f = metrics(tr, {s: cases["F1"][s] for s in ss})
    for n in VARIANTS:
        scene_delta.setdefault(n, {})[g] = (len(ss), delta(f, metrics(tr, {s: cases[n][s] for s in ss}))["mAP50-95"])
for n in VARIANTS:
    vals = scene_delta[n].values()
    print(n, "scenes>0:", sum(v > 0 for _, v in vals), "scenes<0:", sum(v < 0 for _, v in vals), "ties:", sum(v == 0 for _, v in vals))
boot = bootstrap(d["truth"], cases, scenes, REPEATS)
for n in VARIANTS:
    b = boot["variants"][n]
    print(n, "bootstrap", {k: (np.round(b[k]["ci95_pp"], 2).tolist(), round(b[k]["positive_fraction"], 3)) for k in ("mAP50-95", "AP75", "AP90", "mAP50")})
dump("runs/val/mmd-r9-cpu/d3_rt_nms_fusion.json", {"scores": scores, "single": single, "per_class_delta_pp": perclass,
     "same_class_scene": sub, "scene_delta": {n: {g: v for g, v in x.items()} for n, x in scene_delta.items()}, "bootstrap": boot})
