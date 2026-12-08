"""Sensitivity: RT(NMS.7) add-weight {1,2,3,4} vs F1, delta per 5 scene-block folds (blocks assigned round-robin in sorted order). Not a selection."""
from collections import defaultdict
import numpy as np
from postproc_eval import fuse, submit
from r8_e0 import delta, metrics
from r9_cpu.base import load
from r9_cpu.d2_rt_duplicates_lib import nms
from r9_cpu.util import dump, scene_map
import pickle

d = load(); stems, ch, W = d["stems"], d["channels"], d["weights"]
rt = {s: nms(d["rt"][s], .7) for s in stems}
f1 = pickle.load(open("runs/val/mmd-r9-cpu/d3_cases.pkl", "rb"))["F1"]
scenes = scene_map(); blocks = defaultdict(list)
for s in stems: blocks[scenes[s]].append(s)
keys = sorted(blocks); fold = {s: i % 5 for i, k in enumerate(keys) for s in blocks[k]}
out = {}
for w in (1, 2, 3, 4):
    rows = {s: submit(fuse([d["members"][c][s] for c in ch] + [rt[s]], .75, W + [float(w)]), 0) for s in stems}
    full = delta(metrics(d["truth"], f1), metrics(d["truth"], rows))
    per = []
    for f in range(5):
        ss = [s for s in stems if fold[s] == f]
        t = {s: d["truth"][s] for s in ss}
        per.append(delta(metrics(t, {s: f1[s] for s in ss}), metrics(t, {s: rows[s] for s in ss}))["mAP50-95"])
    out[w] = {"full_mAP_pp": full["mAP50-95"], "AP90_pp": full["AP90"], "fold_mAP_pp": per}
    print(f"w={w}: full {full['mAP50-95']:+.2f} AP90 {full['AP90']:+.2f} folds {[round(x,2) for x in per]}", flush=True)
dump("runs/val/mmd-r9-cpu/d8_weight_folds.json", out)
