"""Paired scene-block bootstrap (200 draws, seed 8, same scheme as r8_e0.bootstrap) for the R9 candidates vs frozen F1:
  nms-add-w1 (RT NMS.7 added, weight 1), RT+hier-equal (two-stage, 6 equal-weight families). Descriptive; 2 of 2 hier schemes tried, so no multiplicity correction."""
import pickle
from collections import defaultdict
from random import Random
import numpy as np
from postproc_eval import fuse, submit
from r8_e0 import delta, metrics
from r9_cpu.base import load
from r9_cpu.d2_rt_duplicates_lib import nms
from r9_cpu.util import dump, scene_map

d = load(); stems, ch, W = d["stems"], d["channels"], d["weights"]
w = dict(zip(ch, W))
FAM = {"A": ["a1024", "a1152", "a1024_flip"], "B": ["b1152", "b1024_flip"], "B2L": ["b2long_1024", "b2long_1280"],
       "R0": ["r0_1024"], "R1": ["r1_1280", "r1_1280_flip", "r1_1536", "r1_tiles_2x2"]}
rt = {s: nms(d["rt"][s], .7) for s in stems}
old = pickle.load(open("runs/val/mmd-r9-cpu/d3_cases.pkl", "rb"))
cases = {"F1": old["F1"], "nms-add-w1": old["add-w1"], "RT+hier-equal": {}}
for s in stems:
    outs = [fuse([d["members"][v][s] for v in vs], .75, [w[v] for v in vs]) if len(vs) > 1 else d["members"][vs[0]][s] for vs in FAM.values()]
    cases["RT+hier-equal"][s] = submit(fuse(outs + [rt[s]], .75, [1.0] * (len(outs) + 1)), 0)
pickle.dump(cases, open("runs/val/mmd-r9-cpu/d7_cases.pkl", "wb"))
scenes = scene_map(); blocks = defaultdict(list)
for s in stems: blocks[scenes[s]].append(s)
blocks = [blocks[k] for k in sorted(blocks)]
rng = Random(8); draws = {n: [] for n in cases if n != "F1"}
for it in range(200):
    sampled = sorted(s for b in rng.choices(blocks, k=len(blocks)) for s in b)
    gt = {i: d["truth"][s] for i, s in enumerate(sampled)}
    sc = {n: metrics(gt, {i: r[s] for i, s in enumerate(sampled)}) for n, r in cases.items()}
    for n in draws: draws[n].append(delta(sc["F1"], sc[n]))
    if (it + 1) % 50 == 0: print("draw", it + 1, flush=True)
out = {}
for n, v in draws.items():
    out[n] = {k: {"mean_pp": float(np.mean([r[k] for r in v])), "ci95_pp": np.percentile([r[k] for r in v], [2.5, 97.5]).tolist(),
                  "positive_fraction": float(np.mean([r[k] > 0 for r in v]))} for k in ("mAP50-95", "mAP50", "AP75", "AP90")}
    print(n, {k: (round(x["mean_pp"], 2), np.round(x["ci95_pp"], 2).tolist(), x["positive_fraction"]) for k, x in out[n].items()})
dump("runs/val/mmd-r9-cpu/d7_boot_hier.json", out)
