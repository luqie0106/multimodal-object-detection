"""R10-d8: value of RGBDT (A-family) members inside F1+RT-NMS.7 w4, vs dropping RGB-only members of similar weight mass. Paired scene bootstrap (100 draws)."""
import numpy as np
from collections import defaultdict
from postproc_eval import fuse, submit
from r9_cpu.d2_rt_duplicates_lib import nms
from e05_competition_eval import score_competition
from r9_cpu.util import dump, scene_map
from r10_cpu.base import load, OUT

d = load(); stems, ch, w, M = d["stems"], list(d["channels"]), list(d["weights"]), d["members"]
W = dict(zip(ch, w)); rt = {s: nms(d["rt"][s], .7) for s in stems}
A = ("a1024", "a1152", "a1024_flip")
CASES = {"full": [], "drop A-family (RGBDT, mass 1.5)": list(A),
         "drop b1152+b1024_flip (RGB, mass 2.0)": ["b1152", "b1024_flip"],
         "drop b1152+r1_tiles_2x2 (RGB, mass 1.5)": ["b1152", "r1_tiles_2x2"]}
P = {}
for n, drop in CASES.items():
    keep = [c for c in ch if c not in drop]; out = {}
    for s in stems:
        views = [M[k][s] for k in keep] + [rt[s]]; out[s] = submit(fuse(views, .75, [W[k] for k in keep] + [4.0]), 0)
    P[n] = out; sc = score_competition(d["truth"], out)
    print(f"{n:42s} mAP {sc['mAP50-95']*100:.3f} AP75 {sc['AP75']*100:.2f} AP90 {sc['by_iou']['0.90']*100:.2f}", flush=True)
groups = defaultdict(list)
for s in stems: groups[scene_map()[s]].append(s)
keys = sorted(groups); rng = np.random.default_rng(20261127); diffs = {n: [] for n in CASES if n != "full"}
for b in range(100):
    pick = [keys[i] for i in rng.integers(0, len(keys), len(keys))]; t = {}; p = {n: {} for n in CASES}
    for j, g in enumerate(pick):
        for s in groups[g]:
            k = f"{s}#{j}"; t[k] = d["truth"][s]
            for n in CASES: p[n][k] = P[n][s]
    base = score_competition(t, p["full"])["mAP50-95"]
    for n in diffs: diffs[n].append((score_competition(t, p[n])["mAP50-95"] - base) * 100)
res = {n: {"mean_pp": float(np.mean(v)), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))], "pos_frac": float((np.array(v) > 0).mean())} for n, v in diffs.items()}
dump(OUT / "d8_modality_members.json", res)
for n, v in res.items(): print("DELTA vs full", n, v)
