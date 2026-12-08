"""E8: PARTIAL V06 transfer diagnostic. Replaces the 4 R1 channels by Train2000 R1-full H600 caches (F2-replace members);
r0/b2long/RT stay Train1400 (RTfull/r0_full/b2long_full H600 caches do not exist). TRAIN-OVERLAP: mechanism diagnostic only, no tuning.
Frozen recipes only (from the independent H600 study): DEIM native NMS.7, add w4 and b11 w4."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from e05_competition_eval import score_competition
from postproc_eval import fuse, submit
from r9_cpu.base import read_rows
from r9_cpu.d2_rt_duplicates_lib import nms
from r9_cpu.util import scene_map
from r13_cpu.base import load, OUT

d = load(); stems, ch, w, M = d["stems"], list(d["channels"]), list(d["weights"]), d["members"]
W = dict(zip(ch, w)); rt = d["rt_nms"]
C = Path("runs/val/mmd-r13-cache/r1full-holdout")
MAP = {"r1_1280": "r1full_1280", "r1_1280_flip": "r1full_1280_flip", "r1_1536": "r1full_1536", "r1_tiles_2x2": "r1full_tiles_2x2"}
M2 = dict(M)
for c, f in MAP.items():
    rows = read_rows(C / f"{f}.json.gz"); assert rows.keys() == M[c].keys(), c; M2[c] = rows
deim = {s: nms(d["deim_native"][s], .7) for s in stems}


def run(members, bank=None, bw=0, scale=1.0):
    o = {}
    for s in stems:
        v = [members[c][s] for c in ch]; ws = [W[c] * scale for c in ch]
        if bank is not None: v.append(bank[s]); ws.append(bw)
        v.append(rt[s]); ws.append(4.0)
        o[s] = submit(fuse(v, .75, ws), 0)
    return o


BASE = "F2r+RT1400 (partial-V06 base)"
cases = {BASE: run(M2),
         "+DEIM nms add w4": run(M2, deim, 4),
         "+DEIM nms b11 w4": run(M2, deim, 4, 7 / 11),
         "+DEIM nms add w1": run(M2, deim, 1),
         "F1+RT4 (clean base, ref)": run(M),
         "+DEIM nms add w4 (clean, ref)": run(M, deim, 4)}
sc = {n: score_competition(d["truth"], p) for n, p in cases.items()}
for n, s in sc.items():
    print(f"{n:34s} mAP {s['mAP50-95']*100:.4f} AP50 {s['mAP50']*100:.2f} AP75 {s['AP75']*100:.2f} "
          f"AP90 {s['by_iou']['0.90']*100:.2f} AP95 {s['by_iou']['0.95']*100:.2f}", flush=True)
b = sc[BASE]["mAP50-95"]
print("deltas vs partial-V06 base (pp):", {n: round((s["mAP50-95"] - b) * 100, 3) for n, s in sc.items() if n.startswith("+DEIM") and "clean" not in n})

# paired scene-block bootstrap (200 draws, seed 20261128)
sm = scene_map(); g = defaultdict(list)
for s in stems: g[sm[s]].append(s)
keys = sorted(g); rng = np.random.default_rng(20261128)
names = ("+DEIM nms add w4", "+DEIM nms b11 w4")
dif = {k: [] for k in names}
for _ in range(200):
    pick = [keys[i] for i in rng.integers(0, len(keys), len(keys))]
    t = {}; P = {n: {} for n in (BASE, *names)}
    for j, k in enumerate(pick):
        for s in g[k]:
            u = f"{s}#{j}"; t[u] = d["truth"][s]
            for n in P: P[n][u] = cases[n][s]
    bb = score_competition(t, P[BASE])["mAP50-95"]
    for n in names: dif[n].append((score_competition(t, P[n])["mAP50-95"] - bb) * 100)
boot = {n: {"mean_pp": float(np.mean(v)), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
            "pos_frac": float(np.mean(np.array(v) > 0))} for n, v in dif.items()}
print(json.dumps(boot, indent=1))
json.dump({"scores": {n: {"mAP": s["mAP50-95"], "AP50": s["mAP50"], "AP75": s["AP75"], "AP90": s["by_iou"]["0.90"], "AP95": s["by_iou"]["0.95"]}
                      for n, s in sc.items()},
           "bootstrap": boot,
           "scope": "PARTIAL V06: R1-full (4 channels) train-overlap; r0/b2long/RT Train1400; mechanism diagnostic only"},
          open(OUT / "e8_partial_v06_transfer.json", "w"), indent=1)
