"""E4: robustness of the DEIM-NMS candidates vs frozen F1+RT4: 5 scene folds, novel/shared, paired scene-block bootstrap (200, seed 20261128)."""
import json, pickle, numpy as np
from collections import defaultdict
from e05_competition_eval import score_competition
from r13_cpu.base import load, OUT
from r9_cpu.util import scene_map, novel_set

d = load(); stems = d["stems"]
P0 = pickle.load(open(OUT/"e0_preds.pkl","rb")); P2 = pickle.load(open(OUT/"e2_preds.pkl","rb")); P3 = pickle.load(open(OUT/"e3_preds.pkl","rb"))
BASE = "F1+RT4"
cand = {BASE: P0[BASE],
 "raw-native b11 w1 (R12)": P0["F1+RT4+DEIMnative(b11)"],
 "nms-native b11 w1": P2["native-nms0.7 b11 w1"],
 "nms-native b11 w4": P2["native-nms0.7 b11 w4"],
 "nms-plain b11 w4": P2["plain-nms0.7 b11 w4"],
 "nms-native add w4": P2["native-nms0.7 add w4"],
 "nms-native w4 -r0-b2l": P3["native w4 RT4 -r0_1024+b2long_1024"]}
sm = scene_map(); groups = defaultdict(list)
for s in stems: groups[sm[s]].append(s)
keys = sorted(groups); nov = novel_set()
def score(sub, names):
    t = {s: d["truth"][s] for s in sub}
    return {n: score_competition(t, {s: cand[n][s] for s in sub}) for n in names}
out = {"folds": {}, "subsets": {}, "bootstrap": {}}
names = [n for n in cand if n != BASE]
for k in range(5):
    sub = [s for i, g in enumerate(keys) if i % 5 == k for s in groups[g]]
    sc = score(sub, list(cand)); out["folds"][k] = {"n": len(sub), **{n: (sc[n]["mAP50-95"]-sc[BASE]["mAP50-95"])*100 for n in names}}
    print("fold", k, len(sub), {n: round(v, 3) for n, v in out["folds"][k].items() if n != "n"}, flush=True)
for nm, sub in (("novel", [s for s in stems if s in nov]), ("shared", [s for s in stems if s not in nov])):
    sc = score(sub, list(cand)); out["subsets"][nm] = {"n": len(sub), "base": sc[BASE]["mAP50-95"], **{n: (sc[n]["mAP50-95"]-sc[BASE]["mAP50-95"])*100 for n in names}}
    print(nm, len(sub), {n: round(v, 3) for n, v in out["subsets"][nm].items() if n not in ("n",)}, flush=True)
rng = np.random.default_rng(20261128); diffs = {n: [] for n in names}
for b in range(200):
    pick = [keys[i] for i in rng.integers(0, len(keys), len(keys))]
    truth, preds = {}, {n: {} for n in cand}
    for j, g in enumerate(pick):
        for s in groups[g]:
            t = f"{s}#{j}"; truth[t] = d["truth"][s]
            for n in cand: preds[n][t] = cand[n][s]
    base = score_competition(truth, preds[BASE])["mAP50-95"]
    for n in names: diffs[n].append((score_competition(truth, preds[n])["mAP50-95"]-base)*100)
    if b % 20 == 19: print("boot", b+1, flush=True)
for n, v in diffs.items():
    v = np.array(v); out["bootstrap"][n] = {"mean_pp": float(v.mean()), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))], "pos_frac": float((v > 0).mean())}
    print(n, out["bootstrap"][n], flush=True)
json.dump(out, open(OUT/"e4_robust.json","w"), indent=1)
