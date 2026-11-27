"""R10-d3: paired scene-block bootstrap (364 scene groups, 200 draws, seed 20261127) on d1 predictions."""
import pickle, numpy as np
from collections import defaultdict
from e05_competition_eval import score_competition
from r10_cpu.base import load, OUT
from r9_cpu.util import scene_map, dump

d = load(); P = pickle.load(open(OUT / "d1_preds.pkl", "rb"))
groups = defaultdict(list)
for s in d["stems"]: groups[scene_map()[s]].append(s)
keys = sorted(groups); rng = np.random.default_rng(20261127)
PAIRS = {
    "RT4+Y26w1 vs RT4": ("F1+RT4+Y26w1", "F1+RT4 (R9-B enhanced ref)"),
    "RT4+Y26w4 vs RT4": ("F1+RT4+Y26w4", "F1+RT4 (R9-B enhanced ref)"),
    "Y26w1 vs F1 (no RT)": ("F1+Y26w1 (no RT)", "F1"),
    "Y26w4 vs F1 (no RT)": ("F1+Y26w4 (no RT)", "F1"),
    "r0->Y26 vs drop r0": ("F1+RT4 r0->Y26w1", "F1+RT4 -r0 (drop control)"),
    "b2l->Y26 vs drop b2l": ("F1+RT4 b2long_1024->Y26w1", "F1+RT4 -b2long_1024 (drop control)"),
    "r0+b2l->Y26w2 vs drop both": ("F1+RT4 r0+b2long_1024->Y26w2", "F1+RT4 -r0-b2long_1024 (drop control)"),
    "r0->Y26 vs F1+RT4": ("F1+RT4 r0->Y26w1", "F1+RT4 (R9-B enhanced ref)"),
    "drop r0 vs F1+RT4": ("F1+RT4 -r0 (drop control)", "F1+RT4 (R9-B enhanced ref)"),
}
need = sorted({n for p in PAIRS.values() for n in p})
diffs = {k: [] for k in PAIRS}
for b in range(200):
    pick = [keys[i] for i in rng.integers(0, len(keys), len(keys))]
    truth, preds = {}, {n: {} for n in need}
    for j, g in enumerate(pick):
        for s in groups[g]:
            t = f"{s}#{j}"; truth[t] = d["truth"][s]
            for n in need: preds[n][t] = P[n][s]
    sc = {n: score_competition(truth, preds[n])["mAP50-95"] for n in need}
    for k, (a, c) in PAIRS.items(): diffs[k].append((sc[a] - sc[c]) * 100)
    if b % 20 == 19: print("boot", b + 1, flush=True)
out = {k: {"mean_pp": float(np.mean(v)), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))], "pos_frac": float(np.mean(np.array(v) > 0))} for k, v in diffs.items()}
dump(OUT / "d3_bootstrap.json", out)
for k, v in out.items(): print(k, v)
