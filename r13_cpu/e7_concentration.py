"""E7: per-class and largest-scene-omission concentration of the two candidate V08-style recipes vs F1+RT4 (H600, exploratory)."""
import json, pickle, numpy as np
from collections import defaultdict
from e05_competition_eval import score_competition
from r13_cpu.base import load, OUT
from r9_cpu.util import scene_map
d = load(); stems = d["stems"]; sm = scene_map()
P0 = pickle.load(open(OUT/"e0_preds.pkl","rb")); P2 = pickle.load(open(OUT/"e2_preds.pkl","rb"))
base = P0["F1+RT4"]; cands = {"nms-native add w4 (V08-form)": P2["native-nms0.7 add w4"], "nms-native b11 w4": P2["native-nms0.7 b11 w4"]}
groups = defaultdict(list)
for s in stems: groups[sm[s]].append(s)
big = sorted(groups, key=lambda g: (-len(groups[g]), str(g)))[:8]
sb = score_competition(d["truth"], base); out = {}
for n, c in cands.items():
    sc = score_competition(d["truth"], c)
    pc = {k: (sc["per_class"][k]["AP50-95"] - sb["per_class"][k]["AP50-95"]) * 100 for k in sb["per_class"]}
    om = []
    for g in big:
        keep = [s for s in stems if sm[s] != g]; t = {s: d["truth"][s] for s in keep}
        om.append(round((score_competition(t, {s: c[s] for s in keep})["mAP50-95"] - score_competition(t, {s: base[s] for s in keep})["mAP50-95"]) * 100, 3))
    out[n] = {"delta_pp": (sc["mAP50-95"]-sb["mAP50-95"])*100, "per_class_delta_pp": pc, "n_classes_positive": sum(v > 0 for v in pc.values()), "largest8_scene_omission_delta_pp": om,
              "dAP": {"AP50": (sc["mAP50"]-sb["mAP50"])*100, "AP75": (sc["AP75"]-sb["AP75"])*100, "AP90": (sc["by_iou"]["0.90"]-sb["by_iou"]["0.90"])*100, "AP95": (sc["by_iou"]["0.95"]-sb["by_iou"]["0.95"])*100}}
    print(n, round(out[n]["delta_pp"], 3), "classes+:", out[n]["n_classes_positive"], "/12", {k: round(v, 2) for k, v in pc.items()}, "omit8:", om, out[n]["dAP"], flush=True)
json.dump(out, open(OUT/"e7_concentration.json", "w"), indent=1)
