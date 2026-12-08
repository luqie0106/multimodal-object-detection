"""R10-d6: pre-registered single-form hypothesis (no grid): cross-family agreement rescoring on F1+RT4.
s' = s * sqrt(a_f * a_r); a_f = best same-class IoU of the final box with F1-only fused boxes, a_r = with RT-NMS.7 boxes. No fitting, no GT."""
import pickle, numpy as np
from collections import defaultdict
from e05_competition_eval import score_competition, Box
from r9_cpu.d2_rt_duplicates_lib import nms
from r9_cpu.util import arr, iou_matrix, dump, scene_map
from r10_cpu.base import load, OUT

d = load(); P = pickle.load(open(OUT / "d1_preds.pkl", "rb"))
base, f1 = P["F1+RT4 (R9-B enhanced ref)"], P["F1"]
new = {}
for s in d["stems"]:
    rt = nms(d["rt"][s], .7); rc, rx, _ = arr(rt); fc, fx, _ = arr(f1[s]); out = []
    for b in base[s]:
        x = np.array(b.xyxy, float)[None]
        def agree(c_arr, x_arr):
            if len(x_arr) == 0: return 0.0
            m = iou_matrix(x, x_arr)[0] * (c_arr == b.category); return float(m.max())
        a = (agree(fc, fx) * agree(rc, rx)) ** .5
        out.append(Box(b.category, b.xywh, b.confidence * a))
    new[s] = out
sc0 = score_competition(d["truth"], base); sc1 = score_competition(d["truth"], new)
print("base", sc0["mAP50-95"], "agreement-rescore", sc1["mAP50-95"], "AP75", sc0["AP75"], sc1["AP75"], "AP90", sc0["by_iou"]["0.90"], sc1["by_iou"]["0.90"], flush=True)
groups = defaultdict(list)
for s in d["stems"]: groups[scene_map()[s]].append(s)
keys = sorted(groups); rng = np.random.default_rng(20261127); diffs = []
for b in range(100):
    pick = [keys[i] for i in rng.integers(0, len(keys), len(keys))]
    t, p0, p1 = {}, {}, {}
    for j, g in enumerate(pick):
        for s in groups[g]: k = f"{s}#{j}"; t[k] = d["truth"][s]; p0[k] = base[s]; p1[k] = new[s]
    diffs.append((score_competition(t, p1)["mAP50-95"] - score_competition(t, p0)["mAP50-95"]) * 100)
res = {"base": sc0["mAP50-95"], "rescored": sc1["mAP50-95"], "delta_pp": (sc1["mAP50-95"] - sc0["mAP50-95"]) * 100,
       "ap_by_iou_base": sc0["by_iou"], "ap_by_iou_rescored": sc1["by_iou"],
       "boot100": {"mean": float(np.mean(diffs)), "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))], "pos_frac": float((np.array(diffs) > 0).mean())}}
dump(OUT / "d6_agreement_rescore.json", res); print(res["boot100"], res["delta_pp"])
