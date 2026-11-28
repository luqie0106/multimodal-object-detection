"""E6: decouple confidence (WBF) from geometry (DEIM box). Three pre-declared variants, no grid. Baseline = fused native-nms.7 b11 w4."""
import json, pickle, numpy as np
from e05_competition_eval import score_competition, Box
from r9_cpu.util import arr, iou_matrix
from r9_cpu.d2_rt_duplicates_lib import nms
from r13_cpu.base import load, OUT

d = load(); stems = d["stems"]
P2 = pickle.load(open(OUT/"e2_preds.pkl","rb")); P0 = pickle.load(open(OUT/"e0_preds.pkl","rb"))
fused = P2["native-nms0.7 b11 w4"]; deim = {s: nms(d["deim_native"][s], .7) for s in stems}
def xyxy(b): return b.xyxy
def modify(mode, thr_iou=.6, conf_min=0.0):
    out = {}
    for s in stems:
        fb = fused[s]; db = [b for b in deim[s] if b.confidence >= conf_min]
        c, x, p = arr(fb); dc, dx, dp = arr(db); new = []
        m = iou_matrix(x, dx) if len(dc) and len(c) else np.zeros((len(c), len(dc)))
        for i, b in enumerate(fb):
            if m.size:
                mm = np.where(dc == c[i], m[i], 0); j = int(mm.argmax())
                if mm[j] >= thr_iou:
                    g = db[j].xywh; f = b.xywh
                    xywh = g if mode == "snap" else tuple(.5*np.array(f)+.5*np.array(g))
                    new.append(Box(b.category, tuple(map(float, xywh)), b.confidence)); continue
            new.append(b)
        out[s] = new
    return out
V = {"fused native-nms b11 w4 (control)": lambda: fused,
     "snap to DEIM box (iou>=.6)": lambda: modify("snap"),
     "blend 50/50 with DEIM box (iou>=.6)": lambda: modify("blend"),
     "snap only if DEIM conf>=.3": lambda: modify("snap", conf_min=.3)}
res = {}
for n, f in V.items():
    sc = score_competition(d["truth"], f())
    res[n] = {"mAP": sc["mAP50-95"], "AP50": sc["mAP50"], "AP75": sc["AP75"], "AP90": sc["by_iou"]["0.90"], "AP95": sc["by_iou"]["0.95"]}
    print(f"{n:40s} mAP {sc['mAP50-95']*100:.4f} AP50 {sc['mAP50']*100:.2f} AP75 {sc['AP75']*100:.2f} AP90 {sc['by_iou']['0.90']*100:.2f} AP95 {sc['by_iou']['0.95']*100:.2f}", flush=True)
json.dump(res, open(OUT/"e6_localization_decouple.json","w"), indent=1)
