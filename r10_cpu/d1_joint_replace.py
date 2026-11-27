"""R10-d1: YOLO26 joint fusion with F1 + RT-NMS.7 (R9-B enhanced reference) and controlled YOLO11-slot replacement.
Fixed small design (no weight grid): Y26 weight in {1,4}; replacement uses the removed weight mass. CPU replay only."""
import gzip, json, pickle, sys
from pathlib import Path
from postproc_eval import fuse, submit
from r9_cpu.d2_rt_duplicates_lib import nms
from e05_competition_eval import score_competition, CLASSES
from r10_cpu.base import load, OUT

RTW = 4.0
d = load()
stems, ch, w, M = d["stems"], list(d["channels"]), list(d["weights"]), d["members"]
rt = {s: nms(d["rt"][s], .7) for s in stems}
y26 = d["y26"]
W = dict(zip(ch, w))

def cfg(drop=(), y=None, rtw=RTW):
    keep = [c for c in ch if c not in drop]
    return {"keep": keep, "y": y, "rtw": rtw}

CASES = {
    "F1": cfg(rtw=0),
    "F1+RT4 (R9-B enhanced ref)": cfg(),
    "F1+Y26w1 (no RT)": cfg(y=1, rtw=0),
    "F1+Y26w4 (no RT)": cfg(y=4, rtw=0),
    "F1+RT4+Y26w1": cfg(y=1),
    "F1+RT4+Y26w4": cfg(y=4),
    "F1+RT4 -r0 (drop control)": cfg(drop=("r0_1024",)),
    "F1+RT4 r0->Y26w1": cfg(drop=("r0_1024",), y=1),
    "F1+RT4 -b2long_1024 (drop control)": cfg(drop=("b2long_1024",)),
    "F1+RT4 b2long_1024->Y26w1": cfg(drop=("b2long_1024",), y=1),
    "F1+RT4 -r0-b2long_1024 (drop control)": cfg(drop=("r0_1024", "b2long_1024")),
    "F1+RT4 r0+b2long_1024->Y26w2": cfg(drop=("r0_1024", "b2long_1024"), y=2),
}

def run(c):
    out = {}
    for s in stems:
        views = [M[k][s] for k in c["keep"]]; ws = [W[k] for k in c["keep"]]
        if c["y"]: views.append(y26[s]); ws.append(c["y"])
        if c["rtw"]: views.append(rt[s]); ws.append(c["rtw"])
        out[s] = submit(fuse(views, .75, ws), 0)
    return out

preds, scores = {}, {}
for name, c in CASES.items():
    preds[name] = run(c)
    sc = score_competition(d["truth"], preds[name])
    scores[name] = sc
    print(f"{name:42s} mAP {sc['mAP50-95']*100:.4f} AP50 {sc['mAP50']*100:.3f} AP75 {sc['AP75']*100:.3f} AP90 {sc['by_iou']['0.90']*100:.3f} AP95 {sc['by_iou']['0.95']*100:.3f}", flush=True)
OUT.mkdir(parents=True, exist_ok=True)
pickle.dump(preds, open(OUT / "d1_preds.pkl", "wb"))
json.dump({n: {"mAP50-95": s["mAP50-95"], "mAP50": s["mAP50"], "AP75": s["AP75"], "by_iou": s["by_iou"],
               "per_class": {k: v["AP50-95"] for k, v in s["per_class"].items()}, "cfg": CASES[n]} for n, s in scores.items()},
          open(OUT / "d1_joint_replace.json", "w"), indent=1)
