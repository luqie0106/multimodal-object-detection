"""R10-d7: does view multiplicity inside the YOLO family matter? Ablate flip / scale+tile views from F1, with and without RT-NMS.7.
RT weight either fixed 4 or share-held (RT share of total weight = 4/15 as in the reference)."""
import json
from postproc_eval import fuse, submit
from r9_cpu.d2_rt_duplicates_lib import nms
from e05_competition_eval import score_competition
from r9_cpu.util import dump
from r10_cpu.base import load, OUT

d = load(); stems, ch, w, M = d["stems"], list(d["channels"]), list(d["weights"]), d["members"]
W = dict(zip(ch, w)); rt = {s: nms(d["rt"][s], .7) for s in stems}
FLIP = ("b1024_flip", "a1024_flip", "r1_1280_flip"); EXTRA = ("a1152", "b1152", "r1_1536", "r1_tiles_2x2", "b2long_1280")
SETS = {"F1 (12 views)": ch, "no flips (9)": [c for c in ch if c not in FLIP], "no scale/tile extras (7)": [c for c in ch if c not in EXTRA],
        "minimal 4 (a1024,b2long_1024,r0_1024,r1_1280)": ["a1024", "b2long_1024", "r0_1024", "r1_1280"]}
res = {}
for name, keep in SETS.items():
    mass = sum(W[c] for c in keep)
    for label, rtw in (("noRT", 0), ("RT w4", 4.0), ("RT share-held 4/15", 4.0 / 11 * mass)):
        out = {}
        for s in stems:
            views = [M[k][s] for k in keep]; ws = [W[k] for k in keep]
            if rtw: views.append(rt[s]); ws.append(rtw)
            out[s] = submit(fuse(views, .75, ws), 0)
        sc = score_competition(d["truth"], out)
        res[f"{name} | {label}"] = {"yolo_mass": mass, "rt_w": rtw, "mAP": sc["mAP50-95"], "AP75": sc["AP75"], "AP90": sc["by_iou"]["0.90"]}
        print(f"{name:48s} {label:20s} massY {mass:5.1f} rtw {rtw:5.2f} mAP {sc['mAP50-95']*100:.3f} AP75 {sc['AP75']*100:.2f} AP90 {sc['by_iou']['0.90']*100:.2f}", flush=True)
dump(OUT / "d7_view_multiplicity.json", res)
