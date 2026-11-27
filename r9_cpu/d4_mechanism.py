"""Why does raw RT (no NMS) hurt WBF? Decompose on the add-w1 13-member fusion.
Variants (all same clusters as add-w1 = ensemble_boxes' own matcher; only score/geometry formulas change):
  raw        : stock WBF, RT raw boxes
  nms        : RT class-aware NMS .7 first (preregistered = YOLO members' NMS)
  raw_geo_noRT   : RT votes in score, but coordinates computed from non-RT members (if any)
  raw_score_noRT : RT moves coordinates, but score uses non-RT members only (F1-style formula, M=12)
Also cluster census: RT boxes per cluster, clusters made only of RT boxes, same-model repeated votes."""
from collections import Counter
import numpy as np
from r8_e0 import metrics
from r9_cpu.base import load
from r9_cpu.d2_rt_duplicates_lib import nms
from r9_cpu.util import dump
from r9_cpu.wbf_trace import trace, to_box
from postproc_eval import submit

d = load()
stems, channels, W = d["stems"], d["channels"], d["weights"]
M = len(channels)


def build(rt, mode):
    rows, census = {}, Counter()
    for s in stems:
        per = [d["members"][c][s] for c in channels] + [rt[s]]
        cl, w = trace(per, W + [1.0])
        out = []
        for c in cl:
            r = c["rows"]; is_rt = r[:, 3] == M
            n = len(r)
            census["clusters"] += 1
            census["rt_boxes"] += int(is_rt.sum())
            census["rt_only"] += int(is_rt.all())
            census["rt_multi"] += int(is_rt.sum() > 1)
            census["yolo_multi_same_model"] += int(any(v > 1 for v in Counter(r[~is_rt, 3]).values()))
            def geo(x):
                sc = x[:, 1]; return (sc[:, None] * x[:, 4:]).sum(0) / sc.sum()
            def score(x, ww):
                return x[:, 1].sum() / len(x) * min(len(ww), len(x)) / ww.sum()
            if mode in ("raw", "nms"):
                g, sc = geo(r), score(r, w)
            elif mode == "geo_noRT":
                g = geo(r[~is_rt]) if (~is_rt).any() else geo(r); sc = score(r, w)
            elif mode == "score_noRT":
                g = geo(r); sc = score(r[~is_rt], w[:M]) if (~is_rt).any() else 0.0
            out.append(to_box(c["label"], g, sc))
        rows[s] = submit(out, 0)
    return rows, census


res = {}
for name, rt, mode in (("raw", d["rt"], "raw"), ("nms", {s: nms(d["rt"][s], .7) for s in stems}, "nms"),
                       ("raw_geo_noRT", d["rt"], "geo_noRT"), ("raw_score_noRT", d["rt"], "score_noRT"),
                       ("nms_geo_noRT", {s: nms(d["rt"][s], .7) for s in stems}, "geo_noRT"),
                       ("nms_score_noRT", {s: nms(d["rt"][s], .7) for s in stems}, "score_noRT")):
    rows, census = build(rt, mode)
    m = metrics(d["truth"], rows)
    res[name] = {"mAP": m["mAP50-95"], "AP50": m["mAP50"], "AP75": m["AP75"], "AP90": m["AP90"], "AP95": m["by_iou"]["0.95"], "census": dict(census)}
    print(f"{name:16s} mAP {m['mAP50-95']*100:6.2f} AP50 {m['mAP50']*100:6.2f} AP75 {m['AP75']*100:6.2f} AP90 {m['AP90']*100:6.2f} AP95 {m['by_iou']['0.95']*100:5.2f} | {dict(census)}", flush=True)
dump("runs/val/mmd-r9-cpu/d4_mechanism.json", res)
