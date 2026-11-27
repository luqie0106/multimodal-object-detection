"""D: two-stage fusion. Stage1 fuses views of one trained model (stock WBF, iou .75, view weights as in F1);
stage2 fuses model-level outputs. Two fixed family-weight schemes (no search): 'sum' = sum of F1 view weights, 'equal' = 1 each.
RT enters with NMS .7 (preregistered) as its own family, weight 1."""
import numpy as np
from postproc_eval import fuse, submit
from r8_e0 import metrics
from r9_cpu.base import load
from r9_cpu.d2_rt_duplicates_lib import nms
from r9_cpu.util import dump

d = load(); stems, ch, W = d["stems"], d["channels"], d["weights"]
w = dict(zip(ch, W))
FAM = {"A": ["a1024", "a1152", "a1024_flip"], "B": ["b1152", "b1024_flip"], "B2L": ["b2long_1024", "b2long_1280"],
       "R0": ["r0_1024"], "R1": ["r1_1280", "r1_1280_flip", "r1_1536", "r1_tiles_2x2"]}
assert sorted(sum(FAM.values(), [])) == sorted(ch)
rt = {s: nms(d["rt"][s], .7) for s in stems}
res = {}
for use_rt in (False, True):
    for scheme in ("sum", "equal"):
        rows = {}
        for s in stems:
            outs, ws = [], []
            for f, vs in FAM.items():
                outs.append(fuse([d["members"][v][s] for v in vs], .75, [w[v] for v in vs]) if len(vs) > 1 else d["members"][vs[0]][s])
                ws.append(sum(w[v] for v in vs) if scheme == "sum" else 1.0)
            if use_rt:
                outs.append(rt[s]); ws.append(1.0)
            rows[s] = submit(fuse(outs, .75, ws), 0)
        m = metrics(d["truth"], rows)
        k = f"{'RT+' if use_rt else ''}hier-{scheme}"
        res[k] = {x: m[x] for x in ("mAP50-95", "mAP50", "AP75", "AP90")} | {"AP95": m["by_iou"]["0.95"]}
        print(f"{k:16s} mAP {m['mAP50-95']*100:.2f} AP50 {m['mAP50']*100:.2f} AP75 {m['AP75']*100:.2f} AP90 {m['AP90']*100:.2f} AP95 {m['by_iou']['0.95']*100:.2f}", flush=True)
dump("runs/val/mmd-r9-cpu/d6_hierarchical.json", res)
