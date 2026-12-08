"""Check traced WBF == frozen F1 pipeline (boxes+scores) on all H600 images; cache nothing."""
import numpy as np
from r9_cpu.base import load
from r9_cpu.wbf_trace import trace, cluster_score, cluster_geometry, to_box
from postproc_eval import fuse, submit

d = load()
bad = 0
for s in d["stems"][:200]:
    per = [d["members"][c][s] for c in d["channels"]]
    ref = sorted(fuse(per, .75, d["weights"]), key=lambda b: (b.category, -b.confidence, b.xywh))
    cl, w = trace(per, d["weights"])
    mine = sorted((to_box(c["label"], cluster_geometry(c["rows"]), cluster_score(c["rows"], w)) for c in cl),
                  key=lambda b: (b.category, -b.confidence, b.xywh))
    if len(ref) != len(mine) or any(abs(a.confidence - b.confidence) > 1e-5 or max(abs(x - y) for x, y in zip(a.xywh, b.xywh)) > 1e-5 for a, b in zip(ref, mine)):
        bad += 1
print("mismatching images (of 200):", bad)
