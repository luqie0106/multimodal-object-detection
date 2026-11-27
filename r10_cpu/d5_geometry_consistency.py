"""R10-d5: do independent architectures share the same box error vs GT? (diagnostic, uses GT). Also RT novel/seen from E0 raw JSON."""
import json, numpy as np
from e05_competition_eval import top_predictions
from r10_cpu.base import load, OUT
from r9_cpu.util import arr, iou_matrix, dump

d = load()
models = {"RT": d["rt"], "Y26": d["y26"], "r0": d["members"]["r0_1024"], "r1": d["members"]["r1_1280"]}
rows = []
for s in d["stems"]:
    gt = d["truth"][s]
    if not gt: continue
    gc, gx, _ = arr(gt); best = {}
    for n, r in models.items():
        pr = top_predictions(r[s]); pc, px, _ = arr(pr)
        if len(px) == 0: best[n] = None; continue
        m = iou_matrix(gx, px) * (gc[:, None] == pc[None, :])
        best[n] = (m.argmax(1), m.max(1), px)
    if any(v is None for v in best.values()): continue
    for i in range(len(gt)):
        if all(best[n][1][i] >= .5 for n in models):
            bx = {n: best[n][2][best[n][0][i]] for n in models}
            rows.append({"gt": float(0), **{f"gt_{n}": float(best[n][1][i]) for n in models},
                         **{f"{a}_{b}": float(iou_matrix(bx[a][None], bx[b][None])[0, 0]) for a in models for b in models if a < b}})
res = {"n_gt_matched_by_all4": len(rows)}
for k in rows[0]:
    if k == "gt": continue
    v = np.array([r[k] for r in rows]); res[k] = {"mean": float(v.mean()), "median": float(np.median(v)), "frac_ge_.9": float((v >= .9).mean())}
dump(OUT / "d5_geometry_consistency.json", res)
for k, v in res.items(): print(k, v if not isinstance(v, dict) else {a: round(b, 3) for a, b in v.items()})
e0 = json.load(open("runs/val/mmd-r8-e0/job-20261126-172344/comparison.json"))
for sub, v in e0["single_model_same_class_scenes"]["subsets"].items():
    print("RT-E0", sub, {n: round(x["official12"]["mAP50-95"] * 100, 2) for n, x in v["scores"].items()})
