"""E1: single-model IoU curves + raw candidate-bank statistics (DEIM plain/native vs RT raw/NMS)."""
import json, numpy as np
from collections import defaultdict
from e05_competition_eval import score_competition, CLASSES
from postproc_eval import submit
from r9_cpu.util import arr, iou_matrix
from r13_cpu.base import load, OUT, JOB

d = load(); stems = d["stems"]; truth = d["truth"]
banks = {"DEIM": d["deim"], "DEIM-native": d["deim_native"], "RT-raw": d["rt"], "RT-nms.7": d["rt_nms"], "YOLO26": d["y26"]}
out = {"ap": {}, "stats": {}}
for n, b in banks.items():
    sc = score_competition(truth, {s: submit(b[s], 0) for s in stems})
    out["ap"][n] = {"mAP": sc["mAP50-95"], "by_iou": sc["by_iou"], "per_class": {k: v["AP50-95"] for k, v in sc["per_class"].items()}}
    cnt, confs, dup_same, dup_cross, pairs = [], [], 0, 0, 0
    for s in stems:
        c, x, p = arr(b[s]); cnt.append(len(c)); confs.extend(p.tolist())
        if len(c) > 1:
            m = iou_matrix(x, x); np.fill_diagonal(m, 0); same = c[:, None] == c[None, :]
            dup_same += int(((m > .7) & same).sum() // 2); dup_cross += int(((m > .7) & ~same).sum() // 2)
    cf = np.array(confs)
    out["stats"][n] = {"per_img_mean": float(np.mean(cnt)), "per_img_max": int(np.max(cnt)),
        "conf_q": {str(q): float(np.quantile(cf, q)) for q in (.1, .5, .9, .99)}, "n>0.3": int((cf > .3).sum()), "n>0.05": int((cf > .05).sum()),
        "dup_same_class_iou>.7": dup_same, "dup_cross_class_iou>.7": dup_cross}
    print(n, f"mAP {sc['mAP50-95']*100:.3f} AP50 {sc['mAP50']*100:.2f} AP75 {sc['AP75']*100:.2f} AP90 {sc['by_iou']['0.90']*100:.2f} AP95 {sc['by_iou']['0.95']*100:.2f}", json.dumps(out["stats"][n]), flush=True)
json.dump(out, open(OUT / "e1_single_and_stats.json", "w"), indent=1)
