"""R10-d2: ranking/localization quality of YOLO26 vs RT vs r0 (top-100 as scored) + miss-overlap with RT/r0. H600, diagnostic."""
import numpy as np
from sklearn.metrics import roc_auc_score
from e05_competition_eval import top_predictions
from r10_cpu.base import load, OUT
from r9_cpu.util import same_class_iou, dump, spearman

d = load()
models = {"YOLO26": d["y26"], "RT": d["rt"], "r0_1024": d["members"]["r0_1024"], "r1_1280": d["members"]["r1_1280"]}
res, hit = {}, {}
for name, rows in models.items():
    conf, best, tp = [], [], {.5: [], .75: [], .9: []}
    gt_best = {}
    for s in d["stems"]:
        preds = top_predictions(rows[s]); gt = d["truth"][s]
        m = same_class_iou(gt, preds); c = np.array([p.confidence for p in preds]); n = len(preds)
        conf += list(c); best += list(m.max(1)) if m.size else [0.0] * n
        for thr in tp:
            used, flag = set(), np.zeros(n, bool)
            for i in np.argsort(-c, kind="stable"):
                if m.shape[1] == 0: break
                cand = [(m[i, j], j) for j in range(m.shape[1]) if j not in used and m[i, j] >= thr]
                if cand: used.add(max(cand)[1]); flag[i] = True
            tp[thr] += list(flag)
        gt_best[s] = m.max(0) if m.size else np.zeros(len(gt))
    conf, best = np.array(conf), np.array(best)
    hit[name] = gt_best
    hitmask = best >= .5
    r = {"n": len(conf), "q": {str(q): float(np.quantile(conf, q)) for q in (.1, .5, .9, .99)},
         "spearman_conf_iou_hits": spearman(conf[hitmask], best[hitmask]),
         "median_iou_hits": float(np.median(best[hitmask])), "frac_hits_iou_ge_.9": float((best[hitmask] >= .9).mean())}
    for thr, v in tp.items(): r[f"auc_tp{thr}"] = float(roc_auc_score(np.array(v), conf))
    allb = np.concatenate(list(gt_best.values()))
    r["gt_covered"] = {str(t): float((allb >= t).mean()) for t in (.5, .75, .9)}
    res[name] = r
# miss overlap (GT-level, top100 same-class best IoU >= thr)
ov = {}
for a in ("YOLO26", "RT"):
    for b in ("r0_1024", "r1_1280", "RT", "YOLO26"):
        if a >= b and a != "YOLO26" or a == b: continue
        for t in (.5, .75, .9):
            A = np.concatenate([hit[a][s] for s in d["stems"]]) >= t; B = np.concatenate([hit[b][s] for s in d["stems"]]) >= t
            ma, mb = ~A, ~B
            phi = float(np.corrcoef(ma, mb)[0, 1])
            ov[f"{a}|{b}|{t}"] = {"miss_a": int(ma.sum()), "miss_b": int(mb.sum()), "both": int((ma & mb).sum()), "phi": phi}
res["overlap"] = ov
dump(OUT / "d2_y26_ranking.json", res)
for k, v in res.items():
    if k != "overlap": print(k, {x: (round(y, 3) if isinstance(y, float) else y) for x, y in v.items() if x != "q"})
for k, v in ov.items(): print(k, v)
