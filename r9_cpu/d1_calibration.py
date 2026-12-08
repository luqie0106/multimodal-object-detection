"""A: per-model confidence calibration / ranking quality on H600 (top-100 per image, as scored)."""
import numpy as np
from sklearn.metrics import roc_auc_score
from e05_competition_eval import top_predictions
from r9_cpu.base import load
from r9_cpu.util import arr, same_class_iou, dump, spearman, CLASSES

d = load()
models = {"RT": d["rt"], "r0_1024": d["members"]["r0_1024"], "r1_1280": d["members"]["r1_1280"],
          "b2long_1024": d["members"]["b2long_1024"], "a1024": d["members"]["a1024"], "b1152": d["members"]["b1152"]}
BINS = [0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.01]
out = {}
for name, rows in models.items():
    conf, best, tp50, tp75, tp90, cls = [], [], [], [], [], []
    for s in d["stems"]:
        preds = top_predictions(rows[s]); gt = d["truth"][s]
        m = same_class_iou(gt, preds)                       # [pred, gt]
        c = np.array([p.confidence for p in preds])
        n = len(preds)
        conf += list(c); cls += [p.category for p in preds]
        best += list(m.max(1)) if m.size else [0.0] * n
        for thr, store in ((.5, tp50), (.75, tp75), (.9, tp90)):
            used = set(); flag = np.zeros(n, bool)
            for i in np.argsort(-c, kind="stable"):
                if m.shape[1] == 0: break
                cand = [(m[i, j], j) for j in range(m.shape[1]) if j not in used and m[i, j] >= thr]
                if cand:
                    j = max(cand)[1]; used.add(j); flag[i] = True
            store += list(flag)
    conf, best = np.array(conf), np.array(best)
    tp50, tp75, tp90 = map(np.array, (tp50, tp75, tp90))
    res = {"n": int(len(conf)), "conf_quantiles": {q: float(np.quantile(conf, q)) for q in (.1, .5, .9, .99)},
           "auc_tp50": float(roc_auc_score(tp50, conf)), "auc_tp75": float(roc_auc_score(tp75, conf)),
           "auc_tp90": float(roc_auc_score(tp90, conf)), "bins": []}
    ece = 0.0
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        k = (conf >= lo) & (conf < hi)
        if k.sum() == 0: continue
        prec50 = float(tp50[k].mean()); prec75 = float(tp75[k].mean())
        ece += k.mean() * abs(prec50 - conf[k].mean())
        res["bins"].append({"lo": lo, "n": int(k.sum()), "mean_conf": float(conf[k].mean()), "prec50": prec50, "prec75": prec75,
                            "mean_best_iou": float(best[k].mean())})
    res["ece_vs_prec50"] = float(ece)
    hit = best >= .5      # among boxes overlapping a GT at >=.5: does confidence track localisation quality?
    res["spearman_conf_vs_iou_given_iou>=.5"] = spearman(conf[hit], best[hit])
    hi_conf = conf >= .5
    res["highconf_fp50_fraction"] = float((~tp50[hi_conf]).mean()); res["n_highconf"] = int(hi_conf.sum())
    lo_conf = conf < .1
    res["lowconf_tp50_count"] = int(tp50[lo_conf].sum()); res["tp50_total"] = int(tp50.sum())
    res["lowconf_tp75_count"] = int(tp75[lo_conf].sum()); res["tp75_total"] = int(tp75.sum())
    out[name] = res
dump("runs/val/mmd-r9-cpu/d1_calibration.json", out)
for n, r in out.items():
    print(f"{n:12s} n={r['n']:6d} q50={r['conf_quantiles'][0.5]:.3f} q90={r['conf_quantiles'][0.9]:.3f} AUC50={r['auc_tp50']:.3f} AUC75={r['auc_tp75']:.3f} AUC90={r['auc_tp90']:.3f} "
          f"ECE={r['ece_vs_prec50']:.3f} rho(conf,IoU|>.5)={r['spearman_conf_vs_iou_given_iou>=.5']:.3f} hiFP={r['highconf_fp50_fraction']:.3f} low<.1 TP75={r['lowconf_tp75_count']}/{r['tp75_total']}")
print("RT bins:"); [print("  ", b) for b in out["RT"]["bins"]]
print("r0 bins:"); [print("  ", b) for b in out["r0_1024"]["bins"]]
