"""R10-d4: where is the 52.98 (F1+RT4) lost? Recall/class/loc decomposition + GT-guided localization-shrink sensitivity (diagnostic only, uses GT)."""
import pickle, copy, numpy as np
from e05_competition_eval import score_competition, top_predictions, Box
from r10_cpu.base import load, OUT
from r9_cpu.util import arr, iou_matrix, dump, scene_map, novel_set, CLASSES

d = load(); P = pickle.load(open(OUT / "d1_preds.pkl", "rb"))["F1+RT4 (R9-B enhanced ref)"]
novel = novel_set()
cnt = {"n": 0, "per_class": {}}
rows = []
for s in d["stems"]:
    gt = d["truth"][s]; pr = top_predictions(P[s])
    gc, gx, _ = arr(gt); pc, px, ps = arr(pr)
    m = iou_matrix(gx, px)  # [gt, pred]
    same = m * (gc[:, None] == pc[None, :]) if m.size else m
    for i, g in enumerate(gt):
        sb = same[i].max() if same.shape[1] else 0.0
        anyb = m[i].max() if m.shape[1] else 0.0
        area = (gx[i, 2] - gx[i, 0]) * (gx[i, 3] - gx[i, 1])
        rows.append((CLASSES[gc[i]], sb, anyb, area, s in novel))
cls = np.array([r[0] for r in rows]); sb = np.array([r[1] for r in rows]); ab = np.array([r[2] for r in rows]); area = np.array([r[3] for r in rows]); nv = np.array([r[4] for r in rows])
n = len(rows); out = {"gt": n}
out["best_same_class_iou_frac_ge"] = {str(t): float((sb >= t).mean()) for t in (.5, .75, .9, .95)}
cat = {"hit>=.75": float((sb >= .75).mean()), "loc .5-.75": float(((sb >= .5) & (sb < .75)).mean()),
       "loc .1-.5": float(((sb >= .1) & (sb < .5)).mean()), "wrong-class (other class iou>=.5, same<.5)": float(((sb < .5) & (ab >= .5)).mean()),
       "no box (<.1)": float((sb < .1).mean())}
out["gt_outcome"] = cat
q = np.quantile(area, [1 / 3, 2 / 3]); band = np.where(area < q[0], "small", np.where(area < q[1], "medium", "large"))
out["by_size_tercile"] = {b: {"n": int((band == b).sum()), **{f">= {t}": float((sb[band == b] >= t).mean()) for t in (.5, .75, .9)}} for b in ("small", "medium", "large")}
out["by_novel"] = {k: {"n": int((nv == v).sum()), **{f">= {t}": float((sb[nv == v] >= t).mean()) for t in (.5, .75, .9)}} for k, v in (("novel", True), ("seen", False))}
# localization-shrink sensitivity: move each pred toward its best same-class GT (IoU>=.5) by alpha
def shrink(alpha):
    out_p = {}
    for s in d["stems"]:
        gt = d["truth"][s]; pr = P[s]; gc, gx, _ = arr(gt)
        res = []
        for b in pr:
            x = np.array(b.xyxy, float)
            if len(gt):
                mm = iou_matrix(x[None], gx)[0] * (gc == b.category)
                j = int(mm.argmax())
                if mm[j] >= .5: x = x + alpha * (gx[j] - x)
            res.append(Box(b.category, tuple(_xyxy_to_xywh(x)), b.confidence))
        out_p[s] = res
    return out_p
def _xyxy_to_xywh(x): return ((x[0] + x[2]) / 2, (x[1] + x[3]) / 2, x[2] - x[0], x[3] - x[1])
base = score_competition(d["truth"], P)
out["shrink_sensitivity"] = {"0.0": {"mAP": base["mAP50-95"], "AP90": base["by_iou"]["0.90"]}}
for a in (.1, .2, .4):
    sc = score_competition(d["truth"], shrink(a))
    out["shrink_sensitivity"][str(a)] = {"mAP": sc["mAP50-95"], "AP75": sc["AP75"], "AP90": sc["by_iou"]["0.90"]}
    print("shrink", a, sc["mAP50-95"], flush=True)
out["ap_by_iou"] = base["by_iou"]
dump(OUT / "d4_bottleneck.json", out)
import json; print(json.dumps(out, indent=1))
