"""E5: DEIM error structure vs RT/YOLO and the fused systems: oracle recall by IoU, conf-vs-IoU rank quality, unique hits, loss of high-IoU candidates in fusion."""
import json, pickle, numpy as np
from postproc_eval import submit
from r9_cpu.util import arr, same_class_iou, spearman, gt_area_band
from r13_cpu.base import load, OUT
from r9_cpu.d2_rt_duplicates_lib import nms

d = load(); stems = d["stems"]; truth = d["truth"]
P0 = pickle.load(open(OUT/"e0_preds.pkl","rb")); P2 = pickle.load(open(OUT/"e2_preds.pkl","rb"))
banks = {"DEIM-native-raw": d["deim_native"], "DEIM-native-nms.7": {s: nms(d["deim_native"][s], .7) for s in stems},
         "RT-nms.7": d["rt_nms"], "YOLO11-r1_1280": d["members"]["r1_1280"], "YOLO11-r0_1024": d["members"]["r0_1024"],
         "F1+RT4": P0["F1+RT4"], "F1+RT4+DEIMnat-nms w4": P2["native-nms0.7 b11 w4"], "F1+RT4+DEIMnat-nms w1": P2["native-nms0.7 b11 w1"]}
THR = (.5, .75, .9, .95)
res = {}
for n, b in banks.items():
    best = {t: 0 for t in THR}; ngt = 0; bi = []; top1_iou = []; conf_all = []; iou_all = []
    cls_err = 0; loc_err = 0
    for s in stems:
        gt = truth[s]
        if not gt: continue
        rows = b[s] if n.startswith(("F1", "DEIM-native-nms")) or True else b[s]
        sub = submit(rows, 0) if not n.startswith("F1") else rows       # same top-100/conf cutoff as AP
        m = same_class_iou(gt, sub)                                         # [pred, gt]
        c, x, p = arr(sub)
        ngt += len(gt)
        for j in range(len(gt)):
            bj = m[:, j].max() if m.size else 0.0; bi.append(bj)
            for t in THR: best[t] += int(bj >= t)
        if m.size:                                                          # conf vs IoU for the highest-IoU GT match of each pred with IoU>.3
            mi = m.max(1); sel = mi > .3; conf_all.extend(p[sel].tolist()); iou_all.extend(mi[sel].tolist())
    bi = np.array(bi)
    res[n] = {"oracle_recall": {str(t): best[t]/ngt for t in THR}, "mean_best_iou_given_ge.5": float(bi[bi >= .5].mean()),
              "conf_vs_iou_spearman(pred iou>.3)": spearman(conf_all, iou_all), "n_gt": ngt}
    print(f"{n:26s} oracle recall " + " ".join(f"@{t}:{res[n]['oracle_recall'][str(t)]*100:.1f}" for t in THR) + f" | mean best IoU(>=.5) {res[n]['mean_best_iou_given_ge.5']:.3f} | spearman {res[n]['conf_vs_iou_spearman(pred iou>.3)']:.3f}", flush=True)
# per-size and per-class oracle recall at .9 for raw DEIM vs final fused (are high-IoU DEIM hits lost?)
def hit_sets(bank, thr, raw_submit=True):
    h = {}
    for s in stems:
        gt = truth[s]; sub = submit(bank[s], 0) if raw_submit else bank[s]
        m = same_class_iou(gt, sub) if len(gt) else np.zeros((0, 0))
        h[s] = (m.max(0) >= thr) if m.size else np.zeros(len(gt), bool)
    return h
lost = {}
for thr in (.75, .9):
    hd = hit_sets(banks["DEIM-native-nms.7"], thr); hf = hit_sets(P0["F1+RT4"], thr, False); hw = hit_sets(P2["native-nms0.7 b11 w4"], thr, False); hr = hit_sets(banks["RT-nms.7"], thr)
    tot = sum(len(truth[s]) for s in stems)
    a = {"deim_hit": sum(int(v.sum()) for v in hd.values()), "rt_hit": sum(int(v.sum()) for v in hr.values()), "f1rt4_hit": sum(int(v.sum()) for v in hf.values()), "fused_w4_hit": sum(int(v.sum()) for v in hw.values()),
         "deim_hit_lost_by_F1RT4": sum(int((hd[s] & ~hf[s]).sum()) for s in stems), "deim_hit_lost_by_fused_w4": sum(int((hd[s] & ~hw[s]).sum()) for s in stems),
         "deim_only_vs_rt": sum(int((hd[s] & ~hr[s]).sum()) for s in stems), "rt_only_vs_deim": sum(int((hr[s] & ~hd[s]).sum()) for s in stems),
         "neither_deim_nor_rt": sum(int((~hd[s] & ~hr[s]).sum()) for s in stems), "n_gt": tot}
    lost[str(thr)] = a; print("IoU", thr, a, flush=True)
json.dump({"banks": res, "hit_flow": lost}, open(OUT/"e5_error_structure.json","w"), indent=1)
