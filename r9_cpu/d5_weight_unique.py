"""Sensitivity only (4 fixed values, not a selection): RT(NMS .7) add weight. Plus RT-unique clusters census."""
from collections import Counter
import numpy as np
from postproc_eval import fuse, submit
from r8_e0 import metrics
from r9_cpu.base import load
from r9_cpu.d2_rt_duplicates_lib import nms
from r9_cpu.util import dump, same_class_iou

d = load(); stems, ch, W = d["stems"], d["channels"], d["weights"]
rt = {s: nms(d["rt"][s], .7) for s in stems}
res = {}
for w in (.5, 1, 1.5, 2):
    rows = {s: submit(fuse([d["members"][c][s] for c in ch] + [rt[s]], .75, W + [w]), 0) for s in stems}
    m = metrics(d["truth"], rows)
    res[f"add-w{w}"] = {k: m[k] for k in ("mAP50-95", "mAP50", "AP75", "AP90")}
    print(f"add w={w}: mAP {m['mAP50-95']*100:.2f} AP75 {m['AP75']*100:.2f} AP90 {m['AP90']*100:.2f}", flush=True)
# RT-unique: RT NMS boxes that overlap no YOLO-member box (IoU<.5 same class) -> are they TPs at .5/.75?
tot = tp50 = tp75 = hi = hi_tp = 0
for s in stems:
    yolo = [b for c in ch for b in d["members"][c][s]]
    gt = d["truth"][s]
    my = same_class_iou(gt, rt[s])
    from r9_cpu.util import arr, iou_matrix
    rc, rx, rs = arr(rt[s]); yc, yx, ys = arr(yolo)
    ov = iou_matrix(rx, yx) * (rc[:, None] == yc[None, :]) if len(yx) else np.zeros((len(rx), 0))
    uniq = (ov.max(1) < .5) if ov.size else np.ones(len(rx), bool)
    for i in np.where(uniq)[0]:
        tot += 1
        b = my[i].max() if my.shape[1] else 0
        tp50 += b >= .5; tp75 += b >= .75
        if rs[i] >= .25:
            hi += 1; hi_tp += b >= .5
print(f"RT-unique boxes (no same-class YOLO box IoU>=.5): {tot}, TP50 {tp50}, TP75 {tp75}; conf>=.25: {hi}, of which TP50 {hi_tp}")
res["rt_unique"] = {"boxes": tot, "tp50": int(tp50), "tp75": int(tp75), "conf>=.25": hi, "conf>=.25_tp50": int(hi_tp)}
dump("runs/val/mmd-r9-cpu/d5_weight_unique.json", res)
