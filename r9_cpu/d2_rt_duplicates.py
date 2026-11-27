"""RT candidates carry no NMS (YOLO members have NMS .7). Quantify same-model duplicates and test the effect of
class-aware NMS on RT alone and on fusion. NMS threshold is fixed a priori to the YOLO members' .7; .5/.6 reported only as sensitivity."""
import numpy as np
from e05_competition_eval import Box, top_predictions
from postproc_eval import fuse, submit
from r8_e0 import metrics
from r9_cpu.base import load
from r9_cpu.util import arr, iou_matrix, dump


def nms(rows, thr):
    out = []
    for c in {b.category for b in rows}:
        cand = sorted((b for b in rows if b.category == c), key=lambda b: -b.confidence)
        keep = []
        for b in cand:
            if all(_iou(b, k) <= thr for k in keep):
                keep.append(b)
        out += keep
    return out


def _iou(a, b):
    return float(iou_matrix(np.array([a.xyxy]), np.array([b.xyxy]))[0, 0])


d = load()
rt = d["rt"]
# duplicate census on the top-100 RT boxes (what is actually scored)
tot = dup50 = dup75 = 0
dups_hi = 0
for s in d["stems"]:
    rows = top_predictions(rt[s])
    c, x, sc = arr(rows)
    m = iou_matrix(x, x) * (c[:, None] == c[None, :])
    n = len(rows)
    for i in range(n):
        higher = m[i, :i]               # rows are sorted by conf desc
        tot += 1
        dup50 += bool(higher.size and higher.max() > .5)
        dup75 += bool(higher.size and higher.max() > .75)
        dups_hi += bool(higher.size and higher.max() > .75 and sc[i] >= .1)
print(f"RT top100 boxes {tot}: dup(IoU>.5 to higher-conf same-class)={dup50/tot:.3f} dup(>.75)={dup75/tot:.3f}; dup>.75 with conf>=.1: {dups_hi}")

res = {"dup_census": {"boxes": tot, "dup_gt_.5": dup50, "dup_gt_.75": dup75, "dup_gt_.75_conf>=.1": dups_hi}}
res["RT_raw_single"] = metrics(d["truth"], rt)
for thr in (.5, .6, .7):
    rt_n = {s: nms(rt[s], thr) for s in d["stems"]}
    res[f"RT_nms{thr}_single"] = metrics(d["truth"], rt_n)
    n_boxes = sum(len(v) for v in rt_n.values())
    print(f"RT nms{thr}: boxes/img {n_boxes/600:.1f}  mAP {res[f'RT_nms{thr}_single']['mAP50-95']*100:.2f} AP75 {res[f'RT_nms{thr}_single']['AP75']*100:.2f} AP90 {res[f'RT_nms{thr}_single']['AP90']*100:.2f} (raw {res['RT_raw_single']['mAP50-95']*100:.2f}/{res['RT_raw_single']['AP90']*100:.2f})")
    cases = {}
    slot = d["channels"].index("r0_1024")
    for name, mode in (("replace", "replace"), ("add1", 1.0), ("add.5", .5)):
        rows = {}
        for s in d["stems"]:
            base = [d["members"][c][s] for c in d["channels"]]
            if mode == "replace":
                b = list(base); b[slot] = rt_n[s]; rows[s] = submit(fuse(b, .75, d["weights"]), 0)
            else:
                rows[s] = submit(fuse(base + [rt_n[s]], .75, d["weights"] + [mode]), 0)
        cases[name] = metrics(d["truth"], rows)
    res[f"fusion_nms{thr}"] = cases
    print("   fusion:", {k: f"mAP {v['mAP50-95']*100:.2f} AP75 {v['AP75']*100:.2f} AP90 {v['AP90']*100:.2f}" for k, v in cases.items()})
dump("runs/val/mmd-r9-cpu/d2_rt_duplicates.json", res)
