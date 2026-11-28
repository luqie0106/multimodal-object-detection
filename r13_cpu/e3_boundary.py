"""E3: bounded DEIM(native-nms.7 / plain-nms.7) weight boundary, RT interplay, YOLO redundancy replacement. Baseline F1+RT4."""
import json, pickle, time
from postproc_eval import fuse, submit
from e05_competition_eval import score_competition
from r9_cpu.d2_rt_duplicates_lib import nms
from r13_cpu.base import load, OUT

d = load(); stems, ch, w, M = d["stems"], list(d["channels"]), list(d["weights"]), d["members"]
W = dict(zip(ch, w)); rt = d["rt_nms"]
print("F1 channels/weights:", dict(W), flush=True)
B = {"native": {s: nms(d["deim_native"][s], .7) for s in stems}, "plain": {s: nms(d["deim"][s], .7) for s in stems}}
def run(bank, bw, rtw=4.0, keep=ch, yscale=1.0):
    o = {}
    for s in stems:
        v = [M[c][s] for c in keep]; ws = [W[c]*yscale for c in keep]
        v.append(B[bank][s]); ws.append(bw)
        if rtw: v.append(rt[s]); ws.append(rtw)
        o[s] = submit(fuse(v, .75, ws), 0)
    return o
C = {}
for bw in (3, 6, 8): C[f"native add w{bw} RT4"] = dict(bank="native", bw=bw)
C["native add w4 RT2"] = dict(bank="native", bw=4, rtw=2)
C["native add w4 RT6"] = dict(bank="native", bw=4, rtw=6)
C["native add w6 RT6"] = dict(bank="native", bw=6, rtw=6)
C["native add w4 RT0 (no RT)"] = dict(bank="native", bw=4, rtw=0)
C["native add w8 RT0 (no RT)"] = dict(bank="native", bw=8, rtw=0)
for dropped in (("r0_1024",), ("b2long_1024",), ("r0_1024", "b2long_1024")):   # redundancy replacement at DEIM w4
    keep = [c for c in ch if c not in dropped]
    C[f"native w4 RT4 -{'+'.join(dropped)}"] = dict(bank="native", bw=4, keep=keep)
    C[f"native w{1+sum(W[c] for c in dropped):g} RT4 -{'+'.join(dropped)} (mass-replace)"] = dict(bank="native", bw=1+sum(W[c] for c in dropped), keep=keep)
# Weight-matched control: same total weight 19 achieved by raising RT instead of DEIM
C["native w1 RT7 (RT mass-matched)"] = dict(bank="native", bw=1, rtw=7)
res, preds = {}, {}
for n, c in C.items():
    t = time.time(); preds[n] = run(**c); sc = score_competition(d["truth"], preds[n])
    res[n] = {"mAP": sc["mAP50-95"], "AP50": sc["mAP50"], "AP75": sc["AP75"], "AP90": sc["by_iou"]["0.90"], "AP95": sc["by_iou"]["0.95"], "per_class": {k: v["AP50-95"] for k, v in sc["per_class"].items()}, "cfg": {k: v for k, v in c.items() if k != "keep"}, "keep": c.get("keep", ch)}
    print(f"{n:52s} mAP {sc['mAP50-95']*100:.4f} d {(sc['mAP50-95']-0.5298393701059879)*100:+.3f} AP50 {sc['mAP50']*100:.2f} AP75 {sc['AP75']*100:.2f} AP90 {sc['by_iou']['0.90']*100:.2f} AP95 {sc['by_iou']['0.95']*100:.2f} ({time.time()-t:.0f}s)", flush=True)
pickle.dump(preds, open(OUT/"e3_preds.pkl", "wb")); json.dump(res, open(OUT/"e3_boundary.json", "w"), indent=1)
