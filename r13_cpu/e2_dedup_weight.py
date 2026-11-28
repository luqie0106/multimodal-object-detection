"""E2: DEIM pre-fusion dedup x weight x structure controls, all vs frozen F1+RT4 (CPU replay, no grid beyond listed)."""
import json, pickle, time
from postproc_eval import fuse, submit
from e05_competition_eval import score_competition
from r9_cpu.d2_rt_duplicates_lib import nms
from r13_cpu.base import load, OUT

d = load(); stems, ch, w, M = d["stems"], list(d["channels"]), list(d["weights"]), d["members"]
W = dict(zip(ch, w)); rt = d["rt_nms"]
banks = {}
for name, raw in (("plain", d["deim"]), ("native", d["deim_native"])):
    banks[name + "-raw"] = raw
    for t in (.7, .5):
        banks[f"{name}-nms{t}"] = {s: nms(raw[s], t) for s in stems}

def run(keep=ch, yscale=1.0, bank=None, bw=0, rtw=4.0):
    out = {}
    for s in stems:
        v = [M[c][s] for c in keep]; ws = [W[c] * yscale for c in keep]
        if bank is not None: v.append(banks[bank][s]); ws.append(bw)
        if rtw: v.append(rt[s]); ws.append(rtw)
        out[s] = submit(fuse(v, .75, ws), 0)
    return out

C = {"F1+RT4": dict()}
for b in banks:                                   # B: dedup control at the R12 recipe (budget-11, w1)
    C[f"{b} b11 w1"] = dict(bank=b, bw=1, yscale=10/11)
for b in ("plain-nms0.7", "native-nms0.7"):       # C: weight sensitivity, budget-neutral and direct-add
    for bw in (2, 4):
        C[f"{b} b11 w{bw}"] = dict(bank=b, bw=bw, yscale=(11-bw)/11)
        C[f"{b} add w{bw}"] = dict(bank=b, bw=bw)
for b in ("plain-nms0.7", "native-nms0.7"):       # structure controls: heterogeneous only
    C[f"{b} + RT4 only (w1)"] = dict(keep=[], bank=b, bw=1)
    C[f"{b} w4 + RT4 only"] = dict(keep=[], bank=b, bw=4)
res, preds = {}, {}
for n, c in C.items():
    t = time.time(); preds[n] = run(**c); sc = score_competition(d["truth"], preds[n])
    res[n] = {"mAP": sc["mAP50-95"], "AP50": sc["mAP50"], "AP75": sc["AP75"], "AP90": sc["by_iou"]["0.90"], "AP95": sc["by_iou"]["0.95"], "by_iou": sc["by_iou"], "cfg": {k: v for k, v in c.items() if k != "keep"}}
    base = res["F1+RT4"]["mAP"]
    print(f"{n:34s} mAP {sc['mAP50-95']*100:.4f} d {(sc['mAP50-95']-base)*100:+.3f} AP50 {sc['mAP50']*100:.2f} AP75 {sc['AP75']*100:.2f} AP90 {sc['by_iou']['0.90']*100:.2f} AP95 {sc['by_iou']['0.95']*100:.2f} ({time.time()-t:.0f}s)", flush=True)
pickle.dump(preds, open(OUT/"e2_preds.pkl", "wb")); json.dump(res, open(OUT/"e2_dedup_weight.json", "w"), indent=1)
