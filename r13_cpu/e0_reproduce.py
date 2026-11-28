"""E0: reproduce F1 / F1+RT4 and the R12 DEIM scores from raw caches (CPU)."""
import json, pickle, time
from postproc_eval import fuse, submit
from e05_competition_eval import score_competition
from r13_cpu.base import load, OUT

d = load(); stems, ch, w, M = d["stems"], list(d["channels"]), list(d["weights"]), d["members"]
rt = d["rt_nms"]
def run(bank, bw, rtw=4.0, scale=1.0):
    out = {}
    for s in stems:
        v = [M[c][s] for c in ch]; ws = [x * scale for x in w]
        if bank is not None: v.append(bank[s]); ws.append(bw)
        if rtw: v.append(rt[s]); ws.append(rtw)
        out[s] = submit(fuse(v, .75, ws), 0)
    return out
CASES = {
 "F1": lambda: run(None, 0, 0),
 "F1+RT4": lambda: run(None, 0, 4),
 "F1+RT4+DEIM(b11)": lambda: run(d["deim"], 1, 4, 10/11),
 "F1+RT4+DEIMnative(b11)": lambda: run(d["deim_native"], 1, 4, 10/11),
}
preds, res = {}, {}
for n, f in CASES.items():
    t = time.time(); preds[n] = f(); sc = score_competition(d["truth"], preds[n]); res[n] = sc
    print(f"{n:28s} mAP {sc['mAP50-95']*100:.7f} AP50 {sc['mAP50']*100:.3f} AP75 {sc['AP75']*100:.3f} AP90 {sc['by_iou']['0.90']*100:.3f} AP95 {sc['by_iou']['0.95']*100:.3f} ({time.time()-t:.0f}s)", flush=True)
OUT.mkdir(parents=True, exist_ok=True)
pickle.dump(preds, open(OUT/"e0_preds.pkl","wb"))
json.dump({n:{"mAP50-95":s["mAP50-95"],"mAP50":s["mAP50"],"AP75":s["AP75"],"by_iou":s["by_iou"]} for n,s in res.items()}, open(OUT/"e0_reproduce.json","w"), indent=1)
