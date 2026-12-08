"""E8b control: is the train-overlap partial-V06 diagnostic blind? Remove/add RT1400 (known online-positive, Train1400-clean) on F2r (R1-full overlap)."""
from pathlib import Path
from postproc_eval import fuse, submit
from e05_competition_eval import score_competition
from r9_cpu.base import read_rows
from r13_cpu.base import load, OUT
import json
d = load(); stems, ch, w, M = d["stems"], list(d["channels"]), list(d["weights"]), d["members"]; W = dict(zip(ch, w)); rt = d["rt_nms"]
C = Path("runs/val/mmd-r13-cache/r1full-holdout")
M2 = dict(M)
for c, f in {"r1_1280": "r1full_1280", "r1_1280_flip": "r1full_1280_flip", "r1_1536": "r1full_1536", "r1_tiles_2x2": "r1full_tiles_2x2"}.items(): M2[c] = read_rows(C / f"{f}.json.gz")
def run(members, rtw):
    return {s: submit(fuse([*(members[c][s] for c in ch), *([rt[s]] if rtw else [])], .75, [*(W[c] for c in ch), *([rtw] if rtw else [])]), 0) for s in stems}
res = {}
for name, m in (("clean F1", M), ("overlap F2r(R1-full)", M2)):
    a = score_competition(d["truth"], run(m, 0))["mAP50-95"]; b = score_competition(d["truth"], run(m, 4))["mAP50-95"]
    res[name] = {"no_RT": a, "RT4": b, "delta_pp": (b-a)*100}; print(f"{name:22s} noRT {a*100:.3f}  +RT1400 w4 {b*100:.3f}  delta {(b-a)*100:+.3f} pp", flush=True)
json.dump(res, open(OUT/"e8b_blindness_control.json", "w"), indent=1)
