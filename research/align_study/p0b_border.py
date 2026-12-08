"""P0-B: IR valid-region border geometry (tilt of the black wedge) vs global reliability / ECC rot. Run on tx (cv2+numpy).
Usage: p0b_border.py run.jsonl OUT.json"""
import json, sys, math
import numpy as np, cv2
from pathlib import Path
DS = Path.home() / "projects/mmd/datasets/Train2000"
rows = [json.loads(l) for l in open(sys.argv[1])]
INV = {x["stem"]: x for x in json.load(open("/tmp/align_p0b/inventory.json"))["items"]}
out = []
for r in rows:
    x = INV[r["stem"]]
    ir = cv2.imread(str(DS / "infrared" / x["ir"]), cv2.IMREAD_COLOR)
    g = ir.mean(2)
    k = 4 if g.shape[1] > 1000 else 2
    gs = cv2.resize(g.astype(np.float32), (g.shape[1] // k, g.shape[0] // k), interpolation=cv2.INTER_AREA)
    m = (gs > 8).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rec = {"stem": r["stem"], "family": r["family"], "W": r["W"], "valid_frac": r["g"]["valid_frac_full"]}
    if cs:
        c = max(cs, key=cv2.contourArea)
        (cx, cy), (w, h), ang = cv2.minAreaRect(c)
        a = ang % 90
        a = a - 90 if a > 45 else a
        hull = cv2.convexHull(c)
        rec.update({"tilt_deg": float(a), "rect_wh": [float(w * k), float(h * k)], "rect_c": [float(cx * k), float(cy * k)],
                    "solidity": float(cv2.contourArea(c) / max(cv2.contourArea(hull), 1)), "rect_fill": float(cv2.contourArea(c) / max(w * h, 1))})
    n = r["g"].get("ncc"); e = r["g"].get("ecc") or {}
    rec["ncc_peak"] = n["peak"] if n else None
    rec["ecc_rot"] = e.get("rot_deg"); rec["ecc_sx"] = e.get("scale_x"); rec["ecc_cc"] = e.get("cc_aff")
    out.append(rec)
json.dump(out, open(sys.argv[2], "w"))
a = np.array([o["tilt_deg"] for o in out if "tilt_deg" in o])
print("tilt |deg| pcts", np.percentile(np.abs(a), [50, 75, 90, 95, 99]).round(2), "frac |tilt|>1:", float(np.mean(np.abs(a) > 1)), ">2:", float(np.mean(np.abs(a) > 2)))
for fam in sorted({o["family"] for o in out}):
    for W in sorted({o["W"] for o in out if o["family"] == fam}):
        s = [o for o in out if o["family"] == fam and o["W"] == W and "tilt_deg" in o]
        t = np.array([abs(o["tilt_deg"]) for o in s]); vf = np.array([o["valid_frac"] for o in s])
        pk = np.array([o["ncc_peak"] for o in s if o["ncc_peak"] is not None])
        print(fam, W, len(s), "tilt>1:%.2f" % np.mean(t > 1), "tilt med %.2f" % np.median(t), "valid<0.97:%.2f" % np.mean(vf < .97), "ncc_peak med %.2f" % np.median(pk))
# does tilt predict reliability? (6d only)
import csv
rel = {}
for row in csv.DictReader(open(sys.argv[3])) if len(sys.argv) > 3 else []:
    rel[row["stem"]] = int(row["reliable"])
if rel:
    s = [o for o in out if o["family"] == "6d" and "tilt_deg" in o]
    for lo, hi in [(0, .3), (.3, 1), (1, 2), (2, 4), (4, 45)]:
        q = [o for o in s if lo <= abs(o["tilt_deg"]) < hi]
        print("6d tilt", lo, hi, "n", len(q), "rel_frac %.2f" % (np.mean([rel[o["stem"]] for o in q]) if q else float("nan")))
    for lo, hi in [(0, .85), (.85, .95), (.95, .99), (.99, 1.01)]:
        q = [o for o in s if lo <= o["valid_frac"] < hi]
        print("6d valid", lo, hi, "n", len(q), "rel_frac %.2f" % (np.mean([rel[o["stem"]] for o in q]) if q else float("nan")))
