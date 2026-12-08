"""P0-B bounded probe: is the low global-NCC reliability of the 6-digit family (IR black wedge / possible FOV mismatch) due to
IR-vs-RGB isotropic scale mismatch? NCC peak over IR content scales f in 0.90..1.10 about the image centre vs f=1, with a NULL
(IR of another scene) to calibrate the max-over-scales inflation. Run on tx. Usage: p0b_scale.py run.jsonl OUT.json [seed]"""
import json, sys, random, math
from multiprocessing import Pool
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).parent))
import p0b_lib as L
DS = str(Path.home() / "projects/mmd/datasets/Train2000")
INV = json.load(open("/tmp/align_p0b/inventory.json"))["items"]
FS = [0.90, 0.92, 0.94, 0.96, 0.98, 1.00, 1.02, 1.04, 1.06, 1.08, 1.10]


def scaled(ir, f):
    H, W = ir.shape[:2]
    A = cv2.getRotationMatrix2D((W / 2, H / 2), 0, f)
    return cv2.warpAffine(ir, A, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def curve(v, ir):
    o = []
    for f in FS:
        e = L.global_estimate(v, scaled(ir, f), do_mind=False, do_pc=False, do_ecc=False)["ncc"]
        o.append(None if e is None else {"f": f, "peak": e["peak"], "sx_in": e["sx_in"], "sy_in": e["sy_in"], "boundary": e["boundary"]})
    return o


def work(a):
    x, oth, grp = a
    v = cv2.imread(f"{DS}/visible/{x['vis']}"); ir = cv2.imread(f"{DS}/infrared/{x['ir']}")
    io = cv2.imread(f"{DS}/infrared/{oth['ir']}")
    return {"stem": x["stem"], "grp": grp, "real": curve(v, ir), "null": curve(v, io)}


if __name__ == "__main__":
    rows = {json.loads(l)["stem"]: json.loads(l) for l in open(sys.argv[1])}
    rng = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 20261208)
    INVd = {x["stem"]: x for x in INV}
    def fam(s): return rows[s]["family"]
    def rel(s):
        g = rows[s]["g"]; n = g.get("ncc")
        return bool(n) and n["peak"] >= 0.10 and not n["boundary"]
    six = [s for s in rows if fam(s) == "6d"]
    pools = {"6d_gate_fail": [s for s in six if not rel(s)], "6d_gate_pass": [s for s in six if rel(s)],
             "ctrl_shuming_hehe_6dseq": [s for s in rows if fam(s) in ("shuming", "hehe", "6d_seq")]}
    jobs = []
    for grp, n in (("6d_gate_fail", 45), ("6d_gate_pass", 30), ("ctrl_shuming_hehe_6dseq", 30)):
        p = pools[grp]; rng.shuffle(p)
        for s in p[:n]:
            x = INVd[s]
            c = [y for y in INV if y["vis_size"] == x["vis_size"] and y["scene"] != x["scene"]]
            jobs.append((x, rng.choice(c), grp))
    with Pool(3) as p:
        out = p.map(work, jobs, chunksize=1)
    json.dump(out, open(sys.argv[2], "w"))
    for grp in ("6d_gate_fail", "6d_gate_pass", "ctrl_shuming_hehe_6dseq"):
        for kind in ("real", "null"):
            best_f, gain, p1 = [], [], []
            for o in out:
                if o["grp"] != grp: continue
                c = [q for q in o[kind] if q]
                pk1 = next(q["peak"] for q in c if abs(q["f"] - 1) < 1e-6)
                b = max(c, key=lambda q: q["peak"])
                best_f.append(b["f"]); gain.append(b["peak"] - pk1); p1.append(pk1)
            bf = np.array(best_f)
            print(grp, kind, "n", len(bf), "peak@1 med %.3f" % np.median(p1), "max-over-scales gain med %.3f p90 %.3f" % (np.median(gain), np.percentile(gain, 90)),
                  "best f==1: %.2f" % np.mean(np.abs(bf - 1) < 1e-6), "best f<0.96: %.2f" % np.mean(bf < 0.96), "best f>1.04: %.2f" % np.mean(bf > 1.04))
