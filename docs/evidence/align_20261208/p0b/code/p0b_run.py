"""P0-B real-data run on Train1400 (training split only; no H600 / Test1000).
Per image: global estimate (NCC / MIND / phase / ECC-affine) for ALL 1400 images; for a stratified, scene-distinct random
subset also GT-box local matching (up to NBOX random boxes/img) and a NULL control (IR taken from a different scene of the
same size => any "peak" there is a false correspondence), used to calibrate the reliability gate.
Usage: p0b_run.py OUT.jsonl [--workers N] [--limit N] [--seed S] [--nlocal N]
"""
import argparse, json, math, random, sys, time, re
from multiprocessing import Pool
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).parent))
import p0b_lib as L

DS = str(Path.home() / "projects/mmd/datasets/Train2000")
INV = json.load(open("/tmp/align_p0b/inventory.json"))["items"]
BY = {x["stem"]: x for x in INV}
NBOX = 4
RANGE = L.RANGE_FRAC


def family(stem):
    if stem.startswith("shuming_"): return "shuming"
    if stem.startswith("hehe_"): return "hehe"
    if re.match(r"^\d{6}_\d{3}_\d+$", stem): return "6d_seq"
    if re.match(r"^\d{8}$", stem): return "8d"
    if re.match(r"^\d{6}$", stem): return "6d"
    return "other"


def plan(seed, nlocal):
    rng = random.Random(seed)
    # scene-distinct candidates (one random image per scene), stratified by (size, family)
    byscene = {}
    for x in INV:
        byscene.setdefault(x["scene"], []).append(x)
    cand = [rng.choice(v) for k, v in sorted(byscene.items())]
    strata = {}
    for x in cand:
        strata.setdefault((x["vis_size"][0], family(x["stem"])), []).append(x)
    total = len(cand)
    sel = []
    for k, v in sorted(strata.items()):
        q = max(min(len(v), 8), int(round(nlocal * len(v) / total)))
        rng.shuffle(v)
        sel += v[:q]
    return {x["stem"] for x in sel}, strata


def other_of(x, rng):
    c = [y for y in INV if y["vis_size"] == x["vis_size"] and y["scene"] != x["scene"]]
    return rng.choice(c)


def slim_global(e):
    o = {k: e[k] for k in ("H", "W", "k", "valid_frac_w", "valid_frac_full", "rgb_black_frac", "valid_bbox")}
    for m in ("ncc", "mind", "pc"):
        o[m] = e.get(m)
    ec = e.get("ecc") or {}
    if "params" in ec:
        o["ecc"] = {k: ec.get(k) for k in ("cc_aff", "cc_trans", "init", "center_sx_in", "center_sy_in", "center_sx_o", "center_sy_o",
                                           "nonuniform_o", "trans_sx_o", "trans_sy_o")}
        o["ecc"].update(ec["params"])
        o["ecc"]["corner_disp_o"] = ec["corner_disp_o"]
    else:
        o["ecc"] = ec
    return o


def do_local(v, r, x, rng, nbox, W, H):
    gv = L.gray_rgb(v)
    gr = L.gray_ir(r)
    val = gr > 8
    boxes = list(x["boxes"])
    rng.shuffle(boxes)
    out = []
    for b in boxes[:nbox]:
        cx, cy, bw, bh = b[1] * W, b[2] * H, b[3] * W, b[4] * H
        bx = (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
        m = L.local_match(gv, gr, val, bx, 0.0, 0.0, RANGE * W, RANGE * H)
        rec = {"cls": b[0], "cx": cx, "cy": cy, "bw": bw, "bh": bh,
               "size_in": math.sqrt(bw * 1024.0 / W * bh * 1024.0 / H), "status": m["status"]}
        if m["status"] == "ok":
            ex, ey = L.to_input(m["sx_o"], m["sy_o"], W, H)
            rec.update({"sx_o": m["sx_o"], "sy_o": m["sy_o"], "sx_in": ex, "sy_in": ey, "peak": m["peak"], "second": m["second"],
                        "psr": m["psr"], "boundary": m["boundary"], "k": m["k"], "T_std": m["T_std"]})
        out.append(rec)
    return out


def work(args):
    x, local_set, seed = args
    t0 = time.time()
    rng = random.Random(f"{seed}-{x['stem']}")
    try:
        v, r = L.read_pair(DS, x["vis"], x["ir"])
        H, W = v.shape[:2]
        rec = {"stem": x["stem"], "scene": x["scene"], "family": family(x["stem"]), "W": W, "H": H,
               "n_boxes": len(x["boxes"]), "g": slim_global(L.global_estimate(v, r))}
        if x["stem"] in local_set:
            rec["local"] = do_local(v, r, x, rng, NBOX, W, H)
            o = other_of(x, rng)
            ro = cv2.imread(f"{DS}/infrared/{o['ir']}", cv2.IMREAD_COLOR)
            rec["null_stem"] = o["stem"]
            rec["null_g"] = slim_global(L.global_estimate(v, ro, do_ecc=False))
            rec["null_local"] = do_local(v, ro, x, random.Random(f"{seed}-n-{x['stem']}"), 2, W, H)
        rec["sec"] = time.time() - t0
        return rec
    except Exception as e:  # noqa
        return {"stem": x["stem"], "error": repr(e)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--nlocal", type=int, default=360)
    a = ap.parse_args()
    local_set, strata = plan(a.seed, a.nlocal)
    items = list(INV)
    random.Random(a.seed).shuffle(items)
    if a.limit:
        items = items[: a.limit]
    print("local images", len(local_set), "strata", {f"{k[0]}-{k[1]}": len(v) for k, v in strata.items()}, flush=True)
    done = 0
    t0 = time.time()
    with open(a.out, "w") as f, Pool(a.workers) as p:
        for rec in p.imap_unordered(work, [(x, local_set, a.seed) for x in items], chunksize=1):
            f.write(json.dumps(rec, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
            f.flush()
            done += 1
            if done % 25 == 0:
                print(done, "%.0fs" % (time.time() - t0), flush=True)
    print("done", done, "%.0fs" % (time.time() - t0), flush=True)
