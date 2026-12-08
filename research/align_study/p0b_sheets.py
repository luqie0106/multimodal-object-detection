"""P0-B contact sheets + the 00000376 anchor check. Run on tx.
Panels per row: RGB(+GT box) | IR(+box) | edge overlay at zero shift (R=RGB edges, G=IR edges) | overlay after applying estimated shift.
Selection is stated in each sheet name; sheets NOT of the 'large' kind are random draws (seeded). No manual labels are produced.
Usage: p0b_sheets.py run.jsonl summary.json OUTDIR [seed]"""
import json, sys, math, random
import numpy as np, cv2
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import p0b_lib as L
DS = Path.home() / "projects/mmd/datasets/Train2000"
rows = [json.loads(l) for l in open(sys.argv[1])]
S = json.load(open(sys.argv[2]))
OUT = Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 20261208
rng = random.Random(seed)
INV = {x["stem"]: x for x in json.load(open("/tmp/align_p0b/inventory.json"))["items"]}
BINS = [(0, 24, "tiny<24"), (24, 48, "24-48"), (48, 96, "48-96"), (96, 192, "96-192"), (192, 1e9, ">=192")]
sbin = lambda s: next(n for a, b, n in BINS if a <= s < b)
LG = S["local_gate_by_size"]


def lrel(l):
    if l["status"] != "ok" or l.get("boundary"): return False
    g = LG.get(sbin(l["size_in"]))
    return bool(g) and l["peak"] >= g["peak_thr"] and (l["peak"] - l["second"]) >= 0.02


def edges(g, p=None):
    g = cv2.GaussianBlur(g.astype(np.float32) / 255.0, (0, 0), 1.2)
    m = np.sqrt(cv2.Scharr(g, cv2.CV_32F, 1, 0) ** 2 + cv2.Scharr(g, cv2.CV_32F, 0, 1) ** 2)
    return m


def tile(v, r, box, s_o, label, T=256):
    H, W = v.shape[:2]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    side = int(min(max(3.0 * max(box[2] - box[0], box[3] - box[1]), 160), 520))
    x0 = int(np.clip(cx - side / 2, 0, max(W - side, 0))); y0 = int(np.clip(cy - side / 2, 0, max(H - side, 0)))
    gv, gr = L.gray_rgb(v), L.gray_ir(r)
    ra = L.inject_shift(r, -s_o[0], -s_o[1])
    ga = L.gray_ir(ra)
    def crop(a): return a[y0:y0 + side, x0:x0 + side]
    ev = edges(gv); ei = edges(gr); ea = edges(ga)
    def nrm(e):
        c = crop(e); return np.clip(c / (np.percentile(c, 99) + 1e-6), 0, 1)
    def ov(e1, e2):
        a, b = nrm(e1), nrm(e2); z = np.zeros_like(a)
        return (np.stack([z, b, a], -1) * 255).astype(np.uint8)       # BGR: R=RGB edges, G=IR edges
    rs = lambda im: cv2.resize(im, (T, T), interpolation=cv2.INTER_AREA)
    pv = rs(crop(v)); pr = rs(crop(r)); o0 = rs(ov(ev, ei)); o1 = rs(ov(ev, ea))
    sc = T / side
    bx = [int((box[0] - x0) * sc), int((box[1] - y0) * sc), int((box[2] - x0) * sc), int((box[3] - y0) * sc)]
    for im in (pv, pr, o0, o1):
        cv2.rectangle(im, (bx[0], bx[1]), (bx[2], bx[3]), (0, 255, 255), 1)
    row = np.concatenate([pv, pr, o0, o1], 1)
    cv2.rectangle(row, (0, 0), (4 * T, 16), (0, 0, 0), -1)
    cv2.putText(row, label, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return row


def sheet(name, items, per=12):
    for p in range(0, len(items), per):
        rws = []
        for (r, l) in items[p:p + per]:
            x = INV[r["stem"]]
            v = cv2.imread(str(DS / "visible" / x["vis"])); ir = cv2.imread(str(DS / "infrared" / x["ir"]))
            box = (l["cx"] - l["bw"] / 2, l["cy"] - l["bh"] / 2, l["cx"] + l["bw"] / 2, l["cy"] + l["bh"] / 2)
            s_o = (l.get("sx_o", 0.0), l.get("sy_o", 0.0))
            lab = f"{r['stem']} cls{l['cls']} size_in={l['size_in']:.0f} est_in=({l.get('sx_in', 0):+.0f},{l.get('sy_in', 0):+.0f}) peak={l.get('peak', 0):.2f} psr={l.get('psr', 0):.1f} W={r['W']}"
            rws.append(tile(v, ir, box, s_o, lab))
        im = np.concatenate(rws, 0)
        cv2.imwrite(str(OUT / f"{name}_{p // per:02d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 80])
        print("wrote", name, p // per, im.shape, flush=True)


LL = [(r, l) for r in rows for l in r.get("local", []) if l["status"] == "ok"]
rel = [(r, l) for r, l in LL if lrel(l)]
big = [(r, l) for r, l in rel if abs(l["sx_in"]) > 80 or abs(l["sy_in"]) > 80]
mid = [(r, l) for r, l in rel if 16 < max(abs(l["sx_in"]), abs(l["sy_in"])) <= 80]
small = [(r, l) for r, l in rel if max(abs(l["sx_in"]), abs(l["sy_in"])) <= 16]
unrel = [(r, l) for r, l in LL if not lrel(l)]
print("counts big/mid/small/unrel", len(big), len(mid), len(small), len(unrel))
rng.shuffle(small); rng.shuffle(mid); rng.shuffle(unrel); rng.shuffle(big)
sheet("A_gate_pass_axis_gt80_ALL_selected_by_estimate", big[:24])
sheet("B_gate_pass_16_to_80_random", mid[:12])
sheet("C_gate_pass_le16_random", small[:12])
sheet("D_gate_FAIL_random", unrel[:12])

# global overlay sheet: random images from 6d (low global reliability) and others, whole-frame edge overlay at s=0 and s=global estimate
def gtile(r, T=480):
    x = INV[r["stem"]]
    v = cv2.imread(str(DS / "visible" / x["vis"])); ir = cv2.imread(str(DS / "infrared" / x["ir"]))
    ev, ei = edges(L.gray_rgb(v)), edges(L.gray_ir(ir))
    n = r["g"]["ncc"]; sx, sy = n["sx_o"], n["sy_o"]
    ea = edges(L.gray_ir(L.inject_shift(ir, -sx, -sy)))
    def nrm(e): return np.clip(e / (np.percentile(e, 99) + 1e-6), 0, 1)
    def ov(a, b): return (np.stack([np.zeros_like(a), nrm(b), nrm(a)], -1) * 255).astype(np.uint8)
    s = T / v.shape[1]
    sz = (T, int(v.shape[0] * s))
    row = np.concatenate([cv2.resize(v, sz, interpolation=cv2.INTER_AREA), cv2.resize(ir, sz, interpolation=cv2.INTER_AREA),
                          cv2.resize(ov(ev, ei), sz, interpolation=cv2.INTER_AREA), cv2.resize(ov(ev, ea), sz, interpolation=cv2.INTER_AREA)], 1)
    lab = f"{r['stem']} fam={r['family']} global est_in=({n['sx_in']:+.0f},{n['sy_in']:+.0f}) peak={n['peak']:.2f} 2nd={n['second']:.2f} valid={r['g']['valid_frac_full']:.2f}"
    cv2.rectangle(row, (0, 0), (row.shape[1], 16), (0, 0, 0), -1)
    cv2.putText(row, lab, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return row

def gsheet(name, rs):
    im = np.concatenate([gtile(r) for r in rs], 0)
    cv2.imwrite(str(OUT / f"{name}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 80]); print("wrote", name, im.shape, flush=True)

g6 = [r for r in rows if r["family"] == "6d" and r["g"]["ncc"]]; rng.shuffle(g6)
gsheet("E_global_6d_random_8", g6[:8])
go = [r for r in rows if r["family"] in ("shuming", "6d_seq", "hehe") and r["g"]["ncc"]]; rng.shuffle(go)
gsheet("F_global_shuming_hehe_6dseq_random_6", go[:6])
g8 = [r for r in rows if r["family"] == "8d" and r["g"]["ncc"]]; rng.shuffle(g8)
gsheet("G_global_640x360_random_4", g8[:4])

# -------- anchor: R19 case 00000376 (H600 holdout image: NOT in Train1400; used only to sanity-check the operator vs the human observation)
# 00000376 is an H600 holdout image (not in Train1400, absent from inventory): read it directly, anchor sanity-check only.
_lab = [[float(t) for t in ln.split()] for ln in (DS / "labels" / "00000376.txt").read_text().splitlines() if ln.strip()]
x = {"vis": "00000376.jpg", "ir": "00000376.jpg", "boxes": [[int(b[0])] + b[1:5] for b in _lab]}
INV["00000376"] = x
v, r = L.read_pair(str(DS), x["vis"], x["ir"]); H, W = v.shape[:2]
gv, gr = L.gray_rgb(v), L.gray_ir(r); val = gr > 8
res = {"size": [W, H], "global": L.global_estimate(v, r, do_ecc=False), "boxes": []}
res["global"] = {k: res["global"][k] for k in ("ncc", "mind", "pc", "valid_frac_full")}
for b in x["boxes"]:
    cx, cy, bw, bh = b[1] * W, b[2] * H, b[3] * W, b[4] * H
    bx = (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
    m = L.local_match(gv, gr, val, bx, 0.0, 0.0, 0.15 * W, 0.15 * H)
    rec = {"cls": b[0], "cx": cx, "cy": cy, "bw": bw, "bh": bh, **m}
    if m["status"] == "ok":
        rec["sx_in"], rec["sy_in"] = L.to_input(m["sx_o"], m["sy_o"], W, H)
    res["boxes"].append(rec)
json.dump(res, open(OUT / "anchor_00000376.json", "w"), indent=1, default=float)
uav = [b for b in res["boxes"] if b["cls"] == 10]
for b in uav: print("UAV", {k: (round(v_, 2) if isinstance(v_, float) else v_) for k, v_ in b.items()})
print("global", res["global"]["ncc"])
items = [(dict(stem="00000376", W=W), dict(cls=b["cls"], cx=b["cx"], cy=b["cy"], bw=b["bw"], bh=b["bh"], size_in=math.sqrt(b["bw"] * 1024 / W * b["bh"] * 1024 / H),
                                              status="ok", sx_o=b.get("sx_o", 0), sy_o=b.get("sy_o", 0), sx_in=b.get("sx_in", 0), sy_in=b.get("sy_in", 0), peak=b.get("peak", 0), psr=b.get("psr", 0))) for b in res["boxes"] if b["status"] == "ok"]
sheet("H_anchor_00000376_all_boxes", items, per=12)
