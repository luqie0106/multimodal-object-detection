"""P0-B positive control: do the operators recover KNOWN injected displacements?
(a) fake-IR control: IR := photometric transform of the RGB (inverted/gamma/blur/noise/black wedge) => exactly aligned, so
    est(injected shift) must equal the injected shift.
(b) real-pair delta control: est(real IR shifted by t) - est(real IR) must equal t (base offset unknown, cancels).
(c) affine control: scale/rotation injected on fake IR, ECC-affine parameters must be recovered.
(d) local-matching control: GT-box ROI matching on fake IR with known shift.
Usage: p0b_control.py OUT.json [seed]
"""
import json, sys, math, random
import numpy as np, cv2
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import p0b_lib as L

DS = str(Path.home() / "projects/mmd/datasets/Train2000")
inv = json.load(open("/tmp/align_p0b/inventory.json"))["items"]
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20261208
rng = random.Random(seed)
nprng = np.random.RandomState(seed)


def fake_ir(v):
    g = cv2.cvtColor(v, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    g = cv2.GaussianBlur(g, (0, 0), 2.0 * v.shape[1] / 1920 + 0.5)
    f = (1.0 - g) ** 0.7                                  # contrast inversion (non-linear): thermal-like polarity flip
    f = f * 0.6 + 0.2 + 0.03 * nprng.randn(*f.shape).astype(np.float32)
    f = np.clip(f, 0, 1)
    u8 = (f * 255).astype(np.uint8)
    return cv2.merge([u8, u8, u8])


def black_wedge(img):
    h, w = img.shape[:2]
    out = img.copy()
    out[:, : int(0.04 * w)] = 0
    return out


pool1080 = [x for x in inv if x["vis_size"][0] == 1920]
pool360 = [x for x in inv if x["vis_size"][0] == 640]
pick = rng.sample(pool1080, 10) + rng.sample(pool360, 4)
# injected shifts in INPUT-pixel units on a 1024 canvas, converted to original px per image: from tiny to > 80
IN_SHIFTS = [(0, 0), (16, 0), (-32, 8), (64, -24), (-115, 5), (0, 40), (-60, -60), (100, 30)]
res = {"seed": seed, "fake": [], "real_delta": [], "affine": [], "local": []}
for x in pick:
    v = cv2.imread(f"{DS}/visible/{x['vis']}", cv2.IMREAD_COLOR)
    r = cv2.imread(f"{DS}/infrared/{x['ir']}", cv2.IMREAD_COLOR)
    H, W = v.shape[:2]
    fi = black_wedge(fake_ir(v))
    base = None
    for (sx_in, sy_in) in IN_SHIFTS:
        # shift s (IR(x+s)~RGB(x)) => IR content moved by +s
        sx_o, sy_o = sx_in * W / 1024.0, sy_in * H / 1024.0
        ir_s = L.inject_shift(fi, sx_o, sy_o)
        e = L.global_estimate(v, ir_s, do_ecc=True)
        rec = {"stem": x["stem"], "W": W, "inj_sx_in": sx_in, "inj_sy_in": sy_in, "inj_sx_o": sx_o, "inj_sy_o": sy_o}
        for m in ("ncc", "mind", "pc"):
            d = e.get(m)
            if d and "sx_in" in d:
                rec[m] = {"sx_in": d["sx_in"], "sy_in": d["sy_in"], "err_in": math.hypot(d["sx_in"] - sx_in, d["sy_in"] - sy_in),
                          "peak": d.get("peak", d.get("z", d.get("resp")))}
                if m == "ncc":
                    rec[m]["second"] = d["second"]; rec[m]["psr"] = d["psr"]; rec[m]["boundary"] = d["boundary"]
        ec = e.get("ecc") or {}
        if "center_sx_in" in ec:
            rec["ecc"] = {"sx_in": ec["center_sx_in"], "sy_in": ec["center_sy_in"], "cc": ec["cc_aff"],
                          "err_in": math.hypot(ec["center_sx_in"] - sx_in, ec["center_sy_in"] - sy_in),
                          "scale_x": ec["params"]["scale_x"], "rot_deg": ec["params"]["rot_deg"]}
        res["fake"].append(rec)
    # (b) real-pair delta control
    e0 = L.global_estimate(v, r, do_ecc=False)
    for (sx_in, sy_in) in [(16, 0), (-64, 20), (110, -30)]:
        sx_o, sy_o = sx_in * W / 1024.0, sy_in * H / 1024.0
        e1 = L.global_estimate(v, L.inject_shift(r, sx_o, sy_o), do_ecc=False)
        rec = {"stem": x["stem"], "W": W, "inj_sx_in": sx_in, "inj_sy_in": sy_in}
        for m in ("ncc", "mind", "pc"):
            a, b = e0.get(m), e1.get(m)
            if a and b and "sx_in" in a and "sx_in" in b:
                rec[m] = {"base": [a["sx_in"], a["sy_in"]], "d_sx": b["sx_in"] - a["sx_in"], "d_sy": b["sy_in"] - a["sy_in"],
                          "err_in": math.hypot(b["sx_in"] - a["sx_in"] - sx_in, b["sy_in"] - a["sy_in"] - sy_in),
                          "peak0": a.get("peak"), "peak1": b.get("peak")}
        res["real_delta"].append(rec)
    # (c) affine control on fake IR: scale 1.03 / rot 1.5 deg about image centre, plus shift
    for (sc, rot, sx_in, sy_in) in [(1.03, 0.0, 20, 10), (1.0, 1.5, -30, 5), (0.97, -1.0, 10, -10)]:
        sx_o, sy_o = sx_in * W / 1024.0, sy_in * H / 1024.0
        # IR content transform A: IR'(A p) = IR0(p) with A = scale+rot about centre then shift
        c = (W / 2.0, H / 2.0)
        A = cv2.getRotationMatrix2D(c, rot, sc)           # rot>0: counter-clockwise in image coords
        A[0, 2] += sx_o; A[1, 2] += sy_o
        ir_a = cv2.warpAffine(fi, A, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        e = L.global_estimate(v, ir_a, do_mind=False, do_pc=False, do_ecc=True)
        ec = e.get("ecc") or {}
        # W (template->input) = inverse of A in working coords; compare via displacement field at the centre and corners
        rec = {"stem": x["stem"], "W": W, "inj": {"scale": sc, "rot_deg": rot, "sx_in": sx_in, "sy_in": sy_in}}
        if "params" in ec:
            k = ec["k"]
            Ainv = cv2.invertAffineTransform(A)           # maps IR' coords -> IR0 coords; RGB(x) ~ IR'(A x) so s(x)=A x - x
            pts = np.array([[W * .5, H * .5], [W * .1, H * .1], [W * .9, H * .1], [W * .1, H * .9], [W * .9, H * .9]])
            s_true = pts @ A[:, :2].T + A[:, 2] - pts
            Wm = np.array(ec["W"], np.float64).copy()
            Wm[:, 2] *= k  # W maps working-px; convert to orig: x_o=k x_w
            # displacement in orig px at orig pts: s_o = k * (W (x_o/k) - x_o/k)
            wp = pts / k
            s_est = k * (wp @ np.array(ec["W"])[:, :2].T + np.array(ec["W"])[:, 2] - wp)
            err = np.hypot(*(s_est - s_true).T)
            rec["ecc"] = {"cc": ec["cc_aff"], "scale_x": ec["params"]["scale_x"], "scale_y": ec["params"]["scale_y"],
                          "rot_deg": ec["params"]["rot_deg"], "max_field_err_o": float(err.max()),
                          "max_field_err_in": float(max(L.to_input(a, b, W, H)[0] if False else math.hypot(*L.to_input(d[0], d[1], W, H))
                                                       for d, a, b in zip(s_est - s_true, [0] * 5, [0] * 5)))}
        res["affine"].append(rec)
    # (d) local matching with known shift on fake IR using GT boxes (xyxy)
    boxes = [b for b in x["boxes"]]
    for b in rng.sample(boxes, min(3, len(boxes))):
        cx, cy, bw, bh = b[1] * W, b[2] * H, b[3] * W, b[4] * H
        bx = (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
        gv = cv2.cvtColor(v, cv2.COLOR_BGR2GRAY)
        for (sx_in, sy_in) in [(0, 0), (-50, 10), (90, -20)]:
            sx_o, sy_o = sx_in * W / 1024.0, sy_in * H / 1024.0
            ir_s = L.inject_shift(fi, sx_o, sy_o)
            gr = L.gray_ir(ir_s)
            val = gr > 8
            m = L.local_match(gv, gr, val, bx, 0.0, 0.0, 0.15 * W, 0.15 * H)
            rec = {"stem": x["stem"], "cls": b[0], "box_wh_o": [bw, bh], "inj_in": [sx_in, sy_in]}
            if m.get("status") == "ok":
                ex, ey = L.to_input(m["sx_o"], m["sy_o"], W, H)
                rec.update({"est_in": [ex, ey], "err_in": math.hypot(ex - sx_in, ey - sy_in), "peak": m["peak"], "second": m["second"], "psr": m["psr"]})
            else:
                rec["status"] = m.get("status")
            res["local"].append(rec)
json.dump(res, open(sys.argv[1], "w"))


def summ(rows, key, thr):
    errs = [r[key]["err_in"] for r in rows if key in r]
    if not errs: return "n/a"
    a = np.array(errs)
    return f"n={len(a)} med={np.median(a):.2f} p90={np.percentile(a, 90):.2f} max={a.max():.2f} ok(<={thr})={np.mean(a <= thr):.2f}"


for m in ("ncc", "mind", "pc", "ecc"):
    print("fake", m, summ(res["fake"], m, 2.0))
for m in ("ncc", "mind", "pc"):
    print("real_delta", m, summ(res["real_delta"], m, 2.0))
print("local", summ([{"x": r} for r in res["local"] if "err_in" in r], "x", 3.0), "failed", sum(1 for r in res["local"] if "err_in" not in r))
for r in res["affine"][:9]:
    print("aff", r["inj"], r.get("ecc"))
