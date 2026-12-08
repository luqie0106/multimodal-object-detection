"""P0-B: non-learned RGB<->IR correspondence operators (CPU only; numpy/scipy/cv2).

Convention (matches the RPSB sampler): a shift s = (sx, sy) means IR(x + s) ~ RGB(x), i.e. the IR is sampled at
output position + s. Reported both in original pixels and in 1024x1024 direct-Resize input pixels
(x scale = 1024/W, y scale = 1024/H).
"""
import math
import numpy as np
import cv2
from scipy.signal import fftconvolve

cv2.setNumThreads(1)

INPUT = 1024
RANGE_FRAC = 0.15          # global search window = +-15% of image width / height (=+-153.6 input px)
GLOBAL_MAXW = 640          # global estimation working width (integer block-average factor k = ceil(W/640))


def to_input(dx, dy, W, H):
    return dx * INPUT / W, dy * INPUT / H


def read_pair(ds, vis, ir):
    v = cv2.imread(f"{ds}/visible/{vis}", cv2.IMREAD_COLOR)
    r = cv2.imread(f"{ds}/infrared/{ir}", cv2.IMREAD_COLOR)
    if v is None or r is None or v.shape != r.shape:
        raise ValueError(f"bad pair {vis} {ir}")
    return v, r


def gray_rgb(v):
    return cv2.cvtColor(v, cv2.COLOR_BGR2GRAY)


def gray_ir(r):
    return np.rint(r.astype(np.float32).mean(axis=2)).astype(np.uint8)


def block(img, k):
    if k == 1:
        return img
    h, w = img.shape[:2]
    return cv2.resize(img, (w // k, h // k), interpolation=cv2.INTER_AREA)


def grad_feature(gray_w, sigma=1.0, localnorm=True):
    g = cv2.GaussianBlur(gray_w.astype(np.float32) / 255.0, (0, 0), sigma)
    gx = cv2.Scharr(g, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(g, cv2.CV_32F, 0, 1)
    m = np.sqrt(np.sqrt(gx * gx + gy * gy) + 1e-12)
    if localnorm:
        loc = cv2.GaussianBlur(m, (0, 0), 12)
        m = m / (loc + 0.2 * float(m.mean()) + 1e-6)
    return m.astype(np.float32)


def valid_masks(gr_full_or_w, thr=8, close=5, erode=9):
    """IR validity: gray > thr (RPSB uses mean > 8/255), closed over small dark holes. Returns (valid, core).
    core = valid eroded so gradient features near the black wedge border are excluded."""
    m = (gr_full_or_w > thr).astype(np.uint8)
    if close > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
    core = cv2.erode(m, np.ones((erode, erode), np.uint8)) if erode > 1 else m
    return m.astype(bool), core.astype(bool)


# ----------------------------------------------------------------------------------- masked NCC (Padfield)
def _corr_valid(a, b):
    return fftconvolve(a, b[::-1, ::-1], mode="valid")


def _crop_pad(I, mI, y_lo, y_hi, x_lo, x_hi):
    H, W = I.shape
    Ic = np.zeros((y_hi - y_lo, x_hi - x_lo))
    mc = np.zeros_like(Ic)
    ys0, ys1, xs0, xs1 = max(y_lo, 0), min(y_hi, H), max(x_lo, 0), min(x_hi, W)
    if ys1 > ys0 and xs1 > xs0:
        Ic[ys0 - y_lo:ys1 - y_lo, xs0 - x_lo:xs1 - x_lo] = I[ys0:ys1, xs0:xs1]
        mc[ys0 - y_lo:ys1 - y_lo, xs0 - x_lo:xs1 - x_lo] = mI[ys0:ys1, xs0:xs1]
    return Ic, mc


def ncc_window(T, mT, I, mI, tl, cx, cy, rx, ry, min_frac=0.5):
    """Masked normalised cross-correlation of template T (nominal top-left tl=(ty,tx) inside I) over integer shifts
    p in [cy-ry, cy+ry] x [cx-rx, cx+rx]. Returns (M, py0, px0); M[j,i] is NCC at p=(py0+j, px0+i); -1 = invalid."""
    T = T.astype(np.float64)
    I = I.astype(np.float64)
    mT = mT.astype(np.float64)
    mI = mI.astype(np.float64)
    h, w = T.shape
    nT = mT.sum()
    T = (T - (T * mT).sum() / max(nT, 1.0)) * mT
    nI = mI.sum()
    I = (I - (I * mI).sum() / max(nI, 1.0)) * mI
    ty, tx = tl
    py0, py1, px0, px1 = int(cy - ry), int(cy + ry), int(cx - rx), int(cx + rx)
    Ic, mc = _crop_pad(I, mI, ty + py0, ty + py1 + h, tx + px0, tx + px1 + w)
    N = _corr_valid(mc, mT)
    sI = _corr_valid(Ic, mT)
    sT = _corr_valid(mc, T)
    sIT = _corr_valid(Ic, T)
    sII = _corr_valid(Ic * Ic, mT)
    sTT = _corr_valid(mc, T * T)
    Nn = np.maximum(N, 1.0)
    num = sIT - sI * sT / Nn
    dI = np.maximum(sII - sI * sI / Nn, 0)
    dT = np.maximum(sTT - sT * sT / Nn, 0)
    den = np.sqrt(dI * dT)
    ok = (N >= min_frac * nT) & (den > 1e-9)
    M = np.where(ok, num / np.maximum(den, 1e-9), -1.0)
    return np.clip(M, -1.0, 1.0), py0, px0


def _parab(a, b, c):
    d = a - 2 * b + c
    return 0.0 if abs(d) < 1e-12 else float(np.clip(0.5 * (a - c) / d, -0.5, 0.5))


def peak_stats(M, py0, px0, excl=3, bad=-0.999, maximize=True):
    """Peak / second-peak / PSR / sub-pixel location of a score window. If maximize=False M is a cost (lower better)."""
    S = M if maximize else -M
    S = np.where(np.isfinite(S), S, -1e9)
    Hh, Ww = S.shape
    if (S > -1e8).sum() == 0 or (maximize and (S > bad).sum() == 0):
        return None
    iy, ix = np.unravel_index(np.argmax(S), S.shape)
    peak = float(S[iy, ix])
    sy = sx = 0.0
    if 0 < iy < Hh - 1 and min(S[iy - 1, ix], S[iy + 1, ix]) > (bad if maximize else -1e8):
        sy = _parab(S[iy - 1, ix], S[iy, ix], S[iy + 1, ix])
    if 0 < ix < Ww - 1 and min(S[iy, ix - 1], S[iy, ix + 1]) > (bad if maximize else -1e8):
        sx = _parab(S[iy, ix - 1], S[iy, ix], S[iy, ix + 1])
    msk = np.ones(S.shape, bool)
    msk[max(0, iy - excl):iy + excl + 1, max(0, ix - excl):ix + excl + 1] = False
    floor = bad if maximize else -1e8
    rest = S[msk & (S > floor)]
    if rest.size:
        j2 = np.argmax(np.where(msk & (S > floor), S, -1e18))
        y2, x2 = np.unravel_index(j2, S.shape)
        second = float(S[y2, x2])
        psr = float((peak - rest.mean()) / (rest.std() + 1e-9))
        p2 = (float(py0 + y2), float(px0 + x2))
    else:
        second, psr, p2 = float("nan"), float("nan"), (float("nan"), float("nan"))
    return {"py": float(py0 + iy + sy), "px": float(px0 + ix + sx), "peak": peak, "second": second, "psr": psr,
            "second_py": p2[0], "second_px": p2[1],
            "boundary": bool(iy <= 1 or ix <= 1 or iy >= Hh - 2 or ix >= Ww - 2)}


# --------------------------------------------------------------------------------------------- MIND-SSC (2D)
def mind_ssc(gray_w, delta=2, patch=2):
    g = cv2.GaussianBlur(gray_w.astype(np.float32) / 255.0, (0, 0), 1.0)
    offs = [(0, -delta), (0, delta), (-delta, 0), (delta, 0)]
    sh = [np.roll(g, (-dy, -dx), axis=(0, 1)) for dy, dx in offs]
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    D = np.stack([cv2.boxFilter((sh[a] - sh[b]) ** 2, -1, (2 * patch + 1, 2 * patch + 1)) for a, b in pairs], 0)
    V = D.mean(0, keepdims=True)
    mv = float(V.mean()) + 1e-9
    V = np.clip(V, 1e-3 * mv, 1e3 * mv)
    desc = np.exp(-D / V)
    desc = desc / (desc.max(0, keepdims=True) + 1e-9)
    return desc.astype(np.float32)


def mind_cost_window(Dt, mT, Di, mI, tl, cx, cy, rx, ry, min_frac=0.5):
    h, w = mT.shape
    mT = mT.astype(np.float64)
    mI = mI.astype(np.float64)
    ty, tx = tl
    py0, py1, px0, px1 = int(cy - ry), int(cy + ry), int(cx - rx), int(cx + rx)
    y_lo, y_hi, x_lo, x_hi = ty + py0, ty + py1 + h, tx + px0, tx + px1 + w
    sT2 = (Dt.astype(np.float64) ** 2).sum(0)
    sI2 = (Di.astype(np.float64) ** 2).sum(0)
    _, mc = _crop_pad(sI2, mI, y_lo, y_hi, x_lo, x_hi)
    sI2c, _ = _crop_pad(sI2 * mI, mI, y_lo, y_hi, x_lo, x_hi)
    N = _corr_valid(mc, mT)
    cross = 0.0
    for c in range(Dt.shape[0]):
        Ic, _ = _crop_pad(Di[c].astype(np.float64) * mI, mI, y_lo, y_hi, x_lo, x_hi)
        cross = cross + _corr_valid(Ic, Dt[c].astype(np.float64) * mT)
    cost = (_corr_valid(mc, mT * sT2) + _corr_valid(sI2c, mT) - 2 * cross) / np.maximum(N, 1.0)
    ok = N >= min_frac * mT.sum()
    return np.where(ok, cost, np.inf), py0, px0


# ----------------------------------------------------------------------------------------- phase correlation
_PC_SIGN = None


def _pc_sign():
    global _PC_SIGN
    if _PC_SIGN is None:
        rng = np.random.RandomState(0)
        ref = cv2.GaussianBlur(rng.rand(128, 128).astype(np.float32), (0, 0), 2)
        mov = np.roll(ref, (3, 5), axis=(0, 1))          # content moves (+5, +3)  => s = (+5, +3) by our convention
        win = cv2.createHanningWindow((128, 128), cv2.CV_32F)
        (dx, dy), _ = cv2.phaseCorrelate(ref, mov, win)
        _PC_SIGN = (float(np.sign(dx) * 1.0 if abs(dx) > 1 else 1.0), float(np.sign(dy) if abs(dy) > 1 else 1.0))
    return _PC_SIGN


def phase_corr(fr, fi):
    h, w = fr.shape
    win = cv2.createHanningWindow((w, h), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(fr.astype(np.float32), fi.astype(np.float32), win)
    sgx, sgy = _pc_sign()
    return float(dx * sgx), float(dy * sgy), float(resp)


# ----------------------------------------------------------------------------------------------------- ECC
def ecc_fit(fr, fi, mask_ir, init_t, motion="affine", levels=3, iters=60, eps=1e-5):
    """Coarse-to-fine ECC; warp W maps template(RGB) coords -> input(IR) coords: IR(W x) ~ RGB(x). Returns (cc, W 2x3)."""
    mt = cv2.MOTION_AFFINE if motion == "affine" else cv2.MOTION_TRANSLATION
    W = np.array([[1, 0, init_t[0]], [0, 1, init_t[1]]], np.float32)
    cc = float("nan")
    for lev in range(levels - 1, -1, -1):
        f = 2 ** lev
        h, w = fr.shape
        sz = (w // f, h // f)
        tw = cv2.resize(fr, sz, interpolation=cv2.INTER_AREA) if f > 1 else fr
        iw = cv2.resize(fi, sz, interpolation=cv2.INTER_AREA) if f > 1 else fi
        mk = (cv2.resize(mask_ir.astype(np.uint8) * 255, sz, interpolation=cv2.INTER_NEAREST) if f > 1
              else mask_ir.astype(np.uint8) * 255)
        Wl = W.copy()
        Wl[:, 2] /= f
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, eps)
        cc, Wl = cv2.findTransformECC(np.ascontiguousarray(tw), np.ascontiguousarray(iw), Wl, mt, crit, mk, 5)
        W = Wl.astype(np.float32).copy()
        W[:, 2] *= f
    return float(cc), W


def affine_params(W):
    a, b, tx = W[0]
    c, d, ty = W[1]
    sx = math.hypot(a, c)
    sy = math.hypot(b, d)
    rot = math.degrees(math.atan2(c, a))
    shear = (a * b + c * d) / max(sx * sy, 1e-9)
    return {"scale_x": sx, "scale_y": sy, "rot_deg": rot, "shear": shear, "tx": float(tx), "ty": float(ty)}


def disp_at(W, pts):
    """Displacement s(x) = W x - x at points pts (n,2) in (x,y); IR(x + s) ~ RGB(x)."""
    p = np.asarray(pts, np.float64)
    q = p @ W[:, :2].T.astype(np.float64) + W[:, 2].astype(np.float64)
    return q - p


# ------------------------------------------------------------------------------------ global estimation
def prep_global(v, r):
    H, W = v.shape[:2]
    k = max(1, int(math.ceil(W / GLOBAL_MAXW)))
    gv = gray_rgb(v)
    gr = gray_ir(r)
    gv_w, gr_w = block(gv, k), block(gr, k)
    valid_full_frac = float((gr > 8).mean())
    rgb_black_frac = float((gv <= 8).mean())
    valid_w, core = valid_masks(gr_w, 8, 5, 9)
    fr = grad_feature(gv_w)
    fi = grad_feature(gr_w) * core
    ys, xs = np.where(valid_w)
    bb = [int(xs.min()) * k, int(ys.min()) * k, int(xs.max() + 1) * k, int(ys.max() + 1) * k] if len(xs) else None
    return {"H": H, "W": W, "k": k, "gv_w": gv_w, "gr_w": gr_w, "fr": fr, "fi": fi, "valid": valid_w, "core": core,
            "valid_frac_w": float(valid_w.mean()), "valid_frac_full": valid_full_frac,
            "rgb_black_frac": rgb_black_frac, "valid_bbox": bb}


def _sh_report(p, k, W, H):
    """p: peak dict with px, py in working px -> orig and input px."""
    sx_o, sy_o = p["px"] * k, p["py"] * k
    sx_i, sy_i = to_input(sx_o, sy_o, W, H)
    return sx_o, sy_o, sx_i, sy_i


def global_estimate(v, r, frac=RANGE_FRAC, do_mind=True, do_pc=True, do_ecc=True):
    P = prep_global(v, r)
    H, W, k = P["H"], P["W"], P["k"]
    fr, fi, core = P["fr"], P["fi"], P["core"]
    Hw, Ww = fr.shape
    rx, ry = int(math.ceil(frac * Ww)), int(math.ceil(frac * Hw))
    T = fr[ry:Hw - ry, rx:Ww - rx]
    mT = np.ones_like(T, dtype=bool)
    out = {"H": H, "W": W, "k": k, "valid_frac_w": P["valid_frac_w"], "valid_frac_full": P["valid_frac_full"],
           "rgb_black_frac": P["rgb_black_frac"], "valid_bbox": P["valid_bbox"], "range_in": [frac * INPUT, frac * INPUT]}
    M, py0, px0 = ncc_window(T, mT, fi, core, (ry, rx), 0, 0, rx, ry, min_frac=0.5)
    pk = peak_stats(M, py0, px0, excl=4)
    if pk is None:
        out["ncc"] = None
    else:
        sx_o, sy_o, sx_i, sy_i = _sh_report(pk, k, W, H)
        out["ncc"] = {"sx_o": sx_o, "sy_o": sy_o, "sx_in": sx_i, "sy_in": sy_i, "peak": pk["peak"], "second": pk["second"],
                      "psr": pk["psr"], "boundary": pk["boundary"],
                      "second_sx_in": to_input(pk["second_px"] * k, 0, W, H)[0], "second_sy_in": to_input(0, pk["second_py"] * k, W, H)[1]}
    if do_mind:
        try:
            Dr, Di = mind_ssc(P["gv_w"]), mind_ssc(P["gr_w"])
            Dt = Dr[:, ry:Hw - ry, rx:Ww - rx]
            Cm, qy0, qx0 = mind_cost_window(Dt, mT, Di, core, (ry, rx), 0, 0, rx, ry)
            pm = peak_stats(Cm, qy0, qx0, excl=4, maximize=False)
            fin = Cm[np.isfinite(Cm)]
            if pm is None:
                out["mind"] = None
            else:
                sx_o, sy_o, sx_i, sy_i = _sh_report(pm, k, W, H)
                z = float((np.median(fin) + pm["peak"]) / (fin.std() + 1e-9))   # peak = -cost_min
                out["mind"] = {"sx_o": sx_o, "sy_o": sy_o, "sx_in": sx_i, "sy_in": sy_i, "z": z, "boundary": pm["boundary"],
                               "psr": pm["psr"]}
        except Exception as e:  # noqa
            out["mind"] = {"error": repr(e)}
    if do_pc:
        try:
            dx, dy, resp = phase_corr(fr * 1.0, fi * 1.0)
            sx_i, sy_i = to_input(dx * k, dy * k, W, H)
            out["pc"] = {"sx_o": dx * k, "sy_o": dy * k, "sx_in": sx_i, "sy_in": sy_i, "resp": resp}
        except Exception as e:  # noqa
            out["pc"] = {"error": repr(e)}
    if do_ecc:
        init = (pk["px"], pk["py"]) if pk is not None else (0.0, 0.0)
        res = {}
        try:
            best = None
            for name, t0 in (("ncc_init", init), ("zero_init", (0.0, 0.0))):
                try:
                    cc, Wm = ecc_fit(fr, fi, core, t0, "affine")
                except cv2.error:
                    continue
                if best is None or cc > best[0]:
                    best = (cc, Wm, name)
            try:
                cct, Wt = ecc_fit(fr, fi, core, init, "translation")
            except cv2.error:
                cct, Wt = float("nan"), None
            if best is not None:
                cc, Wm, name = best
                ap = affine_params(Wm)
                c = np.array([[Ww / 2.0, Hw / 2.0]])
                d_c = disp_at(Wm, c)[0] * k
                corners = np.array([[0, 0], [Ww, 0], [0, Hw], [Ww, Hw]], float)
                d_k = disp_at(Wm, corners) * k
                sx_i, sy_i = to_input(d_c[0], d_c[1], W, H)
                res = {"cc_aff": cc, "cc_trans": cct, "init": name, "params": ap, "W": [[float(x) for x in row] for row in Wm],
                       "center_sx_o": float(d_c[0]), "center_sy_o": float(d_c[1]), "center_sx_in": sx_i, "center_sy_in": sy_i,
                       "corner_disp_o": d_k.tolist(),
                       "nonuniform_o": float(np.abs(d_k - d_c).max()),
                       "k": k}
                if Wt is not None:
                    res["trans_sx_o"], res["trans_sy_o"] = float(Wt[0, 2] * k), float(Wt[1, 2] * k)
            out["ecc"] = res
        except Exception as e:  # noqa
            out["ecc"] = {"error": repr(e)}
    return out


# ---------------------------------------------------------------------------------------- local matching
def _aligned(v, k, lo=True):
    return (v // k) * k if lo else -((-v) // k) * k


def local_match(gv, gr, valid_full, box, cx_o, cy_o, rx_o, ry_o, min_frac=0.6, roi_scale=1.6, roi_min=48, roi_max_w=160):
    """Match the RGB ROI around a GT box (xyxy, orig px) against IR over shifts s in [c-r, c+r] (orig px).
    Returns dict or {'status': ...}."""
    H, W = gv.shape
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    rw, rh = max(roi_scale * bw, roi_min), max(roi_scale * bh, roi_min)
    k = max(1, int(math.ceil(max(rw, rh) / roi_max_w)))
    X0 = int(max(0, _aligned(int(cx - rw / 2), k)))
    X1 = int(min(W, _aligned(int(math.ceil(cx + rw / 2)), k, lo=False)))
    Y0 = int(max(0, _aligned(int(cy - rh / 2), k)))
    Y1 = int(min(H, _aligned(int(math.ceil(cy + rh / 2)), k, lo=False)))
    if (X1 - X0) // k < 24 or (Y1 - Y0) // k < 24:
        return {"status": "roi_too_small", "k": k}
    # IR crop wide enough for the whole search window
    pxmin, pxmax = cx_o - rx_o, cx_o + rx_o
    pymin, pymax = cy_o - ry_o, cy_o + ry_o
    IX0 = int(max(0, _aligned(int(X0 + pxmin) - 2 * k, k)))
    IX1 = int(min(W, _aligned(int(math.ceil(X1 + pxmax)) + 2 * k, k, lo=False)))
    IY0 = int(max(0, _aligned(int(Y0 + pymin) - 2 * k, k)))
    IY1 = int(min(H, _aligned(int(math.ceil(Y1 + pymax)) + 2 * k, k, lo=False)))
    IX0, IY0 = min(IX0, X0), min(IY0, Y0)
    IX1, IY1 = max(IX1, X1), max(IY1, Y1)
    # clip crop dims to multiples of k
    IX1 = IX0 + ((IX1 - IX0) // k) * k
    IY1 = IY0 + ((IY1 - IY0) // k) * k
    T = grad_feature(block(gv[Y0:Y1, X0:X1], k), 1.0, False)
    Ig = block(gr[IY0:IY1, IX0:IX1], k)
    I = grad_feature(Ig, 1.0, False)
    vm = block(valid_full[IY0:IY1, IX0:IX1].astype(np.uint8) * 255, k) > 127
    vm = cv2.morphologyEx(vm.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    core = cv2.erode(vm, np.ones((5, 5), np.uint8)).astype(bool)
    core[:3, :] = core[-3:, :] = False
    core[:, :3] = core[:, -3:] = False
    I = I * core
    # template mask: exclude the 3-px rim (feature wrap/edge effects)
    mT = np.ones_like(T, bool)
    mT[:3, :] = mT[-3:, :] = False
    mT[:, :3] = mT[:, -3:] = False
    tl = ((Y0 - IY0) // k, (X0 - IX0) // k)
    rxw, ryw = int(math.ceil(rx_o / k)), int(math.ceil(ry_o / k))
    M, py0, px0 = ncc_window(T, mT, I, core, tl, int(round(cx_o / k)), int(round(cy_o / k)), rxw, ryw, min_frac=min_frac)
    pk = peak_stats(M, py0, px0, excl=3)
    if pk is None:
        return {"status": "no_valid_window", "k": k}
    out = {"status": "ok", "k": k, "roi_wh_w": [T.shape[1], T.shape[0]], "sx_o": pk["px"] * k, "sy_o": pk["py"] * k,
           "peak": pk["peak"], "second": pk["second"], "psr": pk["psr"], "boundary": pk["boundary"],
           "win_o": [float(cx_o), float(cy_o), float(rx_o), float(ry_o)],
           "T_std": float(T[mT].std()), "T_mean": float(T[mT].mean())}
    return out


def inject_shift(r, tx_o, ty_o):
    """Move IR content by +(tx_o, ty_o) orig px (bilinear, zero fill)."""
    h, w = r.shape[:2]
    M = np.array([[1, 0, tx_o], [0, 1, ty_o]], np.float32)
    return cv2.warpAffine(r, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
