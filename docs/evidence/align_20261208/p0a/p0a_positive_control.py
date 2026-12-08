"""P0-A: why does synthetic known-shift recovery fail?  Positive-control study on the SAME synthetic features/task as
research/rpsb_v2/mech.py (make_fields / shift_field / stride 16 / limit 5 cells = 80 input px / GRID 40 / C 64).

Predictors evaluated by ONE common evaluator (identical shifts, fields, interior crop, metric):
  oracle        known true shift                     (plumbing check: EPE 0, recovery cos ~1)
  zero          zero offset                          (baseline: EPE = |s|)
  random        uniform random offset in +-limit     (chance level)
  match_*       non-learned local cost-volume correlation matching (+ parabola sub-pixel)
  learned V0    the original EffectiveScaleFusionV2 offset/weight heads, trained exactly as mech.run_combo
  learned V0L   same head, long/high-LR (optimisation-only test)
  ridge-LS      closed-form best LINEAR 3x3 / 5x5 head (capacity bound of V0 structure, no SGD)
  V1/V2/V3      learned heads with a cost-volume input / small ReLU conv stack / dilated ReLU conv stack
Further: matching vs |shift| (incl. out-of-range -115 px control), cross-modal-ness of the synthetic pair (same / polarity
inversion / orthogonal channel mixing / random MLP / partial shared content alpha), reconstruction-loss gradient vs offset error.

Synthetic same-modality success says nothing about real RGB<->IR correspondence; the cross-modal-ness grid only probes how the
matching operators degrade when the two 'modalities' share less content.  No GPU, no checkpoints, no labels, no real images.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from research.rpsb_v2 import mech as M  # noqa: E402
from research.rpsb_v2.model import EffectiveScaleFusionV2  # noqa: E402

STRIDE, GRID, C, LIMIT = M.STRIDE, M.GRID, M.C, M.LIMIT_PX / M.STRIDE   # 16, 40, 64, 5.0 cells
IN = (10, 30)            # common interior crop (covers |shift|<=7.2 cells + window)
IN_ORIG = (7, GRID - 7)  # crop used by mech.py
HIST_NEG = -115.12 / STRIDE  # historical R19 single-instance case, cells (out-of-range negative control)


def shift_int(x, dx, dy):
    """out(p) = x(p + (dx,dy)) with zero padding; integer cells."""
    r = max(abs(dx), abs(dy))
    if r == 0:
        return x
    h, w = x.shape[-2:]
    xp = F.pad(x, (r, r, r, r))
    return xp[:, :, r + dy:r + dy + h, r + dx:r + dx + w]


def resample(f_s, d):
    """Average over K points of f_s sampled at p + d_k  (d: B,K,2,H,W cells; channel 0 = x)."""
    b, _, h, w = f_s.shape
    ys, xs = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    base = torch.stack((xs, ys), -1).float()
    out = 0
    for k in range(d.shape[1]):
        pos = base[None] + d[:, k].permute(0, 2, 3, 1)
        grid = torch.stack((2 * pos[..., 0] / (w - 1) - 1, 2 * pos[..., 1] / (h - 1) - 1), -1)
        out = out + F.grid_sample(f_s, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    return out / d.shape[1]


# ------------------------------------------------------------------ predictors (all: (f, f_s, s_cells) -> (B,K,2,H,W) cells)
def p_oracle(f, f_s, s):
    b, _, h, w = f.shape
    return s.view(1, 1, 2, 1, 1).expand(b, 1, 2, h, w).clone()


def p_zero(f, f_s, s):
    b, _, h, w = f.shape
    return torch.zeros(b, 1, 2, h, w)


def make_p_random(seed):
    def p(f, f_s, s):
        g = torch.Generator().manual_seed(seed)
        b, _, h, w = f.shape
        return (torch.rand(b, 4, 2, h, w, generator=g) * 2 - 1) * LIMIT
    return p


def _wmean(x, win):
    return F.avg_pool2d(x, win, 1, win // 2) if win > 1 else x


def _cos_map(a, b):
    return (a * b).sum(1, keepdim=True) / (a.norm(dim=1, keepdim=True) * b.norm(dim=1, keepdim=True) + 1e-6)


def self_sim_desc(x, rad=2):
    us = [(rad, 0), (-rad, 0), (0, rad), (0, -rad), (rad, rad), (-rad, -rad), (rad, -rad), (-rad, rad)]
    return torch.cat([_cos_map(x, shift_int(x, ux, uy)) for ux, uy in us], 1)


def cost_volume(f, f_s, R, win, kind):
    """score[b, iy, ix, y, x] for candidate d=(ix-R, iy-R): similarity of f(p) with f_s(p+d)."""
    if kind == "selfsim":
        a, g = self_sim_desc(f), self_sim_desc(f_s)
    else:
        a, g = f, f_s
    out = []
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            gd = shift_int(g, dx, dy)
            if kind == "selfsim":
                sc = -_wmean(((a - gd) ** 2).sum(1, keepdim=True), win)
            else:
                sc = _wmean(_cos_map(a, gd), win)
                if kind == "abscos":
                    sc = sc.abs()
            out.append(sc)
    n = 2 * R + 1
    return torch.cat(out, 1).view(f.shape[0], n, n, *f.shape[-2:])


def _parabola(l, c, r):
    den = l - 2 * c + r
    sub = torch.where(den.abs() > 1e-9, 0.5 * (l - r) / den.clamp(max=-1e-9), torch.zeros_like(c))
    return sub.clamp(-0.5, 0.5)


def make_matcher(R, win=5, kind="cos"):
    def p(f, f_s, s):
        v = cost_volume(f, f_s, R, win, kind)  # B,n,n,H,W
        b, n, _, h, w = v.shape
        flat = v.reshape(b, n * n, h, w)
        idx = flat.argmax(1)
        iy, ix = idx // n, idx % n
        bi, yi, xi = torch.meshgrid(torch.arange(b), torch.arange(h), torch.arange(w), indexing="ij")
        pick = lambda jy, jx: v[bi, jy.clamp(0, n - 1), jx.clamp(0, n - 1), yi, xi]
        c = pick(iy, ix)
        sx = _parabola(pick(iy, ix - 1), c, pick(iy, ix + 1)) * ((ix > 0) & (ix < n - 1))
        sy = _parabola(pick(iy - 1, ix), c, pick(iy + 1, ix)) * ((iy > 0) & (iy < n - 1))
        dxy = torch.stack((ix.float() - R + sx, iy.float() - R + sy), 1)
        p.last_peak = c  # peak score (for diagnostics)
        return dxy[:, None]
    return p


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def eval_cases(pred, fields, cases, crop=IN, f_ir_base=None):
    a, z = crop
    b = fields.shape[0]
    base = fields if f_ir_base is None else f_ir_base
    res = {}
    for sx_, sy_ in cases:
        sx, sy = torch.full((b,), float(sx_)), torch.full((b,), float(sy_))
        f_s = M.shift_field(base, sx, sy)
        s = torch.tensor([float(sx_), float(sy_)])
        d = pred(fields, f_s, s)[..., a:z, a:z]
        tgt = s.view(1, 1, 2, 1, 1)
        epe = ((d - tgt) * STRIDE).pow(2).sum(2).sqrt()
        axis = 0 if abs(sx_) >= abs(sy_) else 1
        sa = [sx_, sy_][axis]
        gain = float(d[:, :, axis].mean() / sa) if abs(sa) > 1e-6 else float("nan")
        rec = resample(f_s, pred(fields, f_s, s))[..., a:z, a:z]
        ref = fields[..., a:z, a:z]
        cos_rec = float(F.cosine_similarity(rec.flatten(1), ref.flatten(1)).mean())
        cos_base = float(F.cosine_similarity(f_s[..., a:z, a:z].flatten(1), ref.flatten(1)).mean())
        res[(round(sx_, 4), round(sy_, 4))] = dict(
            shift_px=[sx_ * STRIDE, sy_ * STRIDE], epe_median_px=float(epe.median()), epe_mean_px=float(epe.mean()),
            success_le4px=float((epe <= 4).float().mean()), success_le8px=float((epe <= 8).float().mean()),
            response_gain=gain, rec_cos=cos_rec, nocorr_cos=cos_base)
    return res


def summarize(res, keys=None):
    rows = [v for k, v in res.items() if keys is None or k in keys]
    t = lambda name: float(torch.tensor([r[name] for r in rows]).mean())
    return dict(epe_median_px=float(torch.tensor([r["epe_median_px"] for r in rows]).median()), epe_mean_px=t("epe_mean_px"),
                success_le4px=t("success_le4px"), success_le8px=t("success_le8px"), rec_cos=t("rec_cos"), nocorr_cos=t("nocorr_cos"))


def sweep_cases(mags, dirs=("x", "y", "diag")):
    cs = []
    for m in mags:
        if m == 0:
            cs.append((0.0, 0.0))
            continue
        for sgn in (1, -1):
            if "x" in dirs:
                cs.append((sgn * m, 0.0))
            if "y" in dirs:
                cs.append((0.0, sgn * m))
            if "diag" in dirs:
                cs.append((sgn * m / math.sqrt(2), -sgn * m / math.sqrt(2)))
    return cs


# ------------------------------------------------------------------ learned heads
class OrigHead:
    """EffectiveScaleFusionV2 offset/weight heads exactly as in mech.run_combo."""

    def __init__(self, act="tanh", sampling="softmax", seed=100):
        torch.manual_seed(seed)
        self.layer = EffectiveScaleFusionV2(C, C, STRIDE, int(M.LIMIT_PX), points=4, mid=32, gate="sigmoid", offset_act=act, sampling=sampling)
        for p in self.layer.parameters():
            p.requires_grad_(False)
        self.layer.offset.weight.requires_grad_(True)
        self.layer.offset.bias.requires_grad_(True)
        if sampling != "uniform":
            self.layer.weight.weight.requires_grad_(True)
            self.layer.weight.bias.requires_grad_(True)

    def params(self):
        return [p for p in self.layer.parameters() if p.requires_grad]

    def delta(self, f, f_s):
        _, o0, w0 = self.layer.predict(f, f)
        _, o1, w1 = self.layer.predict(f, f_s)
        return o1 - o0, o1, w1

    def __call__(self, f, f_s, s=None):
        return self.delta(f, f_s)[0]


class StackHead(nn.Module):
    """V2/V3: frozen random rgb_red (as in the original), then ReLU conv stack on cat(rgb_red(f), f_s); delta = L(tanh h1 - tanh h0)."""

    def __init__(self, dil=(1, 1), seed=100, hidden=64):
        super().__init__()
        torch.manual_seed(seed)
        self.rgb_red = nn.Conv2d(C, 32, 1)
        self.rgb_red.requires_grad_(False)
        layers, cin = [], 32 + C
        for d in dil:
            layers += [nn.Conv2d(cin, hidden, 3, padding=d, dilation=d), nn.ReLU()]
            cin = hidden
        layers += [nn.Conv2d(cin, 2, 3, padding=1)]
        self.net = nn.Sequential(*layers)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def params(self):
        return [p for p in self.parameters() if p.requires_grad]

    def raw(self, f, f_s):
        return self.net(torch.cat((self.rgb_red(f), f_s), 1))

    def delta(self, f, f_s):
        d = LIMIT * (torch.tanh(self.raw(f, f_s)) - torch.tanh(self.raw(f, f)))
        return d[:, None], None, None

    def __call__(self, f, f_s, s=None):
        return self.delta(f, f_s)[0]


class CostVolHead(nn.Module):
    """V1: non-learned cost volume (R=5, window 5, cosine) as INPUT, learned 1x1 MLP readout 121->64->2."""

    def __init__(self, seed=100, hidden=64, R=5):
        super().__init__()
        torch.manual_seed(seed)
        self.R = R
        n = (2 * R + 1) ** 2
        self.net = nn.Sequential(nn.Conv2d(n, hidden, 1), nn.ReLU(), nn.Conv2d(hidden, 2, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def params(self):
        return list(self.parameters())

    def raw(self, f, f_s):
        v = cost_volume(f, f_s, self.R, 5, "cos")
        return self.net(v.flatten(1, 2) * 4.0)

    def delta(self, f, f_s):
        d = LIMIT * (torch.tanh(self.raw(f, f_s)) - torch.tanh(self.raw(f, f)))
        return d[:, None], None, None

    def __call__(self, f, f_s, s=None):
        return self.delta(f, f_s)[0]


def train_head(head, steps, lr, seed, rec_weight=0.0, shifts=(-4., -2., -1., 0., 1., 2., 4.), continuous=False, bs=16, log_every=0):
    """Same task as mech.run_combo: 256 train fields, delta-offset L1 (cells) on crop 7:33 (+ optional 0.1*recovery MSE)."""
    opt = torch.optim.Adam(head.params(), lr=lr)
    train_set = M.make_fields(256, seed)
    st = torch.tensor(shifts)
    ones = torch.ones(1, 1, GRID, GRID)
    a, z = IN_ORIG
    hist = []
    for step in range(steps):
        idx = torch.randint(0, len(train_set), (bs,))
        f = train_set[idx]
        if continuous:
            sx, sy = (torch.rand(bs) * 2 - 1) * 4.5, (torch.rand(bs) * 2 - 1) * 4.5
        else:
            sx, sy = st[torch.randint(0, len(st), (bs,))], st[torch.randint(0, len(st), (bs,))]
        f_s = M.shift_field(f, sx, sy)
        delta, o1, w1 = head.delta(f, f_s)
        tgt = torch.stack((sx, sy), -1).view(bs, 1, 2, 1, 1)
        loss = (delta[..., a:z, a:z] - tgt).abs().mean()
        if rec_weight > 0 and o1 is not None:
            sampled, _ = head.layer.sample(f_s, ones.expand(bs, -1, -1, -1), o1, w1)
            loss = loss + rec_weight * F.mse_loss(sampled[:, :, a:z, a:z], f[:, :, a:z, a:z])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if log_every and (step % log_every == 0 or step == steps - 1):
            hist.append((step, float(loss)))
    return hist


# ------------------------------------------------------------------ closed-form linear head (capacity bound of V0 structure)
@torch.no_grad()
def ridge_linear(ks, n_train_fields, n_rows, seed, lam=1e-2):
    """delta_x ~ sum_taps W * (f_s - f) (what a bias-free linear conv head on cat(rgb_red(f), f_s) can express in the small-
    activation regime; rgb_red enters off1 and off0 identically and cancels).  Fit by ridge on x-shifts, test on unseen fields/shifts."""
    pad = ks // 2

    def build(fields, shifts, rows, g):
        xs, ys = [], []
        for s in shifts:
            f_s = M.shift_field(fields, torch.full((len(fields),), float(s)), torch.zeros(len(fields)))
            diff = f_s - fields
            u = F.unfold(diff, ks, padding=pad)  # B, C*ks*ks, H*W
            u = u.view(len(fields), -1, GRID, GRID)[:, :, 10:30, 10:30].permute(0, 2, 3, 1).reshape(-1, C * ks * ks)
            sel = torch.randint(0, u.shape[0], (rows,), generator=g)
            xs.append(u[sel])
            ys.append(torch.full((rows,), float(s)))
        return torch.cat(xs), torch.cat(ys)

    g = torch.Generator().manual_seed(seed)
    tr = M.make_fields(n_train_fields, seed)
    te = M.make_fields(64, seed + 1000)
    shifts_tr = [-4., -2., -1., 0., 1., 2., 4.]
    shifts_te = [-3., -1.5, 0., 1.5, 3.]
    X, y = build(tr, shifts_tr, n_rows // len(shifts_tr), g)
    Xt, yt = build(te, shifts_te, 2000, g)
    A = X.T @ X + lam * X.shape[0] * torch.eye(X.shape[1])
    w = torch.linalg.solve(A, X.T @ y)
    pred = Xt @ w
    r2 = 1 - float(((pred - yt) ** 2).sum() / ((yt - yt.mean()) ** 2).sum())
    corr = float(torch.corrcoef(torch.stack((pred, yt)))[0, 1])
    train_r2 = 1 - float(((X @ w - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return dict(kernel=ks, n_features=int(C * ks * ks), n_train_rows=int(X.shape[0]), train_r2=train_r2, test_r2=r2, test_corr=corr,
                test_pred_abs_mean_cells=float(pred.abs().mean()), test_target_abs_mean_cells=float(yt.abs().mean()))


# ------------------------------------------------------------------ cross-modal-ness of the synthetic pair
def make_ir(f, mode, seed, alpha=1.0):
    g = torch.Generator().manual_seed(seed)
    if mode == "same":
        return f
    if mode == "neg":
        return -f
    if mode == "ortho":
        q, _ = torch.linalg.qr(torch.randn(C, C, generator=g))
        return torch.einsum("oc,bchw->bohw", q, f)
    if mode == "mlp":
        w1, w2 = torch.randn(C, 96, generator=g) / math.sqrt(C), torch.randn(96, C, generator=g) / math.sqrt(96)
        h = torch.relu(torch.einsum("cd,bchw->bdhw", w1, f))
        o = torch.einsum("de,bdhw->behw", w2, h)
        return o / o.flatten(1).std(1).view(-1, 1, 1, 1)
    if mode == "alpha":
        n = M.make_fields(f.shape[0], seed + 777)
        return alpha * f + math.sqrt(1 - alpha ** 2) * n
    raise ValueError(mode)


# ------------------------------------------------------------------ offset gradient / capture range
def recon_gradient_curve(fields, shift, errs, mode="same", alpha=1.0, seed=0):
    """L(o) = mean ||f_s(p+o) - f(p)||^2 / C over interior; o = s + e (uniform global offset).  Returns |dL/do| vs e."""
    base = make_ir(fields, mode, seed, alpha)
    out = []
    a, z = IN
    for e in errs:
        b = fields.shape[0]
        f_s = M.shift_field(base, torch.full((b,), float(shift)), torch.zeros(b))
        o = torch.tensor(float(shift) + e, requires_grad=True)
        samp = M.shift_field(f_s, (-o).expand(b), torch.zeros(b))  # f_s(p + o)
        ref = fields if mode in ("same", "alpha", "neg") else fields
        tgt = -ref if mode == "neg" else ref  # for 'neg' compare to negated reference so the minimum is at e=0
        loss = ((samp - tgt)[..., a:z, a:z] ** 2).mean()
        loss.backward()
        out.append(dict(err_cells=e, loss=float(loss), abs_grad=abs(float(o.grad))))
    return out


def autocorr(fields, maxd=8):
    f = fields
    out = {}
    a, z = IN
    for d in [0, .25, .5, 1, 1.5, 2, 3, 4, 5, 6, 8]:
        if d > maxd:
            continue
        fs = M.shift_field(f, torch.full((len(f),), float(d)), torch.zeros(len(f)))
        out[str(d)] = float(F.cosine_similarity(fs[..., a:z, a:z].flatten(1), f[..., a:z, a:z].flatten(1)).mean())
    return out


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--stack_steps", type=int, default=2000)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    sm = a.smoke
    nev = 8 if sm else 64
    log = lambda *x: print(f"[{time.time() - t0:7.1f}s]", *x, flush=True)
    result = dict(schema="mmd-p0a-positive-control-v1", torch=torch.__version__, threads=a.threads, smoke=sm,
                  geometry=dict(stride=STRIDE, grid=GRID, channels=C, limit_cells=LIMIT, limit_px=M.LIMIT_PX, interior_crop=IN))
    ev = M.make_fields(nev, 1100)  # same eval-field seed as mech.py seed 100

    # 1. field statistics + gradient / capture range
    result["field_autocorr_cosine"] = autocorr(ev)
    errs = [0.0, .25, .5, 1, 1.5, 2, 3, 4, 5, 6]
    result["recon_gradient"] = {}
    for tag, (mode, alpha) in {"same": ("same", 1.0), "alpha0.5": ("alpha", .5), "alpha0.3": ("alpha", .3)}.items():
        result["recon_gradient"][tag] = {str(s): recon_gradient_curve(ev, s, errs, mode, alpha) for s in (1.0, 4.0)}
    tt = torch.tensor([0., .2, 1., 2., 3., 5.])
    result["tanh_derivative_vs_raw"] = {str(float(x)): float(1 - torch.tanh(x) ** 2) for x in tt}
    result["softsign_derivative_vs_raw"] = {str(float(x)): float(1 / (1 + abs(x)) ** 2) for x in tt}
    log("autocorr", result["field_autocorr_cosine"])

    # 2. magnitude sweep, same-modality synthetic, all non-learned predictors
    mags = [0, .25, .5, 1, 2, 3, 4, 5, 6, abs(HIST_NEG)] if not sm else [0, 1, 4]
    cases = sweep_cases(mags)
    preds = {"oracle": p_oracle, "zero": p_zero, "random": make_p_random(5),
             "match_cos_R5": make_matcher(5, 5, "cos"), "match_cos_R8": make_matcher(8, 5, "cos")}
    if sm:
        preds.pop("match_cos_R8")
    sweep = {}
    for name, p in preds.items():
        res = eval_cases(p, ev, cases)
        by_mag = {}
        for m in mags:
            keys = [k for k in res if abs(math.hypot(*k) - m) < 1e-3]
            by_mag[str(round(m, 3))] = dict(shift_px=round(m * STRIDE, 2), **summarize(res, keys))
        sweep[name] = by_mag
        log("sweep", name, {k: round(v["epe_median_px"], 2) for k, v in by_mag.items()})
    result["sweep_same_modality"] = sweep

    # 3. original learned predictor and structure/optimisation variants (identical task, identical evaluator)
    orig_cases = [(s, 0.) for s in (-4., -2., -1., 1., 2., 4.)] + [(0., s) for s in (-4., -2., -1., 1., 2., 4.)] + [(HIST_NEG, 0.)]
    in_range = orig_cases[:-1]
    learned = {}

    def run_variant(tag, make, steps, lr, rec_w, continuous=False, seeds=None):
        outs = []
        for sd in range(a.seeds if seeds is None else seeds):
            seed = 100 + sd
            head = make(seed)
            t1 = time.time()
            hist = train_head(head, 40 if sm else steps, lr, seed, rec_weight=rec_w, continuous=continuous, log_every=max(1, steps // 6))
            res = eval_cases(head, ev, orig_cases, crop=IN)
            res_o = eval_cases(head, ev, orig_cases, crop=IN_ORIG)
            outs.append(dict(seed=seed, train_seconds=time.time() - t1, loss_history=hist,
                             in_range_common_crop=summarize(res, in_range), in_range_orig_crop=summarize(res_o, in_range),
                             per_case_common_crop={f"{k[0] * STRIDE:+.0f},{k[1] * STRIDE:+.0f}px": v for k, v in res.items()}))
            log(tag, seed, {k: round(v, 3) for k, v in outs[-1]["in_range_common_crop"].items()}, f"{time.time() - t1:.0f}s")
        learned[tag] = outs

    run_variant("V0_orig_tanh_softmax(mech.py protocol)", lambda s: OrigHead("tanh", "softmax", s), a.steps, 2e-3, 0.1)
    run_variant("V0_orig_softsign_softmax", lambda s: OrigHead("softsign", "softmax", s), a.steps, 2e-3, 0.1)
    run_variant("V0_L1only_tanh", lambda s: OrigHead("tanh", "uniform", s), a.steps, 2e-3, 0.0)
    run_variant("V0L_long_highLR_continuous_shifts", lambda s: OrigHead("tanh", "uniform", s), 400 if sm else 5000, 1e-2, 0.0, continuous=True, seeds=1)
    run_variant("V1_costvolume_input_MLP_readout", lambda s: CostVolHead(s), 400 if sm else 1500, 2e-3, 0.0, continuous=True, seeds=1)
    run_variant("V2_ReLU3conv_RF7cells", lambda s: StackHead((1, 1), s), a.stack_steps, 1e-3, 0.0, continuous=True, seeds=1)
    run_variant("V3_ReLU3conv_dilated124_RF15cells", lambda s: StackHead((1, 2, 4), s), a.stack_steps, 1e-3, 0.0, continuous=True, seeds=1)
    result["learned"] = learned

    # 4. closed-form linear-head capacity bound
    result["ridge_linear_head"] = [ridge_linear(k, 64 if sm else 192, 3000 if sm else 40000, 100) for k in (3, 5)]
    log("ridge", [(r["kernel"], round(r["test_r2"], 4), round(r["train_r2"], 4)) for r in result["ridge_linear_head"]])

    # 5. real-vs-synthetic cross-modal-ness grid (non-learned matchers only)
    grid_cases = [(0., 0.), (1., 0.), (0., -2.5), (4., 0.)] if not sm else [(0., 0.), (2., 0.)]
    ev2 = M.make_fields(8 if sm else 32, 1100)
    conds = [("same", 1.0), ("neg", 1.0), ("ortho", 1.0), ("mlp", 1.0), ("alpha", .7), ("alpha", .5), ("alpha", .3), ("alpha", .1)]
    mats = {"cos": make_matcher(5, 5, "cos"), "abscos": make_matcher(5, 5, "abscos"), "selfsim": make_matcher(5, 5, "selfsim")}
    xgrid = {}
    for mode, al in conds:
        ir = make_ir(ev2, mode, 31, al)
        ir = ir / ir.flatten(1).std(1).view(-1, 1, 1, 1)
        row = {}
        for mname, mp in mats.items():
            res = eval_cases(mp, ev2, grid_cases, f_ir_base=ir)
            row[mname] = {k: round(v, 3) for k, v in summarize(res, [k for k in res if k != (0.0, 0.0)]).items() if k in ("epe_median_px", "success_le4px", "success_le8px")}
        xgrid[f"{mode}{'' if mode != 'alpha' else al}"] = row
        log("xmodal", mode, al, row)
    result["cross_modal_grid"] = xgrid
    result["seconds"] = time.time() - t0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1, default=float))
    log("done")


if __name__ == "__main__":
    main()
