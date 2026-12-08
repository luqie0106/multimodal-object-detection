"""CPU mechanism diagnostics for RPSB-v2 (synthetic cached-feature version; no GPU, no checkpoints, no labels).

 A  activation numerics: tanh vs softsign value/gradient in FP32/BF16, initial-position equivalence, bound check.
 B  known-displacement recovery: only the real offset/weight heads (EffectiveScaleFusionV2, stride 16, limit 80px = 5 cells) are
    trained with explicit delta-offset supervision (IR content shifted by +s => sampled offset increment +s versus the unshifted
    prediction), plus a small feature-recovery term so the sampling weights receive a signal. Evaluation on unseen fields and
    shifts, interior region only. The ~-115px historical case is an out-of-range NEGATIVE control (saturation expected).
 Combos (act, sampling): tanh/softmax, softsign/softmax, tanh/uniform, tanh/temp, softsign/uniform.
Synthetic features test learner response/sign/saturation only; they are not real RGB<->IR registration labels.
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
import torch.nn.functional as F  # noqa: E402
from research.rpsb_v2.model import EffectiveScaleFusionV2, softsign, softsign_bias_for_tanh  # noqa: E402

STRIDE, GRID, C = 16, 40, 64
LIMIT_PX = 80.0


def activation_numerics() -> dict:
    out = {}
    x0 = torch.tensor([0., .2, 1., 1.83, 3., 5., 10., 19., 40., 100.], dtype=torch.float32)
    for name, fn in (("tanh", torch.tanh), ("softsign", softsign)):
        rec = {}
        for dt in (torch.float32, torch.bfloat16):
            x = x0.to(dt).clone().requires_grad_(True)
            y = fn(x)
            y.sum().backward()
            rec[str(dt).split(".")[1]] = dict(x=x0.tolist(), y_frac_of_limit=[round(float(v), 6) for v in y.detach().float()],
                                              grad=[float(v) for v in x.grad.float()])
        xs = torch.linspace(-60, 60, 200001)
        fine = fn(xs)
        rec["frac_of_limit_ge_0.95_at_abs_x"] = float(xs[(fine.abs() >= .95).nonzero()[:, 0]].abs().min())
        rec["bf16_distinct_values_in_[.9,1)"] = int(torch.unique(fn(torch.linspace(0, 100, 100001)).to(torch.bfloat16).float().clamp(.9, 1)).numel())
        out[name] = rec
    bias = .2 * torch.tensor([1., 0., -1., 0., 0., 1., 0., -1.])
    t = torch.tanh(bias)
    out["initial_position_match_max_abs_frac"] = float((softsign(softsign_bias_for_tanh(bias)) - t).abs().max())
    out["initial_px_per_axis_stride16"] = float(torch.tanh(torch.tensor(.2)) * LIMIT_PX)
    return out


def shift_field(f: torch.Tensor, dx: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    """new(y) = f(y - s): content moves by +s (cells). dx, dy: (B,) cells; zero padding; fractional ok."""
    b, _, h, w = f.shape
    ys, xs = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    px = xs[None].float() - dx.view(-1, 1, 1)
    py = ys[None].float() - dy.view(-1, 1, 1)
    grid = torch.stack((2 * px / (w - 1) - 1, 2 * py / (h - 1) - 1), -1)
    return F.grid_sample(f, grid, mode="bilinear", padding_mode="zeros", align_corners=True)


def make_fields(n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    f = torch.randn(n, C, GRID // 2, GRID // 2, generator=g)
    f = F.interpolate(f, size=(GRID, GRID), mode="bilinear", align_corners=False)
    return f / f.flatten(1).std(1).view(-1, 1, 1, 1)


def run_combo(act: str, sampling: str, steps: int, seed: int) -> dict:
    torch.manual_seed(seed)
    layer = EffectiveScaleFusionV2(C, C, STRIDE, int(LIMIT_PX), points=4, mid=32, gate="sigmoid", offset_act=act, sampling=sampling)
    for p in layer.parameters():
        p.requires_grad_(False)
    layer.offset.weight.requires_grad_(True)
    layer.offset.bias.requires_grad_(True)
    if sampling != "uniform":
        layer.weight.weight.requires_grad_(True)
        layer.weight.bias.requires_grad_(True)
    params = [p for p in layer.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=2e-3)
    train_set = make_fields(256, seed)
    shifts_train = torch.tensor([-4., -2., -1., 0., 1., 2., 4.])
    ones = torch.ones(1, 1, GRID, GRID)
    interior = (slice(None), slice(None), slice(7, GRID - 7), slice(7, GRID - 7))
    gradlog = []
    for step in range(steps):
        idx = torch.randint(0, len(train_set), (16,))
        f = train_set[idx]
        sx = shifts_train[torch.randint(0, len(shifts_train), (16,))]
        sy = shifts_train[torch.randint(0, len(shifts_train), (16,))]
        f_s = shift_field(f, sx, sy)
        v = ones.expand(16, -1, -1, -1)
        _, off0, w0 = layer.predict(f, f)
        _, off1, w1 = layer.predict(f, f_s)
        target = torch.stack((sx, sy), -1).view(16, 1, 2, 1, 1)  # feature cells (offsets are in cells)
        delta = off1 - off0
        loss_off = (delta[:, :, :, 7:GRID - 7, 7:GRID - 7] - target).abs().mean()
        sampled, _ = layer.sample(f_s, v, off1, w1)
        loss_rec = F.mse_loss(sampled[interior], f[interior])
        loss = loss_off + 0.1 * loss_rec
        opt.zero_grad()
        loss.backward()
        gradlog.append(float(layer.offset.weight.grad.norm()))
        opt.step()
    # evaluation on unseen fields and shifts
    evalset = make_fields(64, seed + 1000)
    res = {}
    cases = [(s, 0.) for s in (-4., -2., -1., 1., 2., 4.)] + [(0., s) for s in (-4., -2., -1., 1., 2., 4.)] + [(-115.12 / STRIDE, 0.)]
    with torch.no_grad():
        for sx_, sy_ in cases:
            sx = torch.full((64,), sx_)
            sy = torch.full((64,), sy_)
            f_s = shift_field(evalset, sx, sy)
            _, off0, _ = layer.predict(evalset, evalset)
            _, off1, w1 = layer.predict(evalset, f_s)
            d = (off1 - off0)[:, :, :, 7:GRID - 7, 7:GRID - 7] * STRIDE  # input px (offsets are in cells)
            tgt = torch.tensor([sx_, sy_]).view(1, 1, 2, 1, 1) * STRIDE
            epe = (d - tgt).pow(2).sum(2).sqrt()  # per point per pixel
            axis = 0 if sx_ != 0 else 1
            mean_d = d.mean((3, 4))[:, :, axis]  # (B,K): region-mean displacement per sampling point along the shifted axis
            sign_err = float((torch.sign(mean_d) != math.copysign(1, [sx_, sy_][axis])).float().mean())
            sampled, _ = layer.sample(f_s, ones.expand(64, -1, -1, -1), off1, w1)
            cos_rec = float(F.cosine_similarity(sampled[interior].flatten(1), evalset[interior].flatten(1)).mean())
            cos_base = float(F.cosine_similarity(f_s[interior].flatten(1), evalset[interior].flatten(1)).mean())
            wf = w1[:, :, 7:GRID - 7, 7:GRID - 7].clamp_min(1e-12)
            ent = float(-(wf * wf.log()).sum(1).mean())
            wpos = (wf[:, :, None] * (off1[:, :, :, 7:GRID - 7, 7:GRID - 7] - off0[:, :, :, 7:GRID - 7, 7:GRID - 7] ) * STRIDE).sum(1)
            wpos_err = float((wpos - tgt.view(1, 2, 1, 1)).pow(2).sum(1).sqrt().mean())
            res[f"s=({sx_ * STRIDE:+.0f},{sy_ * STRIDE:+.0f})px"] = dict(
                in_range=bool(max(abs(sx_), abs(sy_)) * STRIDE <= 64), shift_px=[sx_ * STRIDE, sy_ * STRIDE],
                epe_median_px=float(epe.median()), epe_mean_px=float(epe.mean()), success_epe_le_4px=float((epe <= 4).float().mean()),
                direction_error_rate=sign_err, weighted_position_epe_px=wpos_err, feature_recovery_cos=cos_rec,
                no_correction_cos=cos_base, sampling_entropy=ent, sampling_max_weight=float(wf.max(1).values.mean()),
                effective_points=float(torch.exp(-(wf * wf.log()).sum(1)).mean()),
                boundary_occupancy=float((off1.abs() >= .95 * layer.limit).float().mean()))
    in_range = [v for k, v in res.items() if v["in_range"]]
    return dict(act=act, sampling=sampling, steps=steps, per_case=res,
                in_range_summary=dict(
                    epe_median_px=float(torch.tensor([v["epe_median_px"] for v in in_range]).median()),
                    success_epe_le_4px_mean=float(torch.tensor([v["success_epe_le_4px"] for v in in_range]).mean()),
                    direction_error_rate_mean=float(torch.tensor([v["direction_error_rate"] for v in in_range]).mean()),
                    feature_recovery_cos_mean=float(torch.tensor([v["feature_recovery_cos"] for v in in_range]).mean()),
                    effective_points_mean=float(torch.tensor([v["effective_points"] for v in in_range]).mean()),
                    boundary_occupancy_mean=float(torch.tensor([v["boundary_occupancy"] for v in in_range]).mean())),
                grad_norm=dict(first=gradlog[0], median=float(torch.tensor(gradlog).median()), last=gradlog[-1]),
                criteria=dict(epe_median_le_2px=None, success_ge_95pct=None, note="prereg thresholds from docs/MMD_RPSB_Final60_next_round.md"))


def unit_checks() -> dict:
    """Initial RGB-parent equivalence + forward/backward for every variant (CPU)."""
    torch.manual_seed(0)
    report = {}
    combos = [(g, o, s) for g in ("sigmoid", "fixed", "none", "floor") for o in ("tanh", "softsign") for s in ("softmax", "uniform", "temp")]
    for g, o, s in combos:
        layer = EffectiveScaleFusionV2(32, 32, 16, 80, gate=g, offset_act=o, sampling=s)
        f_rgb, f_ir = torch.randn(2, 32, 16, 16), torch.randn(2, 32, 16, 16)
        valid = torch.ones(2, 1, 16, 16)
        y = layer(f_rgb, f_ir, valid)
        zero_equiv = float((y - f_rgb).abs().max())
        with torch.no_grad():
            layer.proj.weight.normal_(0, .1)
        y = layer(f_rgb, f_ir, valid)
        y.sum().backward()
        report[f"{g}/{o}/{s}"] = dict(init_max_abs_diff_to_rgb=zero_equiv, finite=bool(torch.isfinite(y).all()),
                                      grad_proj=float(layer.proj.weight.grad.norm()),
                                      offset_bound_ok=bool(layer.offsets_of(torch.full((2, 8, 16, 16), 1e4), 2, 16, 16).abs().max() <= layer.limit + 1e-6))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(2)
    t0 = time.time()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out = dict(schema="mmd-rpsb-v2-mech-v1", activation_numerics=activation_numerics(), unit_checks=unit_checks(), recovery=[])
    unit_ok = all(v["init_max_abs_diff_to_rgb"] == 0.0 and v["finite"] and v["offset_bound_ok"] and v["grad_proj"] > 0 for v in out["unit_checks"].values())
    out["unit_checks_all_pass"] = unit_ok
    if not unit_ok:
        a.out.write_text(json.dumps(out, indent=1))
        raise RuntimeError("variant unit checks failed")
    for act, sampling in (("tanh", "softmax"), ("softsign", "softmax"), ("tanh", "uniform"), ("tanh", "temp"), ("softsign", "uniform")):
        for seed in range(a.seeds):
            r = run_combo(act, sampling, a.steps, 100 + seed)
            r["seed"] = 100 + seed
            out["recovery"].append(r)
            print(json.dumps(dict(act=act, sampling=sampling, seed=seed, **r["in_range_summary"])), flush=True)
    out["seconds"] = time.time() - t0
    a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
