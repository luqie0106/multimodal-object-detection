"""P0-C: EMA-window arithmetic + weight-space / BN-buffer / Adam-state / same-batch-loss diagnostics (CPU, read-only, no forward pass).

Run on tx with the fusion env (torch CPU):
  nice -n 10 ionice -c3 env OMP_NUM_THREADS=2 /home/luqie/miniconda3/envs/fusion/bin/python -B p0c_ema_weights.py \
      --root /home/luqie/projects/mmd --out /tmp/align_p0c/out/p0c_ema_weights.json

Questions answered
  1. DEIM ModelEMA ramp d(x)=decay*(1-exp(-x/warmups)) (decay .99995, warmups 2000, start 0). A FRESH EMA with 1000 updates has
     d(1000)=.3935 -> weight on the mother weights ~0, effective window ~1.6 steps (~= the raw weights); the 60-epoch mother EMA has
     d~=.99995 -> window ~20000 updates (~28.6 epochs).
  2. How far is C0's final EMA from the mother EMA, compared with how far the mother's own RAW weights are from the mother EMA?
  3. BN running statistics (93 BatchNorm layers in STA/encoder, batch 2): C0 EMA vs mother EMA vs mother raw.
  4. Adam second-moment scale of the mother (end of 42000 updates) vs C0 (700 updates, fresh Adam).
  5. Per-iteration training loss of C0 on the SAME batches the mother saw at abs epochs 92/93 (first-batch digests are identical).
"""
import argparse
import json
import math
import time
from pathlib import Path


def ema_window(updates, decay=0.99995, warmups=2000):
    d = [decay * (1 - math.exp(-x / warmups)) for x in range(1, updates + 1)]
    # weight of the raw model after update k in the final EMA: (1-d_k) * prod_{j>k} d_j ; weight of the initial weights: prod d_j
    logs = [math.log(x) for x in d]
    tail = [0.0] * (updates + 1)
    for k in range(updates - 1, -1, -1):
        tail[k] = tail[k + 1] + logs[k]          # sum of log d_j for j>k (1-indexed => index k..)
    w = [(1 - d[k]) * math.exp(tail[k + 1]) for k in range(updates)]   # weight on raw model after update k+1
    init = math.exp(sum(logs))
    s = sum(w)
    eff_n = 1.0 / sum(x * x for x in w) if s > 0 else float("nan")
    mean_age = sum(w[k] * (updates - 1 - k) for k in range(updates)) / s
    return {"updates": updates, "decay_final": d[-1], "weight_on_initial_weights": init,
            "weight_on_last_1": w[-1], "weight_on_last_5": sum(w[-5:]), "weight_on_last_50": sum(w[-50:]),
            "mean_age_updates": mean_age, "effective_n_updates": eff_n, "naive_window_1_over_1md": 1 / (1 - d[-1]), "sum_w_plus_init": s + init}


def main(a):
    import torch
    t0 = time.time()
    root = a.root
    ops = root / "runs/ops"
    out = {"schema": "mmd-p0c-ema-weights-v1", "scope": "CPU weight/optimizer/log diagnostics; no forward pass; read-only"}
    out["ema_window"] = {"C0_1000_updates": ema_window(1000), "mother_42000_updates": ema_window(42000),
                         "C0_700_updates(last.pt)": ema_window(700)}
    print("ema window done", flush=True)

    def sd_of(p, key):
        st = torch.load(p, map_location="cpu", weights_only=False)
        return st if key is None else st[key]

    def groups(name):
        if ".running_" in name or name.endswith("num_batches_tracked"):
            return "BN_buffers"
        for g in ("detector.backbone.dinov3", "detector.backbone.sta", "detector.backbone.convs", "detector.backbone.norms",
                  "detector.encoder", "detector.decoder"):
            if name.startswith(g):
                return g
        return "other"

    def dist(x, y, ref=None):
        """relative L2 distance per group over float tensors; ref (default y) is the denominator."""
        ref = ref if ref is not None else y
        acc = {}
        for k, v in x.items():
            if not v.is_floating_point() or k not in y or not (torch.isfinite(v).all() and torch.isfinite(y[k]).all()):
                continue  # decoder.anchors holds +-inf at invalid positions: skipped (first run produced NaN for the decoder group)
            g = groups(k)
            a_ = acc.setdefault(g, [0.0, 0.0, 0.0])
            a_[0] += float((v.double() - y[k].double()).pow(2).sum())
            a_[1] += float(ref[k].double().pow(2).sum())
            a_[2] += v.numel()
        return {g: {"rel_l2": math.sqrt(s / max(r, 1e-30)), "abs_l2": math.sqrt(s), "numel": int(n)} for g, (s, r, n) in acc.items()}

    mother_ema = sd_of(ops / "rpsb-train-20261208/rgb-60/final-ema.pth", None)["ema"]["module"]
    c0_ema = sd_of(ops / "rpsb-v2-20261208/C0/train/final-ema.pth", None)["ema"]["module"]
    out["dist_C0ema1000_vs_motherEMA"] = dist(c0_ema, mother_ema)
    print("dist1 done", flush=True)

    mlast = sd_of(ops / "rpsb-train-20261208/rgb-60/last.pt", None)
    out["mother_last_keys"] = list(mlast.keys())
    mother_raw = mlast["model"]
    out["mother_ema_updates_in_last"] = int(mlast["ema"]["updates"])
    out["dist_motherRAW_vs_motherEMA"] = dist(mother_raw, mother_ema)
    out["dist_motherLastEMA_vs_finalEMA(sanity,should be 0)"] = dist(mlast["ema"]["module"], mother_ema)
    mopt = mlast["optimizer"]

    clast = sd_of(ops / "rpsb-v2-20261208/C0/train/last.pt", None)
    c_raw700, c_ema700 = clast["model"], clast["ema"]["module"]
    out["C0_last_keys"], out["C0_last_run_iter"], out["C0_last_ema_updates"] = list(clast.keys()), int(clast["run_iter"]), int(clast["ema"]["updates"])
    out["dist_C0raw700_vs_motherEMA"] = dist(c_raw700, mother_ema)
    out["dist_C0raw700_vs_motherRAW"] = dist(c_raw700, mother_raw)
    out["dist_C0ema700_vs_C0raw700"] = dist(c_ema700, c_raw700, ref=mother_ema)
    out["dist_C0ema700_vs_motherEMA"] = dist(c_ema700, mother_ema)
    out["dist_C0ema1000_vs_C0ema700"] = dist(c0_ema, c_ema700, ref=mother_ema)
    copt = clast["optimizer"]
    print("dist2 done", flush=True)

    # ---- BN running statistics ----------------------------------------------------------------------------------------
    def bn_rel(x, y):
        rows = []
        for k, v in x.items():
            if k.endswith("running_mean") and k in y:
                base = k[: -len("running_mean")]
                vv, yv = x[base + "running_var"].double(), y[base + "running_var"].double()
                m_scale = yv.sqrt().mean()
                rows.append({"layer": base[:-1], "mean_shift_over_std": float((v.double() - y[k].double()).abs().mean() / m_scale),
                             "var_rel_change": float(((vv - yv).abs() / yv.clamp_min(1e-12)).mean())})
        n = len(rows)
        return {"n_layers": n, "median_mean_shift_over_std": float(sorted(r["mean_shift_over_std"] for r in rows)[n // 2]),
                "mean_mean_shift_over_std": sum(r["mean_shift_over_std"] for r in rows) / n,
                "median_var_rel_change": float(sorted(r["var_rel_change"] for r in rows)[n // 2]),
                "mean_var_rel_change": sum(r["var_rel_change"] for r in rows) / n,
                "worst3_by_var_rel_change": sorted(rows, key=lambda r: -r["var_rel_change"])[:3]}
    out["bn"] = {"C0ema1000_vs_motherEMA": bn_rel(c0_ema, mother_ema), "motherRAW_vs_motherEMA": bn_rel(mother_raw, mother_ema),
                 "C0raw700_vs_motherEMA": bn_rel(c_raw700, mother_ema), "C0ema700_vs_motherEMA": bn_rel(c_ema700, mother_ema)}
    print("bn done", flush=True)

    # ---- Adam second-moment scale -------------------------------------------------------------------------------------
    def adam_stats(opt):
        res = []
        for gi, g in enumerate(opt["param_groups"]):
            vs, ms, steps, n = [], [], [], 0
            for pid in g["params"]:
                s = opt["state"].get(pid)
                if not s:
                    continue
                v = s["exp_avg_sq"].float().flatten()
                m = s["exp_avg"].float().flatten()
                n += v.numel()
                step = float(s["step"])
                steps.append(step)
                # bias-corrected second moment as used by AdamW (beta2 = .999) and bias-corrected m/sqrt(v) ratio
                bc2 = 1 - 0.999 ** step
                bc1 = 1 - 0.9 ** step
                vh = (v / bc2).sqrt()
                ratio = ((m / bc1).abs() / (vh + 1e-8))
                idx = torch.arange(0, v.numel(), max(1, v.numel() // 200000))
                vs.append(vh[idx]); ms.append(ratio[idx])
            if vs:
                vcat, rcat = torch.cat(vs), torch.cat(ms)
                res.append({"group": gi, "lr": g["lr"], "weight_decay": g.get("weight_decay"), "betas": g.get("betas"), "n_state_elems": n,
                            "step_min_max": [min(steps), max(steps)], "median_sqrt_v_hat": float(vcat.median()),
                            "median_abs_mhat_over_sqrtvhat": float(rcat.median()), "p90_abs_mhat_over_sqrtvhat": float(__import__("numpy").percentile(rcat.numpy(), 90))})
            else:
                res.append({"group": gi, "lr": g["lr"], "n_state_elems": 0})
        return res
    out["adam_mother_end"] = adam_stats(mopt)
    out["adam_C0_at_700_fresh"] = adam_stats(copt)
    print("adam done", flush=True)

    # ---- same-batch training loss (mother at abs epochs 92/93 vs C0) -----------------------------------------------------
    def read(p):
        return [json.loads(l) for l in open(p)]
    mu = read(ops / "rpsb-train-20261208/rgb-60/updates.jsonl")
    cu = read(ops / "rpsb-v2-20261208/C0/train/updates.jsonl")
    mo = {r["it"]: r for r in mu}
    rows = []
    for blk in range(0, 14):
        lo, hi = blk * 100, min((blk + 1) * 100, len(cu))
        if lo >= hi:
            break
        # C0 it -> (epoch e, batch i): e=it//700 ; mother it = (92 - 40 + e)*700 + i
        cl, ml, cg, mg = [], [], [], []
        for r in cu[lo:hi]:
            e, i = r["e"], r["i"]
            m = mo.get((92 - 40 + e) * 700 + i)
            if m is None:
                continue
            cl.append(r["loss"]); ml.append(m["loss"]); cg.append(r["gn"]); mg.append(m["gn"])
        rows.append({"c0_updates": [lo, hi], "C0_loss": sum(cl) / len(cl), "mother_loss_same_batches": sum(ml) / len(ml),
                     "C0_gn": sum(cg) / len(cg), "mother_gn_same_batches": sum(mg) / len(mg), "n": len(cl)})
    mid = {r["it"]: r for r in mu}
    last_epoch_losses = [mid[it]["loss"] for it in range(41300, 42000)]
    out["same_batch_loss_by_100_updates"] = rows
    out["mother_last_epoch_mean_loss(abs99,different batches)"] = sum(last_epoch_losses) / len(last_epoch_losses)
    out["mother_abs92_93_mean_loss"] = sum(mid[it]["loss"] for it in range(36400, 37800)) / 1400
    out["C0_mean_loss_1000"] = sum(r["loss"] for r in cu) / len(cu)
    out["mother_same_1000_updates_loss"] = sum(mo[(52 * 700 + r["i"]) if r["e"] == 0 else (53 * 700 + r["i"])]["loss"] for r in cu) / len(cu)
    out["seconds"] = time.time() - t0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print("DONE", f"{out['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    main(ap.parse_args())
