"""R23 Claude: how much of the residual edge error is SHARED across independent detector families? (H600, CPU, no detector inference.)

For each GT, each family contributes the box it would actually output (highest-score same-class box with IoU>=.5 whose best same-class GT is this GT);
YOLO = coordinate mean of the per-stream picks (>=6 of 12 streams). Only GTs seen by all five families (R, D, F, W, Y) are used.
Error = outward-signed (pred - GT)/GT dimension along the edge normal.  A large cross-family error correlation means the residual is shared
(annotation convention/noise or common visual ambiguity) and cannot be removed by a refiner that sees the same evidence.
Run: python r23_claude_noise.py noise --output runs/val/mmd-r23-claude/noise
"""
import argparse, json, time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
import r22_claude_research as Q
from r9_cpu.util import iou_matrix

SIGN = np.array([-1, -1, 1, 1.0])
FAM = ("R", "D", "F", "W", "Y")


def picks(rows, gx, gc):
    out = np.full((len(gx), 4), np.nan)
    if not rows or not len(gx):
        return out
    bx = np.array([b.xyxy for b in rows]); bc = np.array([b.category for b in rows]); bs = np.array([b.confidence for b in rows])
    m = iou_matrix(gx, bx) * (gc[:, None] == bc[None, :])
    own = m.argmax(0)
    for g in range(len(gx)):
        ok = np.where((m[g] >= .5) & (own == g))[0]
        if len(ok):
            out[g] = bx[ok[np.argmax(bs[ok])]]
    return out


def summarize(E, label):
    """E: (n, 5 families, 4 edges) outward-signed relative errors."""
    E = np.clip(E, -.25, .25)
    n = len(E)
    if n < 30:
        return {"n": int(n)}
    pooled = E.transpose(0, 2, 1).reshape(-1, 5)                       # samples = (gt, edge)
    C = np.corrcoef(pooled.T); off = C[~np.eye(5, dtype=bool)]
    S = spearmanr(pooled).correlation; so = S[~np.eye(5, dtype=bool)]
    var = pooled.var(0); mean_err = pooled.mean(1)
    cov = np.cov(pooled.T); shared = cov[~np.eye(5, dtype=bool)].mean() / var.mean()
    return {"n_gt": int(n), "mean_pairwise_pearson": float(off.mean()), "min_pairwise_pearson": float(off.min()), "max_pairwise_pearson": float(off.max()),
            "mean_pairwise_spearman": float(so.mean()), "shared_variance_fraction": float(shared),
            "rms_rel_err_per_family": dict(zip(FAM, np.sqrt((pooled ** 2).mean(0)).round(5).tolist())),
            "rms_rel_err_family_mean": float(np.sqrt((mean_err ** 2).mean())),
            "rms_if_independent": float(np.sqrt(var.mean() / 5)), "rms_if_fully_shared": float(np.sqrt(var.mean())),
            "mean_signed_rel_err_per_family": dict(zip(FAM, pooled.mean(0).round(5).tolist())),
            "mean_signed_rel_err_per_edge_family_mean": E.mean(axis=(0, 1)).round(5).tolist(), "label": label}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("phase", choices=["noise"]); ap.add_argument("--output", required=True); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.output); assert not (out / "noise.json").exists(), "refuse to overwrite"
    out.mkdir(parents=True, exist_ok=True)
    Q.LIMIT = a.limit; t0 = time.monotonic()
    D = Q.load_all()
    banks = {k: Q.get_bank(k, .7) for k in "RDFW"}
    ybanks = [Q.get_bank(n, None) for n in D["yolo"]]
    errs, bands, seen = [], [], 0
    for s in D["stems"]:
        gts = D["truth"][s]
        if not gts:
            continue
        W, H = D["dims"][s]
        gx = np.array([g.xyxy for g in gts]); gc = np.array([g.category for g in gts], int)
        P = {k: picks(banks[k][s], gx, gc) for k in "RDFW"}
        ys = np.stack([picks(b[s], gx, gc) for b in ybanks])             # (12, ngt, 4)
        cnt = np.isfinite(ys[..., 0]).sum(0)
        P["Y"] = np.where((cnt >= 6)[:, None], np.nanmean(np.where(np.isfinite(ys), ys, np.nan), axis=0), np.nan)
        seen += len(gts)
        ok = np.all([np.isfinite(P[k][:, 0]) for k in FAM], axis=0)
        dim = np.stack([gx[:, 2] - gx[:, 0], gx[:, 3] - gx[:, 1]] * 2, 1)
        for g in np.where(ok)[0]:
            errs.append(np.stack([SIGN * (P[k][g] - gx[g]) / dim[g] for k in FAM]))
            side = (dim[g, 0] * W * dim[g, 1] * H) ** .5
            bands.append(0 if side < 32 else 1 if side < 96 else 2)
    E = np.array(errs); B = np.array(bands)
    res = {"limit": a.limit, "n_gt_total": int(seen), "n_gt_all_five_families": int(len(E)), "families": FAM,
           "all": summarize(E, "all"), "by_band": {nm: summarize(E[B == b], nm) for b, nm in enumerate(("small<32", "medium32-96", "large>=96"))}}
    res["seconds"] = time.monotonic() - t0
    (out / "noise.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("n_gt_total", "n_gt_all_five_families")}), flush=True)
    for k in ("all",):
        print(k, json.dumps(res[k]), flush=True)
    for k, v in res["by_band"].items():
        print(k, json.dumps(v), flush=True)
    print("done", f"{res['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
