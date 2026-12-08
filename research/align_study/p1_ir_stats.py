"""P1-IR: H600 diagnostic statistics on IR complementarity (CPU only, read-only).

Run on tx (numpy only; no torch, no GPU, no Test1000):
  nice -n 10 ionice -c3 /home/luqie/miniconda3/envs/fusion/bin/python -B p1_ir_stats.py \
      --evidence ~/projects/mmd/runs/research/mmd-round8-box/lineage-02/evidence \
      --out /tmp/align_p1ir/out/p1_ir_stats.json

Input: the sealed Round8 box-lineage arrays (aligned_gt.npz + objects.jsonl.gz, 4028 H600 GT, GT-wise
best same-class IoU per bank and GT-best-box residuals dx/GTw, dy/GTh, log(w/GTw), log(h/GTh), IoU>=.5 only).

Banks used (all Train1400-trained, H600 held out, except Full):
  Final, Final_zero, Final_prev  : DEIMv2-L RGB+IR side-path, 1280, Final100 EMA; real IR / IR zeroed / previous image IR
  Best,  Best_zero,  Best_prev   : same, Best79 checkpoint
  R7, R7Best                     : DEIMv2-L RGB+IR side-path, 1024 (Final / Best)
  X                              : DEIMv2-X RGB-only 1024 (R28)
  V16_input                      : per-GT max over the 19 RGB-pool sources (oracle max, not a detector)
H600 is DIAGNOSTIC ONLY: no parameter is selected here.  GT-wise max IoU may reuse a box: NOT one-to-one recall/AP.
"""
import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np

COMP = ["dx/GTw", "dy/GTh", "log(w/GTw)", "log(h/GTh)"]
THR = [0.5, 0.75, 0.9, 0.95]
SEED = 20261208
NBOOT = 2000


def pearson(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10:
        return float("nan"), int(m.sum())
    a, b = a[m], b[m]
    if a.std() == 0 or b.std() == 0:
        return float("nan"), int(m.sum())
    return float(np.corrcoef(a, b)[0, 1]), int(m.sum())


def boot_scene(scene_idx, n_scene, stat_fn, rng, nboot=NBOOT):
    """Scene-cluster bootstrap of stat_fn(weights per GT) where weights = scene multiplicity."""
    out = np.empty(nboot)
    for i in range(nboot):
        w_s = np.bincount(rng.integers(0, n_scene, n_scene), minlength=n_scene).astype(float)
        out[i] = stat_fn(w_s[scene_idx])
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def wcorr(a, b, w):
    m = np.isfinite(a) & np.isfinite(b) & (w > 0)
    a, b, w = a[m], b[m], w[m]
    if w.sum() < 10:
        return np.nan
    ma, mb = np.average(a, weights=w), np.average(b, weights=w)
    c = np.average((a - ma) * (b - mb), weights=w)
    va, vb = np.average((a - ma) ** 2, weights=w), np.average((b - mb) ** 2, weights=w)
    return c / np.sqrt(va * vb) if va > 0 and vb > 0 else np.nan


def main(a):
    t0 = time.time()
    ev = Path(a.evidence)
    z = np.load(ev / "aligned_gt.npz", allow_pickle=False)
    objs = [json.loads(l) for l in gzip.open(ev / "objects.jsonl.gz", "rt")]
    n = len(objs)
    assert n == 4028 and all(o["stem"] == s and o["j"] == j for o, s, j in zip(objs, z["stems"], z["gt_index"]))
    cls = np.array([o["gt"][0] for o in objs])
    size = np.array([o["size"] for o in objs])
    sslice = np.array([o["scene_slice"] for o in objs])
    scenes = sorted({o["scene"] for o in objs})
    sidx = np.array([scenes.index(o["scene"]) for o in objs])
    S = len(scenes)
    rng = np.random.default_rng(SEED)
    q = lambda k: z["q__" + k].astype(float)
    res = lambda k: z["residual__" + k].astype(float)
    out = {"meta": {"n_gt": n, "n_scene": S, "seed": SEED, "nboot": NBOOT,
                    "size_counts": {k: int((size == k).sum()) for k in sorted(set(size))},
                    "slice_counts": {k: int((sslice == k).sum()) for k in sorted(set(sslice))},
                    "evidence_dir": str(ev), "h600_use": "diagnostic only; no parameter selection"}}

    # ---- 1. unique high-IoU coverage vs the RGB pool (V16_input), real vs IR-zero / IR-prev control --------
    pool = q("V16_input")
    out["pool_coverage_V16_input"] = {str(t): int((pool >= t).sum()) for t in THR}
    uniq = {}
    for par in ["Final", "Best", "R7", "R7Best"]:
        for ctrl in ["", "_zero", "_prev"]:
            k = par + ctrl
            if k not in z.files and ("q__" + k) not in z.files:
                continue
            qk = q(k)
            row = {}
            for t in THR:
                u = ((qk >= t) & (pool < t)).astype(float)
                row[str(t)] = {"n_ge_t": int((qk >= t).sum()), "unique_vs_pool": int(u.sum())}
            uniq[k] = row
    # paired real - control unique-over-pool difference with scene bootstrap
    paired = {}
    for par in ["Final", "Best"]:
        for ctrl in ["_zero", "_prev"]:
            for t in THR:
                ur = ((q(par) >= t) & (pool < t)).astype(float)
                uc = ((q(par + ctrl) >= t) & (pool < t)).astype(float)
                f = lambda w, ur=ur, uc=uc: float(((ur - uc) * w).sum() / w.sum() * n)
                paired[f"{par}-vs{ctrl}@{t}"] = {
                    "real_unique": int(ur.sum()), "ctrl_unique": int(uc.sum()),
                    "diff": int(ur.sum() - uc.sum()), "diff_ci95_scene_boot": boot_scene(sidx, S, f, rng)}
    out["unique_vs_pool"] = uniq
    out["unique_vs_pool_paired_real_minus_ctrl"] = paired

    # ---- 2. IoU change caused by the IR input (same checkpoint, same weights) -------------------------------
    chg = {}
    for par in ["Final", "Best"]:
        for ctrl in ["_zero", "_prev"]:
            qr, qc = q(par), q(par + ctrl)
            d = qr - qc
            r, _ = pearson(qr, qc)
            row = {"pearson_q_real_vs_ctrl": r, "mean_d": float(d.mean()), "sd_d": float(d.std()),
                   "frac_abs_d_lt_0.01": float((np.abs(d) < .01).mean()),
                   "frac_d_gt_0.05": float((d > .05).mean()), "frac_d_lt_-0.05": float((d < -.05).mean())}
            for t in [0.75, 0.9]:
                row[f"cross_up_{t}"] = int(((qr >= t) & (qc < t)).sum())
                row[f"cross_down_{t}"] = int(((qr < t) & (qc >= t)).sum())
            chg[par + ctrl] = row
    out["iou_change_by_ir_input"] = chg

    # ---- 3. localisation residual: does the IR change pull the box towards GT? -----------------------------
    # GT residual = 0.  res_real = res_ctrl + d.  An independent corrective signal => corr(d, res_ctrl) < 0 and
    # |res_real| < |res_ctrl|.  Pure noise / shift => corr ~ 0 and |res| not smaller.
    loc = {}
    for par in ["Final", "Best"]:
        for ctrl in ["_zero", "_prev"]:
            rr, rc = res(par), res(par + ctrl)
            m = np.isfinite(rr).all(1) & np.isfinite(rc).all(1)
            d = rr - rc
            row = {"n_both_iou_ge_.5": int(m.sum()), "comp": {}}
            for c, name in enumerate(COMP):
                r_rc, _ = pearson(rr[m, c], rc[m, c])
                r_d_rc, _ = pearson(d[m, c], rc[m, c])
                row["comp"][name] = {
                    "pearson_real_vs_ctrl": r_rc, "corr_d_vs_ctrl_res": r_d_rc,
                    "rms_real": float(np.sqrt((rr[m, c] ** 2).mean())),
                    "rms_ctrl": float(np.sqrt((rc[m, c] ** 2).mean())),
                    "rms_d": float(np.sqrt((d[m, c] ** 2).mean()))}
            ae_r, ae_c = np.abs(rr[m]).mean(1), np.abs(rc[m]).mean(1)
            idx = np.where(m)[0]
            w_f = lambda w, idx=idx, ae_r=ae_r, ae_c=ae_c: float(((ae_r - ae_c) * w[idx]).sum() / w[idx].sum())
            row["mean_abs_res_real"] = float(ae_r.mean())
            row["mean_abs_res_ctrl"] = float(ae_c.mean())
            row["mean_abs_res_real_minus_ctrl"] = float((ae_r - ae_c).mean())
            row["ci95_scene_boot"] = boot_scene(sidx, S, w_f, rng)
            row["frac_real_closer_to_GT"] = float((ae_r < ae_c).mean())
            loc[par + ctrl] = row
    out["loc_residual_ir_control"] = loc

    # ---- 4. shared residual across parents (common mother / common label noise) -----------------------------
    pairs = [("Final", "Final_zero"), ("Final", "X"), ("Final_zero", "X"), ("Final", "R7"), ("Final", "Best"),
             ("Final", "Full"), ("Final_zero", "Full"), ("X", "Full"), ("Best", "X"), ("Best_zero", "X")]
    shared = {}
    for A, B in pairs:
        rA, rB = res(A), res(B)
        row = {"pooled": {}, "by_size": {}}
        for c, name in enumerate(COMP):
            row["pooled"][name] = dict(zip(["r", "n"], pearson(rA[:, c], rB[:, c])))
        row["pooled_mean_r"] = float(np.nanmean([row["pooled"][c]["r"] for c in COMP]))
        for sz in sorted(set(size)):
            msz = size == sz
            rs = [pearson(rA[msz, c], rB[msz, c])[0] for c in range(4)]
            row["by_size"][sz] = float(np.nanmean(rs))
        # CI of the mean-of-4 pooled r via scene bootstrap
        def f(w, rA=rA, rB=rB):
            return float(np.nanmean([wcorr(rA[:, c], rB[:, c], w) for c in range(4)]))
        row["pooled_mean_r_ci95_scene_boot"] = boot_scene(sidx, S, f, rng, nboot=500)
        shared[f"{A}__{B}"] = row
    out["shared_residual"] = shared
    # implied independent-error share: if err_i = c + e_i with equal variance, corr = var_c / var_total.
    # RMS of the 2-parent average relative to a single parent, observed vs the independent/shared bounds.
    avg = {}
    for A, B in [("Final", "X"), ("Final_zero", "X"), ("Final", "Final_zero")]:
        rA, rB = res(A), res(B)
        m = np.isfinite(rA).all(1) & np.isfinite(rB).all(1)
        rms1 = float(np.sqrt(((rA[m] ** 2).mean() + (rB[m] ** 2).mean()) / 2))
        rms_avg = float(np.sqrt((((rA[m] + rB[m]) / 2) ** 2).mean()))
        avg[f"{A}+{B}"] = {"n": int(m.sum()), "rms_single_mean": rms1, "rms_avg2": rms_avg,
                           "rms_if_independent": rms1 / np.sqrt(2), "rms_if_fully_shared": rms1}
    out["avg2_rms"] = avg

    # ---- 5. RGB-failure cases: how often does the IR-aware parent reach high IoU where RGB fails ---------------
    # "RGB fails" defined two ways: (a) the 19-path RGB pool max IoU < t_fail; (b) the single RGB-only X parent < t_fail.
    fail = {}
    for rgb_name, rgb in [("V16_input(19-path RGB pool max)", pool), ("X(RGB-only 1024)", q("X"))]:
        for tf in [0.5, 0.75]:
            fm = rgb < tf
            row = {"n_fail": int(fm.sum())}
            for par in ["Final", "Final_zero", "Final_prev", "Best", "Best_zero", "Best_prev"]:
                qp = q(par)
                row[par] = {str(t): int((qp[fm] >= t).sum()) for t in [0.5, 0.75, 0.9]}
            fail[f"{rgb_name}<{tf}"] = row
    out["rgb_failure_cases"] = fail

    # ---- 6. stratified (size / class / slice): unique-vs-pool & real-minus-zero at .75/.9 --------------------
    def strat(mask):
        row = {"n": int(mask.sum()), "pool_ge_.9": int((pool[mask] >= .9).sum()),
               "pool_lt_.5": int((pool[mask] < .5).sum())}
        for par in ["Final", "Best"]:
            for t in [0.75, 0.9]:
                ur = int(((q(par)[mask] >= t) & (pool[mask] < t)).sum())
                uz = int(((q(par + "_zero")[mask] >= t) & (pool[mask] < t)).sum())
                up = int(((q(par + "_prev")[mask] >= t) & (pool[mask] < t)).sum())
                row[f"{par}@{t}"] = {"unique_real": ur, "unique_zero": uz, "unique_prev": up}
            rr, rc = res(par)[mask], res(par + "_zero")[mask]
            mm = np.isfinite(rr).all(1) & np.isfinite(rc).all(1)
            row[f"{par}_mean_abs_res_real_minus_zero"] = (
                float((np.abs(rr[mm]).mean(1) - np.abs(rc[mm]).mean(1)).mean()) if mm.sum() > 10 else None)
            row[f"{par}_corr_real_zero_mean4"] = (
                float(np.nanmean([pearson(rr[mm, c], rc[mm, c])[0] for c in range(4)])) if mm.sum() > 10 else None)
        return row
    out["strata"] = {"size": {s: strat(size == s) for s in sorted(set(size))},
                     "class": {str(c): strat(cls == c) for c in sorted(set(cls))},
                     "scene_slice": {s: strat(sslice == s) for s in sorted(set(sslice))}}

    out["seconds"] = round(time.time() - t0, 2)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print("written", a.out, "seconds", out["seconds"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    main(ap.parse_args())
