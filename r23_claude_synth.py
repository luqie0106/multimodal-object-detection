"""R23 Claude: synthetic-to-real transfer probe for an image-aware EDGE refiner (CPU, feasibility only).

Train on Train1400 only: GT-perturbed boxes (frozen jitter model in r23_claude_feat.py), target = outward-signed relative edge correction.
Evaluate frozen on H600 real V10 final boxes (no H600 labels are used for fitting -> no H600 selection bias beyond the V10 recipe itself).
Models (frozen before any number was read):  M = edge id + size/aspect/class only;  I+M = M + 3-modality boundary profiles;
Ishuf+M = I+M with profiles permuted within (size band, edge) in BOTH train and test (capacity/marginal control).
No Test1000, no detector inference, no CUDA, no pretrained weights.
Run: python r23_claude_synth.py synth --output runs/val/mmd-r23-claude/synth
"""
import argparse, json, time
import multiprocessing as mp
from pathlib import Path
import numpy as np
import r23_claude_oracle as O
import r23_claude_probe as P
import r23_claude_feat as Fz
import r22_claude_research as Q
import e05_competition_eval as E
from e06_inference_eval import PRIMARY
from postproc_eval import submit
from threadpoolctl import threadpool_limits

WORKERS, J = 10, 10
KS = (1.0, .5, .25)
SIGN = np.array([-1, -1, 1, 1.0])


def r2(y, p):
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def rows_of(feat, meta):
    """(n,4,78),(n,3) -> edge rows (4n, 1+78+3) ordered box-major."""
    n = len(feat)
    edge = np.tile(np.arange(4), n)[:, None].astype(np.float32)
    return np.concatenate([edge, feat.reshape(n * 4, -1), np.repeat(meta, 4, axis=0)], 1)


def shuffled(X, rng):
    Z = X.copy(); side = np.exp(Z[:, -3]); band = np.where(side < 32, 0, np.where(side < 96, 1, 2)); e = Z[:, 0].astype(int)
    for b in range(3):
        for k in range(4):
            ix = np.where((band == b) & (e == k))[0]
            Z[ix, 1:79] = X[rng.permutation(ix), 1:79]
    return Z


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("phase", choices=["synth"]); ap.add_argument("--output", required=True); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--logb", default="", help="v2: 'lo,hi' range of the per-box Laplace scale (relative), e.g. 0.015,0.2; sets R23_LOGB for the workers")
    a = ap.parse_args()
    if a.logb:
        import os
        lo, hi = (float(x) for x in a.logb.split(","))
        os.environ["R23_LOGB"] = f"{np.log(lo)},{np.log(hi)}"
        Fz.LOG_B = (float(np.log(lo)), float(np.log(hi)))
    out = Path(a.output); assert not (out / "synth.json").exists(), "refuse to overwrite"
    out.mkdir(parents=True, exist_ok=True)
    Q.LIMIT = a.limit; t0 = time.monotonic()
    D = Q.load_all(); O.prep_gt()
    stems, dims = D["stems"], D["dims"]
    names, ws, thr = Q.build(Q.V10_SPEC)
    banks = [Q.get_bank(n, t) for n, t in zip(names, thr)]
    T = {s: O.fuse_track([b[s] for b in banks], .75, ws, float(PRIMARY)) for s in stems}
    base = {s: submit(O.emit(T[s]["xyxy"], T[s]["score"], T[s]["label"]), 0) for s in stems}
    sha = O.blob_sha(base); off = E.score_competition(D["truth"], base)["mAP50-95"]
    print("V10 replay", sha, off, flush=True)
    if not a.limit:
        assert sha == O.FROZEN_V10_SHA and abs(off - O.FROZEN_V10_MAP) < 5e-8
    O.attach_gt(T)
    # --- Train1400 stems (manifest) and isolation check ------------------------------------------------
    train_lines = Path(".e02-split/multimodal_train_70.txt").read_text(encoding="utf-8-sig").split()
    train_stems = [Path(l.strip()).stem for l in train_lines if l.strip()]
    assert len(train_stems) == 1400 and not (set(train_stems) & set(D["stems"])) and len(set(train_stems)) == 1400
    if a.limit:
        train_stems = train_stems[:a.limit * 3]
    jobs = []
    for i, s in enumerate(train_stems):
        gt = [b for b in E.read_labels(Path("datasets/Train2000/labels") / f"{s}.txt")[0]]
        arr = np.array([[b.category, *[min(max(v, 0.0), 1.0) for v in b.xyxy]] for b in gt]).reshape(-1, 5)
        jobs.append((s, arr, 20261203 + i, J))
    final = {s: P.final_index(T[s]) for s in stems}
    rjobs = [(s, T[s]["xyxy"][final[s]] * np.array([*dims[s], *dims[s]]), T[s]["label"][final[s]]) for s in stems]
    t1 = time.monotonic()
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        syn = [r for r in pool.map(Fz.synth_stem, jobs, chunksize=4) if r is not None]
        real = pool.map(Fz.real_stem, rjobs, chunksize=4)
    print(f"features: synth {sum(len(r[0]) for r in syn)} boxes from {len(syn)} Train1400 images; real {sum(0 if r is None else len(r[0]) for r in real)} boxes; {time.monotonic()-t1:.0f}s", flush=True)
    Fs = np.concatenate([r[0] for r in syn]); Cs = np.concatenate([r[1] for r in syn]); Ms = np.concatenate([r[2] for r in syn])
    img_of = np.concatenate([np.full(len(r[0]), k) for k, r in enumerate(syn)])
    Xs = rows_of(Fs, Ms); Ys = Cs.reshape(-1)
    nz = [r for r in real if r is not None]
    Fr = np.concatenate([r[0] for r in nz]); Mr = np.concatenate([r[1] for r in nz])
    Xr = rows_of(Fr, Mr)
    # real targets on matched final boxes
    Yr = np.full(len(Fr) * 4, np.nan); b0 = 0; boxmap = []
    for s in stems:
        idx = final[s]
        if not len(idx):
            continue
        t = T[s]; W, H = dims[s]; px = t["xyxy"][idx] * np.array([W, H, W, H]); wh = np.stack([px[:, 2] - px[:, 0], px[:, 3] - px[:, 1]] * 2, 1)
        gt = t["gx"][t["g"][idx]] * np.array([W, H, W, H]) if len(t["gx"]) else np.zeros_like(px)
        matched = (t["q"][idx] >= .5) & (t["g"][idx] >= 0)
        c = np.clip(SIGN * (gt - px) / np.maximum(wh, 1e-6), -.5, .5); c[~matched] = np.nan
        Yr[b0 * 4:(b0 + len(idx)) * 4] = c.reshape(-1); boxmap += [(s, j) for j in range(len(idx))]; b0 += len(idx)
    assert b0 == len(Fr)
    ev = np.isfinite(Yr)
    side_r = np.exp(Xr[:, -3]); band_r = np.where(side_r < 32, 0, np.where(side_r < 96, 1, 2))
    res = {"limit": a.limit, "v10_sha256": sha, "jitter": {"J_per_gt": J, "log_b_range": [float(Fz.LOG_B[0]), float(Fz.LOG_B[1])], "clip": Fz.CLIP_J, "law": "Laplace per edge"},
           "n_train_images": len(syn), "n_synth_boxes": int(len(Fs)), "n_real_final_boxes": int(len(Fr)), "n_real_matched_edge_rows": int(ev.sum()),
           "distribution": {"synthetic_abs_corr_median": float(np.median(np.abs(Ys))), "real_abs_corr_median_matched": float(np.median(np.abs(Yr[ev]))),
                            "synthetic_abs_corr_p90": float(np.quantile(np.abs(Ys), .9)), "real_abs_corr_p90_matched": float(np.quantile(np.abs(Yr[ev]), .9)),
                            "real_mean_signed_corr_matched": float(Yr[ev].mean())},
           "variants": {}}
    print("distribution", res["distribution"], flush=True)
    rng = np.random.default_rng(9)
    from sklearn.ensemble import HistGradientBoostingRegressor
    cols = {"M": np.r_[0, np.arange(79, 82)], "I+M": np.arange(82)}
    trn_img = img_of[np.repeat(np.arange(len(Fs)), 4)]
    hold = trn_img % 5 == 0
    base_map = O.score_table(base)["mAP"]; res["base_mAP"] = base_map
    store = {"base": base}
    for name in ("M", "I+M", "Ishuf+M"):
        if name == "Ishuf+M":
            Xtr, Xte = shuffled(Xs, rng), shuffled(Xr, rng); cc = cols["I+M"]
        else:
            Xtr, Xte, cc = Xs, Xr, cols[name]
        t2 = time.monotonic()
        with threadpool_limits(WORKERS):
            m = HistGradientBoostingRegressor(max_iter=400, learning_rate=.06, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=1.0, early_stopping=True,
                                              validation_fraction=.1, n_iter_no_change=25, random_state=7, categorical_features=[0] if 0 in cc else None)
            m.fit(Xtr[~hold][:, cc], np.clip(Ys[~hold], -.5, .5))
            ps_hold = m.predict(Xtr[hold][:, cc]); pr = m.predict(Xte[:, cc])
        rec = {"R2_synth_heldout_images": r2(Ys[hold], ps_hold), "R2_real_H600_matched": r2(np.clip(Yr[ev], -.5, .5), pr[ev]),
               "R2_real_by_band": {nm: r2(np.clip(Yr[ev & (band_r == b)], -.5, .5), pr[ev & (band_r == b)]) for b, nm in enumerate(("small", "medium", "large"))},
               "corr_pred_vs_real": float(np.corrcoef(pr[ev], Yr[ev])[0, 1]), "seconds_fit": time.monotonic() - t2, "n_iter": int(m.n_iter_)}
        yb = pr.reshape(-1, 4)
        for k in KS:
            pred = {}; b0 = 0
            for s in stems:
                idx = final[s]; t = T[s]
                if not len(idx):
                    pred[s] = []; continue
                xy = t["xyxy"][idx].copy(); w = xy[:, 2] - xy[:, 0]; h = xy[:, 3] - xy[:, 1]; c = yb[b0:b0 + len(idx)] * k; b0 += len(idx)
                xy[:, 0] -= c[:, 0] * w; xy[:, 1] -= c[:, 1] * h; xy[:, 2] += c[:, 2] * w; xy[:, 3] += c[:, 3] * h
                xy = np.clip(xy, 0, 1); bad = (xy[:, 2] - xy[:, 0] < 1e-4) | (xy[:, 3] - xy[:, 1] < 1e-4); xy[bad] = t["xyxy"][idx][bad]
                pred[s] = O.emit(xy, t["score"][idx], t["label"][idx])
            pred = {s: submit(r, 0) for s, r in pred.items()}
            sc = O.score_table(pred); tag = f"k{k:g}"
            rec[tag] = {"mAP": sc["mAP"], "d_pp": 100 * (sc["mAP"] - base_map), "by_iou": sc["by_iou"], "band_mAP": sc["band_mAP"]}
            store[f"{name}_{tag}"] = pred
            print(f"{name:8s} {tag:6s} R2synth {rec['R2_synth_heldout_images']:+.3f} R2real {rec['R2_real_H600_matched']:+.3f} mAP {100*sc['mAP']:.3f} "
                  f"(d {100*(sc['mAP']-base_map):+.3f}) AP75 {100*sc['by_iou'][5]:.2f} AP90 {100*sc['by_iou'][8]:.2f} AP95 {100*sc['by_iou'][9]:.2f} "
                  f"bands {[round(100*x, 2) for x in sc['band_mAP']]}", flush=True)
        res["variants"][name] = rec
        (out / "synth_partial.json").write_text(json.dumps(res, indent=1) + "\n")
    # --- scene bootstrap, same blocks/seed as R22 ---------------------------------------------------
    from r4b_evaluate import rank_diagnostics, scene_resamples
    from r9_validate_cpu import weighted_metrics
    scene = json.loads(Q.SCENES.read_bytes())["scene_groups"]; blocks = {}
    for i, s in enumerate(stems):
        blocks.setdefault(scene[s], []).append(i)
    rs = [np.ones(len(stems), int), *scene_resamples(list(blocks.values()), len(stems), 200)]
    tab = {}
    for nm in ("base", "M_k1", "I+M_k1", "Ishuf+M_k1", "M_k0.5", "I+M_k0.5", "Ishuf+M_k0.5", "I+M_k0.25"):
        rank, counts, _ = rank_diagnostics(D["truth"], {s: store[nm][s] for s in stems}, dims); tab[nm] = weighted_metrics(rank, counts, rs)
    res["bootstrap"] = {}
    for x, y in (("M_k1", "base"), ("I+M_k1", "base"), ("I+M_k1", "M_k1"), ("I+M_k1", "Ishuf+M_k1"), ("I+M_k0.5", "base"), ("Ishuf+M_k0.5", "base"), ("I+M_k0.5", "Ishuf+M_k0.5"), ("I+M_k0.25", "base")):
        dd = 100 * (tab[x] - tab[y]); lo, hi = np.quantile(dd[1:, 0], [.025, .975])
        res["bootstrap"][f"{x} - {y}"] = {"point_pp": dd[0].tolist(), "ci95_mAP_pp": [float(lo), float(hi)], "positive_fraction": float((dd[1:, 0] > 0).mean())}
        print(f"{x} - {y}: {dd[0,0]:+.3f} [{lo:+.3f},{hi:+.3f}] pos={res['bootstrap'][f'{x} - {y}']['positive_fraction']:.2f}", flush=True)
    res["seconds"] = time.monotonic() - t0
    (out / "synth.json").write_text(json.dumps(res, indent=1) + "\n")
    print("done", f"{res['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
