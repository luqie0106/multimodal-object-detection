"""R23 Claude: CPU feasibility probe -- does REAL image evidence predict the residual edge error of V10 fused boxes
beyond what the candidate geometry alone predicts?  (H600, scene-5-fold OOF, feasibility only; NOT a production model.)

Design frozen before any number was read:
  target   : per matched final V10 box (best same-class IoU q>=.5) and per edge, outward-signed relative correction
             c = sign_e * (gt_edge - pred_edge) / box_dim_along_axis   (positive = GT edge lies further outside)
  models   : HistGradientBoosting on pooled edge samples (edge id is a feature); 5 scene folds (seed 20261201, same as R22)
             G      geometry only (cluster-member spread/offset, score, size, class, ...)
             Irgb / Iir / Idep : image boundary profiles of ONE modality (no geometry)
             Iall   : three modalities, no geometry
             G+Iall : geometry + image
             G+Ishuf: geometry + image profiles permuted among edges of the same (size band, edge id)  [capacity/marginal control]
  apply    : OOF correction k*c_hat (k=1 primary, k=.5 secondary) to ALL final top-100 boxes of the held-out fold, official-equivalent scorer
  box-level: quality head (target q) pairwise ordering inside GT groups vs the fused score
No Test1000, no detector inference, no CUDA, no weights.
Run: python r23_claude_probe.py probe --output runs/val/mmd-r23-claude/probe
"""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import cv2
cv2.setNumThreads(1)
import r23_claude_oracle as O
import r22_claude_research as Q
import e05_competition_eval as E
from e06_inference_eval import PRIMARY
from postproc_eval import submit
from threadpoolctl import threadpool_limits

DATA = Path("datasets/Train2000")
OFF_PX = np.arange(-10, 11, 2)                # outward positive, pixel scale
OFF_REL = np.linspace(-.10, .10, 11)          # fraction of the box dimension along the edge normal
MODS = ("visible", "infrared", "depth")
THREADS = 6
K_PRIMARY, K_SECOND = 1.0, .5


def read_gray(stem, mod):
    path = next((p for p in (DATA / mod / f"{stem}.png", DATA / mod / f"{stem}.jpg") if p.exists()), None)
    assert path is not None, (stem, mod)
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert im is not None, (path, mod)
    if mod == "depth" and im.dtype == np.uint16:
        return np.log1p(im.astype(np.float32)) * (255.0 / np.log1p(20000.0))
    if im.ndim == 3 and mod == "depth":
        im = im[..., 0]
    if im.ndim == 3:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return im.astype(np.float32)


def profile(img, ex, lo, hi, axis, sign, offs):
    """mean intensity along the edge normal. axis 0: edge is vertical (x=ex), band rows lo..hi; axis 1: edge horizontal."""
    H, W = img.shape
    lo, hi = int(max(lo, 0)), int(min(hi, (H if axis == 0 else W) - 1))
    if hi < lo:
        hi = lo
    idx = np.clip(np.rint(ex + sign * offs).astype(int), 0, (W if axis == 0 else H) - 1)
    step = max(1, (hi - lo + 1) // 24)
    sl = slice(lo, hi + 1, step)
    p = img[sl][:, idx].mean(0) if axis == 0 else img[idx][:, sl].mean(1)
    return p


def feat_from_profile(p):
    d = np.diff(p)
    s = np.abs(d).max() + 2.0
    return np.concatenate([d / s, [np.log1p(np.ptp(p)), p.mean() / 255.0, (p[len(p) // 2:].mean() - p[:len(p) // 2].mean()) / 255.0]])


def edge_images(img, xyxy_px):
    """features (n,4,2*13) for 4 edges (x1,y1,x2,y2), outward oriented, two scales."""
    n = len(xyxy_px)
    out = np.zeros((n, 4, 26), np.float32)
    for i, (x1, y1, x2, y2) in enumerate(xyxy_px):
        w, h = x2 - x1, y2 - y1
        bx = (y1 + .2 * h, y2 - .2 * h); by = (x1 + .2 * w, x2 - .2 * w)
        specs = ((x1, bx, 0, -1, w), (y1, by, 1, -1, h), (x2, bx, 0, 1, w), (y2, by, 1, 1, h))
        for e, (ex, band, ax, sg, dim) in enumerate(specs):
            a = feat_from_profile(profile(img, ex, band[0], band[1], ax, sg, OFF_PX.astype(float)))
            b = feat_from_profile(profile(img, ex, band[0], band[1], ax, sg, OFF_REL * max(dim, 4.0)))
            out[i, e, :13], out[i, e, 13:] = a, b
    return out


def final_index(t):
    """indices (into the fused arrays) of the boxes that survive submit(.,0), in output order."""
    boxes = O.emit(t["xyxy"], t["score"], t["label"])
    cut = np.float32(float(PRIMARY))
    keep = [i for i, b in enumerate(boxes) if b.confidence > cut and E.valid_box(b)]
    keep.sort(key=lambda i: -boxes[i].confidence)
    return np.array(keep[:100], int)


def build(T, stems, dims):
    """per final box: geometry/edge features, image edge features (3 modalities), targets."""
    rows = []
    for s in stems:
        t = T[s]
        W, H = dims[s]
        idx = final_index(t)
        if not len(idx):
            continue
        xy = t["xyxy"][idx]
        px = xy * np.array([W, H, W, H])
        imgs = {m: read_gray(s, m) for m in MODS}
        assert imgs["visible"].shape == (H, W), (s, imgs["visible"].shape, (H, W))
        img_feat = np.concatenate([edge_images(imgs[m], px) for m in MODS], axis=2)       # (n,4,78)
        wh = np.stack([px[:, 2] - px[:, 0], px[:, 3] - px[:, 1]] * 2, 1)                    # (n,4) dim along each edge's normal
        sign = np.array([-1, -1, 1, 1.0])
        gt = t["gx"][t["g"][idx]] * np.array([W, H, W, H]) if len(t["gx"]) else np.zeros_like(px)
        matched = (t["q"][idx] >= .5) & (t["g"][idx] >= 0)
        corr = sign * (gt - px) / np.maximum(wh, 1e-6)                                      # outward-signed relative correction
        corr = np.where(matched[:, None], corr, np.nan)
        for j, f in enumerate(idx):
            mem = t["members"][f]
            mx = mem[:, 4:8] * np.array([W, H, W, H])
            outpos = sign * mx                                                              # outward position per member edge
            cur = sign * px[j]
            dim = np.maximum(wh[j], 1e-6)
            spread = outpos.std(0) / dim
            top = (outpos[0] - cur) / dim                                                   # highest weighted-score member
            med = (np.median(outpos, 0) - cur) / dim
            mx_out, mn_out = (outpos.max(0) - cur) / dim, (outpos.min(0) - cur) / dim
            nmod = len(np.unique(mem[:, 3]))
            near_border = np.array([px[j, 0], px[j, 1], W - px[j, 2], H - px[j, 3]]) < 3
            for e in range(4):
                geo = [t["score"][f], len(mem), nmod, np.log(max(wh[j, 0] * wh[j, 1], 1.0)) * .5, np.log(max(wh[j, 0], 1) / max(wh[j, 1], 1)),
                       t["label"][f], e, spread[e], top[e], med[e], mx_out[e], mn_out[e], float(near_border[e]),
                       spread.mean(), np.abs(top).mean()]
                rows.append((s, j, f, e, matched[j], t["q"][f], t["g"][f], np.array(geo, np.float32), img_feat[j, e], corr[j, e],
                             0 if wh[j, 0] * wh[j, 1] < 1 else 1))
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("phase", choices=["probe"]); ap.add_argument("--output", required=True); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.output); assert not (out / "probe.json").exists(), "refuse to overwrite"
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
    t1 = time.monotonic(); R = build(T, stems, dims); print(f"features {len(R)} edge rows in {time.monotonic()-t1:.0f}s", flush=True)
    fold_of_img = dict(zip(stems, Q.scene_folds()[0]))
    S = np.array([r[0] for r in R]); BOX = np.array([r[1] for r in R]); FUS = np.array([r[2] for r in R]); EDGE = np.array([r[3] for r in R])
    M = np.array([r[4] for r in R]); QV = np.array([r[5] for r in R]); GV = np.array([r[6] for r in R])
    GEO = np.stack([r[7] for r in R]); IMG = np.stack([r[8] for r in R]); Y = np.array([r[9] for r in R]); BAND = np.array([r[10] for r in R])
    FOLD = np.array([fold_of_img[s] for s in S])
    # size band (pixel) per sample for shuffling and reporting
    side_px = np.exp(GEO[:, 3]); bandk = np.where(side_px < 32, 0, np.where(side_px < 96, 1, 2))
    rng = np.random.default_rng(20261203)
    shuf = IMG.copy()
    for b in range(3):
        for e in range(4):
            ix = np.where((bandk == b) & (EDGE == e))[0]
            shuf[ix] = IMG[rng.permutation(ix)]
    mod_slices = {"Irgb": slice(0, 26), "Iir": slice(26, 52), "Idep": slice(52, 78), "Iall": slice(0, 78)}
    sets = {"G": GEO, "Irgb": np.c_[EDGE, IMG[:, mod_slices["Irgb"]]], "Iir": np.c_[EDGE, IMG[:, mod_slices["Iir"]]], "Idep": np.c_[EDGE, IMG[:, mod_slices["Idep"]]],
            "Iall": np.c_[EDGE, IMG], "G+Iall": np.c_[GEO, IMG], "G+Ishuf": np.c_[GEO, shuf]}
    from sklearn.ensemble import HistGradientBoostingRegressor
    res = {"limit": a.limit, "v10_sha256": sha, "n_edge_rows": int(len(R)), "n_matched_edge_rows": int(M.sum()), "variants": {}, "versions": {}}
    import sklearn, numpy; res["versions"] = {"sklearn": sklearn.__version__, "numpy": numpy.__version__, "cv2": cv2.__version__}
    base_map = O.score_table(base)["mAP"]; res["base_mAP"] = base_map
    preds_store = {"base": base}
    cat = np.zeros(len(R), bool)
    for name, X in sets.items():
        t2 = time.monotonic()
        yhat = np.zeros(len(R))
        cat_idx = [5, 6] if name in ("G", "G+Iall", "G+Ishuf") else ([0] if X.shape[1] > 26 else [])
        for f in range(5):
            tr = (FOLD != f) & M & np.isfinite(Y); te = FOLD == f
            with threadpool_limits(THREADS):
                mdl = HistGradientBoostingRegressor(max_iter=250, learning_rate=.05, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=1.0,
                                                    early_stopping=True, validation_fraction=.1, n_iter_no_change=20, random_state=7,
                                                    categorical_features=cat_idx or None)
                mdl.fit(X[tr], np.clip(Y[tr], -.5, .5))
                yhat[te] = mdl.predict(X[te])
        ev = M & np.isfinite(Y)
        r2 = {}
        for b, nm in enumerate(("small<32", "medium32-96", "large>=96", "all")):
            mk = ev & ((bandk == b) if b < 3 else True)
            yy = np.clip(Y[mk], -.5, .5); r2[nm] = float(1 - ((yy - yhat[mk]) ** 2).sum() / ((yy - yy.mean()) ** 2).sum())
        rec = {"oof_R2_edge_correction": r2, "seconds_fit": time.monotonic() - t2}
        # apply to the whole final output of each held-out image
        for k in (K_PRIMARY, K_SECOND):
            by_box = {}
            for i in range(len(R)):
                by_box.setdefault((S[i], BOX[i]), np.zeros(4))[EDGE[i]] = yhat[i]
            pred = {}
            for s in stems:
                t = T[s]; idx = final_index(t)
                if not len(idx):
                    pred[s] = []; continue
                xy = t["xyxy"][idx].copy(); w = xy[:, 2] - xy[:, 0]; h = xy[:, 3] - xy[:, 1]
                c = np.stack([by_box[(s, j)] for j in range(len(idx))]) * k
                xy[:, 0] -= c[:, 0] * w; xy[:, 1] -= c[:, 1] * h; xy[:, 2] += c[:, 2] * w; xy[:, 3] += c[:, 3] * h
                xy = np.clip(xy, 0, 1)
                bad = (xy[:, 2] - xy[:, 0] < 1e-4) | (xy[:, 3] - xy[:, 1] < 1e-4)
                xy[bad] = t["xyxy"][idx][bad]
                pred[s] = O.emit(xy, t["score"][idx], t["label"][idx])
            pred = {s: submit(r, 0) for s, r in pred.items()}
            sc = O.score_table(pred)
            tag = f"k{k:g}"
            rec[tag] = {"mAP": sc["mAP"], "d_pp": 100 * (sc["mAP"] - base_map), "by_iou": sc["by_iou"], "band_mAP": sc["band_mAP"]}
            preds_store[f"{name}_{tag}"] = pred
            print(f"{name:8s} {tag:5s} R2all {r2['all']:+.3f} mAP {100*sc['mAP']:.3f} (d {100*(sc['mAP']-base_map):+.3f}) AP75 {100*sc['by_iou'][5]:.2f} "
                  f"AP90 {100*sc['by_iou'][8]:.2f} AP95 {100*sc['by_iou'][9]:.2f} bands {[round(100*x, 2) for x in sc['band_mAP']]}", flush=True)
        res["variants"][name] = rec
        (out / "probe_partial.json").write_text(json.dumps(res, indent=1) + "\n")
    # --- box-level quality head: pairwise ordering inside GT groups -------------------------------
    first = np.array([i for i in range(len(R)) if EDGE[i] == 0])          # one row per final box
    nrows = len(first)
    G_box = GEO[first][:, [0, 1, 2, 3, 4, 5, 13, 14]]
    img4 = IMG.reshape(-1, 4, 78) if len(R) % 4 == 0 and (EDGE[:4] == np.arange(4)).all() else None
    if img4 is not None:
        I_box = img4.mean(1)
        Ishuf_box = I_box[np.random.default_rng(5).permutation(nrows)]
        qv = QV[first]; fold_b = FOLD[first]; gv = GV[first]; sv = S[first]; scv = GEO[first][:, 0]
        qsets = {"G": G_box, "G+Iall": np.c_[G_box, I_box], "G+Ishuf": np.c_[G_box, Ishuf_box]}
        qh = {}
        from sklearn.ensemble import HistGradientBoostingRegressor as HGB
        for nm, X in qsets.items():
            y = np.zeros(nrows)
            for f in range(5):
                tr = fold_b != f; te = ~tr
                with threadpool_limits(THREADS):
                    m = HGB(max_iter=250, learning_rate=.05, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=1.0, early_stopping=True,
                            validation_fraction=.1, n_iter_no_change=20, random_state=7, categorical_features=[5]).fit(X[tr], qv[tr])
                    y[te] = m.predict(X[te])
            qh[nm] = y
        groups = {}
        for i in range(nrows):
            if qv[i] >= .5 and gv[i] >= 0:
                groups.setdefault((sv[i], int(gv[i])), []).append(i)
        def pair_acc(pred, margin):
            ok = tot = 0
            for ids in groups.values():
                for a_ in range(len(ids)):
                    for b_ in range(a_ + 1, len(ids)):
                        i, j = ids[a_], ids[b_]
                        if abs(qv[i] - qv[j]) > margin:
                            tot += 1; ok += int((pred[i] - pred[j]) * (qv[i] - qv[j]) > 0)
            return ok / max(tot, 1), tot
        res["quality_pairwise"] = {}
        for margin in (.02, .05):
            rr = {"fused_score": pair_acc(scv, margin)}
            for nm in qh:
                rr[nm] = pair_acc(qh[nm], margin)
            res["quality_pairwise"][f"margin{margin}"] = {k: {"acc": v[0], "pairs": v[1]} for k, v in rr.items()}
            print("pairwise ordering margin", margin, {k: (round(v[0], 4), v[1]) for k, v in rr.items()}, flush=True)
        res["quality_R2_all_final_boxes"] = {nm: float(1 - ((qv - qh[nm]) ** 2).sum() / ((qv - qv.mean()) ** 2).sum()) for nm in qh}
        res["quality_R2_score_only_baseline_note"] = "score itself is not an IoU predictor; compare R2 among G / G+I / G+Ishuf"
        print("quality R2", res["quality_R2_all_final_boxes"], flush=True)
    # --- scene bootstrap of the contrasts (200 resamples, same blocks/seed as R22) ----------------
    from r4b_evaluate import rank_diagnostics, scene_resamples
    from r9_validate_cpu import weighted_metrics
    import json as _j
    scene = _j.loads(Q.SCENES.read_bytes())["scene_groups"]
    blocks = {}
    for i, s in enumerate(stems):
        blocks.setdefault(scene[s], []).append(i)
    resamples = [np.ones(len(stems), int), *scene_resamples(list(blocks.values()), len(stems), 200)]
    tab = {}
    for nm in ("base", "G_k1", "Iall_k1", "G+Iall_k1", "G+Ishuf_k1", "G_k0.5", "G+Iall_k0.5"):
        if nm in preds_store:
            rank, counts, _ = rank_diagnostics(D["truth"], {s: preds_store[nm][s] for s in stems}, dims)
            tab[nm] = weighted_metrics(rank, counts, resamples)
    pairs = [("G_k1", "base"), ("Iall_k1", "base"), ("G+Iall_k1", "base"), ("G+Iall_k1", "G_k1"), ("G+Iall_k1", "G+Ishuf_k1"), ("G+Iall_k0.5", "base"), ("G+Iall_k0.5", "G_k0.5")]
    res["bootstrap"] = {}
    for x, y in pairs:
        if x in tab and y in tab:
            dd = 100 * (tab[x] - tab[y]); lo, hi = np.quantile(dd[1:, 0], [.025, .975])
            res["bootstrap"][f"{x} - {y}"] = {"point_pp": dd[0].tolist(), "ci95_mAP_pp": [float(lo), float(hi)], "positive_fraction": float((dd[1:, 0] > 0).mean())}
            print(f"{x} - {y}: {dd[0,0]:+.3f} [{lo:+.3f},{hi:+.3f}] pos={res['bootstrap'][f'{x} - {y}']['positive_fraction']:.2f}", flush=True)
    res["seconds"] = time.monotonic() - t0
    (out / "probe.json").write_text(json.dumps(res, indent=1) + "\n")
    print("done", f"{res['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
