"""R23 Claude: extension of the Oracle ladder (H600, CPU only; no Test1000, no detector inference).

Adds (all frozen before any number was read):
  A5_shrink_L : every fused box with a GT (best same-class IoU >= .5) moves a fraction L of its edge error towards the GT (GT-using, partial oracle).
                This is the decision-relevant curve: mAP gain per fraction of edge error a refiner would have to remove.
  A2_random_member / A2b_top_score_member : NO-GT controls that replace each fused box by one raw member box (random / highest weighted score).
  A6_bias_oof : NO-GT geometry-only correction; median relative edge error per predicted-size band estimated on four scene folds, applied to the fifth.
  B4_rank_group_permute : GT-using ranking oracle that only permutes scores INSIDE each GT's group of boxes (best IoU gets the best score),
                          so the FP/background ordering and the score multiset are untouched.
Run: python r23_claude_oracle_ext.py ext --output runs/val/mmd-r23-claude/oracle-ext
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import r23_claude_oracle as O
import r22_claude_research as Q
import e05_competition_eval as E
from e06_inference_eval import PRIMARY
from postproc_eval import submit

LAMBDAS = (.1, .2, .3, .5)
BANDS = ((0, 32), (32, 96), (96, 1e9))


def band_of(side):
    return 0 if side < 32 else 1 if side < 96 else 2


def pred_sides(T, dims):
    out = {}
    for s, t in T.items():
        W, H = dims[s]
        w = (t["xyxy"][:, 2] - t["xyxy"][:, 0]) * W; h = (t["xyxy"][:, 3] - t["xyxy"][:, 1]) * H
        out[s] = (w, h, np.sqrt(np.maximum(w * h, 0)))
    return out


def bias_table(T, folds, stems, dims, ps):
    """median relative signed edge error of matched boxes (q>=.5) per (fold, band, edge); relative to the predicted w (x edges) / h (y edges)."""
    rec = []
    for i, s in enumerate(stems):
        t = T[s]; hit = (t["q"] >= .5) & (t["g"] >= 0)
        if not hit.any():
            continue
        w, h, side = ps[s]
        gx = t["gx"][t["g"][hit]]; px = t["xyxy"][hit]
        rel = (px - gx) / np.stack([t["xyxy"][hit][:, 2] - t["xyxy"][hit][:, 0], t["xyxy"][hit][:, 3] - t["xyxy"][hit][:, 1]] * 2, 1)
        for r, sd in zip(rel, side[hit]):
            rec.append((folds[i], band_of(sd), *r))
    rec = np.array(rec)
    tab = {}
    for f in range(5):
        for b in range(3):
            tr = rec[(rec[:, 0] != f) & (rec[:, 1] == b)]
            tab[(f, b)] = np.median(tr[:, 2:], axis=0) if len(tr) else np.zeros(4)
    full = {b: np.median(rec[rec[:, 1] == b][:, 2:], axis=0).tolist() for b in range(3)}
    return tab, full, {b: int((rec[:, 1] == b).sum()) for b in range(3)}


def variant_ext(T, kind, lam=None, seed=20261203, dims=None, folds=None, stems=None, tab=None, ps=None):
    rng = np.random.default_rng(seed)
    out = {}
    fold_of = dict(zip(stems, folds)) if stems is not None else None
    for s, t in T.items():
        xy, sc, lb = t["xyxy"].copy(), t["score"].copy(), t["label"].copy()
        q, g = t["q"], t["g"]
        hit = (q >= .5) & (g >= 0)
        if kind == "A5_shrink":
            xy[hit] += lam * (t["gx"][g[hit]] - xy[hit])
        elif kind == "A2_random_member":
            for f in range(len(sc)):
                m = t["members"][f]
                xy[f] = m[rng.integers(len(m)), 4:8]
        elif kind == "A2b_top_score_member":
            for f in range(len(sc)):
                xy[f] = t["members"][f][0, 4:8]
        elif kind == "A6_bias_oof":
            W, H = dims[s]; w, h, side = ps[s]
            wh = np.stack([xy[:, 2] - xy[:, 0], xy[:, 3] - xy[:, 1]] * 2, 1)
            bnd = np.array([band_of(v) for v in side])
            corr = np.array([tab[(fold_of[s], b)] for b in bnd]).reshape(-1, 4)
            xy = np.clip(xy - corr * wh, 0, 1)
        elif kind == "B4_rank_group_permute":
            for k in np.unique(g[hit]):
                idx = np.where(hit & (g == k))[0]
                if len(idx) > 1:
                    order = idx[np.argsort(-q[idx], kind="stable")]
                    sc[order] = np.sort(sc[idx])[::-1]
        else:
            raise KeyError(kind)
        out[s] = O.emit(xy, sc, lb)
    return {s: submit(r, 0) for s, r in out.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("phase", choices=["ext"]); ap.add_argument("--output", required=True); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.output); assert not (out / "oracle_ext.json").exists(), "refuse to overwrite"
    out.mkdir(parents=True, exist_ok=True)
    Q.LIMIT = a.limit; t0 = time.monotonic()
    D = Q.load_all(); O.prep_gt()
    names, ws, thr = Q.build(Q.V10_SPEC)
    banks = [Q.get_bank(n, t) for n, t in zip(names, thr)]
    T = {s: O.fuse_track([b[s] for b in banks], .75, ws, float(PRIMARY)) for s in D["stems"]}
    base = {s: submit(O.emit(T[s]["xyxy"], T[s]["score"], T[s]["label"]), 0) for s in D["stems"]}
    sha = O.blob_sha(base); off = E.score_competition(D["truth"], base)["mAP50-95"]
    print("V10 replay", sha, off, flush=True)
    if not a.limit:
        assert sha == O.FROZEN_V10_SHA and abs(off - O.FROZEN_V10_MAP) < 5e-8
    O.attach_gt(T)
    stems = D["stems"]
    fold_of, _ = Q.scene_folds()
    ps = pred_sides(T, D["dims"])
    tab, full_bias, nb = bias_table(T, fold_of, stems, D["dims"], ps)
    res = {"limit": a.limit, "v10_sha256": sha, "variants": {"base": O.score_table(base)}, "bias_full_median_rel(x1,y1,x2,y2)": full_bias,
           "bias_n_matched": nb, "fold_seed": 20261201, "member_count_matched": {}}
    mc = np.array([len(T[s]["members"][f]) for s in stems for f in np.where((T[s]["q"] >= .5) & (T[s]["g"] >= 0))[0]])
    res["member_count_matched"] = {"mean": float(mc.mean()), "frac_ge2": float((mc >= 2).mean()), "frac_ge4": float((mc >= 4).mean())}
    kw = dict(dims=D["dims"], folds=fold_of, stems=stems, tab=tab, ps=ps)
    jobs = [(f"A5_shrink_{int(100*l)}", "A5_shrink", l) for l in LAMBDAS] + [("A2_random_member", "A2_random_member", None),
            ("A2b_top_score_member", "A2b_top_score_member", None), ("A6_bias_oof", "A6_bias_oof", None), ("B4_rank_group_permute", "B4_rank_group_permute", None)]
    base_map = res["variants"]["base"]["mAP"]
    for name, kind, lam in jobs:
        r = O.score_table(variant_ext(T, kind, lam, **kw)); res["variants"][name] = r
        print(f"{name:26s} mAP {100*r['mAP']:.3f} (d {100*(r['mAP']-base_map):+.3f}) AP75 {100*r['by_iou'][5]:.2f} AP90 {100*r['by_iou'][8]:.2f} "
              f"AP95 {100*r['by_iou'][9]:.2f} bands {[round(100*x, 2) for x in r['band_mAP']]}", flush=True)
    res["seconds"] = time.monotonic() - t0
    (out / "oracle_ext.json").write_text(json.dumps(res, indent=1) + "\n")
    print("done", f"{res['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
