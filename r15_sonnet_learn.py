"""R15 Sonnet phase `learn`: localization-quality-aware weighting of WBF members, scene-disjoint 5-fold OOF.

Reads the V09 clusters saved by `r15_sonnet_research.py diag` (top-300 clusters per image with their members).
Never reads Test1000; CPU, one thread. Labels (GT) are used ONLY (a) as training targets of the fold-train images and
(b) by the explicitly named ORACLE controls and diagnostics. Hyper-parameters are frozen below, before any score.

Frozen design (written before the first full-H600 score):
  member model  : HistGradientBoostingRegressor (primary) / Ridge (simple control), target = IoU(member box, GT matched to the cluster)
  geometry      : sum(s_i * q_i^p * box_i) / sum(s_i * q_i^p), s_i = V09 score*weight; primary p = 4
  rank          : conf' = conf^(1-a) * q_cluster^a, primary a = 0.5; class + V09 conf otherwise unchanged
  controls      : V09 stored, V09 float64 recompute (numerical-noise floor), uniform member weights, random q (5 seeds)
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import pickle
import time

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

import r14_astra_research as research
import r15_sonnet_research as base_lib
from e05_competition_eval import Box, CLASSES, score_competition
from postproc_eval import submit
from r9_cpu.util import iou_matrix

KEYS = research.KEYS
BOOT_KEYS = ["mAP50-95", "mAP50", "AP75", "AP90", "AP95"]
P_PRIMARY, A_PRIMARY = 4, .5
HGB = dict(max_iter=200, learning_rate=.08, max_leaf_nodes=15, min_samples_leaf=200, l2_regularization=1.0,
           early_stopping=False, random_state=0)
RIDGE_ALPHA = 10.0
N_MODELS = 15            # 12 YOLO views, then RT(12), DEIM(13), RF(14)
HET = (12, 13, 14)
Q_LO = .05


# ------------------------------------------------------------------ flatten + features
def flatten(packed, stems, truth):
    """Contiguous member rows per cluster. Returns dict of flat arrays (+ GT-derived targets, flagged)."""
    mem_rows, cl_rows = [], []
    mem_cluster = []
    cid = 0
    meta = []
    for i, s in enumerate(stems):
        p = packed[s]
        n = len(p["label"])
        gl = np.array([b.category for b in truth[s]], int)
        gx = np.array([b.xyxy for b in truth[s]], float).reshape(-1, 4)
        if len(gl) and n:
            m = iou_matrix(p["box"], gx) * (p["label"][:, None] == gl[None, :])
            jbest, ibest = m.argmax(1), m.max(1)
        else:
            jbest, ibest = np.zeros(n, int), np.zeros(n)
        dens = np.log1p((p["conf"] > .05).sum())
        for ci in range(n):
            M = p["members"][ci]
            F = p["box"][ci]
            k = len(M)
            model, w, sc, coords = M[:, 3].astype(int), M[:, 2], M[:, 1] / M[:, 2], M[:, 4:]
            fw, fh = max(F[2] - F[0], 1e-9), max(F[3] - F[1], 1e-9)
            mf = iou_matrix(coords, F.reshape(1, 4))[:, 0]
            dev = (coords - F) / np.array([fw, fh, fw, fh])
            rank = np.argsort(np.argsort(-sc, kind="stable"), kind="stable")
            nyolo = int((model < 12).sum())
            nhet = int((model >= 12).sum())
            nmod = len(set(model.tolist()))
            larea, lasp = np.log(fw * fh), np.log(fw / fh)
            c_conf = p["conf"][ci]
            if ibest[ci] >= .3:
                tgt = iou_matrix(coords, gx[jbest[ci]:jbest[ci] + 1])[:, 0]
            else:
                tgt = np.full(k, np.nan)
            common = [int(p["label"][ci]), c_conf, k, nmod, nyolo, nhet, w.sum(), larea, lasp, dens]
            for r in range(k):
                mem_rows.append([model[r], *common[:1], sc[r], w[r], mf[r], *dev[r], *common[1:], rank[r],
                                 sc[r] / max(sc.max(), 1e-12)])
                mem_cluster.append(cid)
            het_sc = [max([sc[j] for j in range(k) if model[j] == h], default=0.0) for h in HET]
            cl_rows.append([int(p["label"][ci]), c_conf, k, nmod, nyolo, nhet, w.sum(), sc.max(), sc.mean(), *het_sc,
                            np.abs(dev).mean(), mf.min(), larea, lasp, dens])
            meta.append((i, ci, float(ibest[ci]), tgt))
            cid += 1
    mem_cluster = np.array(mem_cluster)
    starts = np.r_[0, np.flatnonzero(np.diff(mem_cluster)) + 1]
    img = np.array([m[0] for m in meta])
    return {
        "Xm": np.array(mem_rows, float), "Xc": np.array(cl_rows, float), "mem_cluster": mem_cluster, "starts": starts,
        "img": img, "ci": np.array([m[1] for m in meta]), "yc": np.array([m[2] for m in meta]),
        "ym": np.concatenate([m[3] for m in meta]),
        "coords": np.concatenate([packed[stems[m[0]]]["members"][m[1]][:, 4:] for m in meta]),
        "s": np.concatenate([packed[stems[m[0]]]["members"][m[1]][:, 1] for m in meta]),
        "model": np.concatenate([packed[stems[m[0]]]["members"][m[1]][:, 3] for m in meta]).astype(int),
    }


def one_hot_design(X, mu=None, sd=None):
    cat = np.concatenate([np.eye(N_MODELS)[X[:, 0].astype(int)], np.eye(12)[X[:, 1].astype(int)]], axis=1)
    num = X[:, 2:]
    if mu is None:
        mu, sd = num.mean(0), num.std(0) + 1e-9
    return np.concatenate([cat, (num - mu) / sd], axis=1), mu, sd


def fit_predict(kind, Xtr, ytr, Xte, cats=(0, 1)):
    """Returns predictions and a JSON-able description of the fit."""
    if kind == "hgb":
        m = HistGradientBoostingRegressor(categorical_features=list(cats), **HGB).fit(Xtr, ytr)
        return m.predict(Xte), m, {"n_iter": int(m.n_iter_)}
    A, mu, sd = one_hot_design(Xtr)
    m = Ridge(alpha=RIDGE_ALPHA).fit(A, ytr)
    return m.predict(one_hot_design(Xte, mu, sd)[0]), m, {"coef": m.coef_.tolist(), "intercept": float(m.intercept_)}


def oof_predict(kind, X, y, fold, folds, cats=(0, 1)):
    """y may contain NaN (unmatched clusters): excluded from fitting only. Test fold labels never enter."""
    pred = np.zeros(len(X))
    fits = {}
    for f in range(folds):
        te, tr = fold == f, (fold != f) & ~np.isnan(y)
        if not te.any():
            continue
        p, model, info = fit_predict(kind, X[tr], y[tr], X[te], cats)
        pred[te] = np.clip(p, 0, 1)
        fits[f] = (model, {"train_rows": int(tr.sum()), "test_rows": int(te.sum()), **info})
    return pred, fits


# ------------------------------------------------------------------ geometry / rank application
def reduce_sum(flat, d, starts):
    return np.add.reduceat(flat, starts, axis=0)


def weighted_geometry(F, g):
    w = (F["s"] * g)[:, None]
    return reduce_sum(w * F["coords"], None, F["starts"]) / reduce_sum(w, None, F["starts"])


def hard_geometry(F, q):
    order = np.lexsort((-q, F["mem_cluster"]))
    return F["coords"][order[F["starts"]]]


def rows_from(packed, stems, F, geo, conf):
    out = {s: [] for s in stems}
    for k, (i, ci) in enumerate(zip(F["img"], F["ci"])):
        s = stems[i]
        x1, y1, x2, y2 = geo[k]
        out[s].append(Box(int(packed[s]["label"][ci]), ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1), min(float(conf[k]), 1.0)))
    return {s: submit(b, 0) for s, b in out.items()}


def scene_blocks(stems):
    scene = json.loads(base_lib.SCENES.read_bytes())["scene_groups"]
    groups = defaultdict(list)
    for i, s in enumerate(stems):
        groups[scene[s]].append(i)
    return groups


# ------------------------------------------------------------------ diagnostics
def loss_decomposition(packed, stems, truth, F, seed=20261129):
    """Nested sets seen by each GT, restricted to what the saved clusters keep. Not additive, not single-cause."""
    rng = np.random.default_rng(seed)
    sets = ["members_top100_clusters", "members_top300_clusters", "mean_box_top300", "mean_box_top100",
            "random_member_per_cluster_top100(3 seeds avg)"]
    thr = (.5, .75, .9, .95)
    acc = {k: [] for k in sets}
    counts = {k: 0 for k in sets}
    for s in stems:
        p = packed[s]
        gl = np.array([b.category for b in truth[s]], int)
        gx = np.array([b.xyxy for b in truth[s]], float).reshape(-1, 4)
        n = len(p["label"])
        if not len(gl) or not n:
            continue
        def best(boxes, labels):
            if not len(boxes):
                return np.zeros(len(gl))
            return (iou_matrix(gx, np.asarray(boxes, float)) * (gl[:, None] == np.asarray(labels)[None, :])).max(1)
        def members(lim):
            b = np.concatenate([m[:, 4:] for m in p["members"][:lim]])
            l = np.concatenate([np.full(len(m), p["label"][i]) for i, m in enumerate(p["members"][:lim])])
            return b, l
        for name, lim in (("members_top100_clusters", 100), ("members_top300_clusters", 300)):
            b, l = members(lim)
            acc[name].append(best(b, l)); counts[name] += len(b)
        acc["mean_box_top300"].append(best(p["box"], p["label"])); counts["mean_box_top300"] += n
        acc["mean_box_top100"].append(best(p["box"][:100], p["label"][:100])); counts["mean_box_top100"] += min(n, 100)
        draws = []
        for _ in range(3):
            rb = np.array([m[rng.integers(len(m)), 4:] for m in p["members"][:100]])
            draws.append(best(rb, p["label"][:100]))
        acc[sets[4]].append(np.mean(draws, axis=0)); counts[sets[4]] += min(n, 100)
    out = {}
    for k, v in acc.items():
        v = np.concatenate(v)
        out[k] = {**{f"recall@{t}": float((v >= t).mean()) for t in thr}, "mean_best_iou": float(v.mean()),
                  "boxes_per_image": counts[k] / len(stems)}
    return out


def quality_stats(F, q, top):
    """Within matched top-100 clusters: how good is the member the predictor prefers?"""
    ym, mc, st = F["ym"], F["mem_cluster"], F["starts"]
    sel_pred = F["starts"][np.zeros(0, int)]
    rows = []
    order = np.lexsort((-q, mc))
    pred_pick = ym[order[st]]
    ends = np.r_[st[1:], len(mc)]
    rand_mean = np.add.reduceat(ym, st) / (ends - st)
    best_true = np.maximum.reduceat(np.nan_to_num(ym, nan=-1), st)
    ok = (~np.isnan(rand_mean)) & top & ((ends - st) >= 2)
    dq = q - np.repeat(np.add.reduceat(q, st) / (ends - st), ends - st)
    dy = ym - np.repeat(rand_mean, ends - st)
    good = np.repeat(ok, ends - st)
    return {"clusters_eval": int(ok.sum()), "mean_member_iou_random": float(rand_mean[ok].mean()),
            "mean_member_iou_pred_argmax": float(pred_pick[ok].mean()), "mean_member_iou_oracle_best": float(best_true[ok].mean()),
            "fused_box_iou": float(F["yc"][ok].mean()),
            "within_cluster_pearson": float(np.corrcoef(dq[good], dy[good])[0, 1])}


def ap95_attribution(truth):
    out = {}
    counts = defaultdict(int)
    for rows in truth.values():
        for b in rows:
            counts[CLASSES[b.category]] += 1
    out["gt_per_class_H600"] = dict(counts)
    root = base_lib.LARGE
    for tag in ("final", "best"):
        rep = json.loads((root / f"{tag}-score" / "report.json").read_text())
        for case in ("V09_add_candidate", "V09_replace_slot"):
            pc = rep["results"][case]["per_class_delta_v09_pp"]
            d95 = {c: pc[c]["AP95"] for c in CLASSES}
            total = sum(d95.values()) / 12
            rare = (d95["ball"] + d95["tricycle"]) / 12
            out[f"{tag}/{case}"] = {"AP95_delta_pp": total, "from_ball_tricycle_pp": rare,
                                    "from_other_10_classes_pp": total - rare, "per_class_AP95_delta_pp": d95}
    return out


# ------------------------------------------------------------------ main phase
def main_learn(args):
    out = Path(args.output)
    stage = "learn_limit" if args.limit else "learn"
    t0 = time.monotonic()
    d = research.load(members=False)
    stems = d["stems"][:args.limit] if args.limit else d["stems"]
    truth = {s: d["truth"][s] for s in stems}
    pkl = Path(args.clusters)
    packed = pickle.loads(pkl.read_bytes())
    packed = {s: packed[s] for s in stems}
    ledger_path = out / f"{stage}_ledger.json"
    assert not ledger_path.exists(), "fresh output required; preserve earlier ledger"
    (out / stage / "predictions").mkdir(parents=True, exist_ok=True)

    F = flatten(packed, stems, truth)
    print(f"flattened clusters={len(F['yc'])} members={len(F['Xm'])} in {time.monotonic()-t0:.0f}s", flush=True)
    fold_of_stem, fold_load = base_lib.folds_for(stems)
    folds = 5
    fold_img = np.array([fold_of_stem[s] for s in stems])
    fold_m = fold_img[F["img"]][F["mem_cluster"]]
    fold_c = fold_img[F["img"]]
    scene = json.loads(base_lib.SCENES.read_bytes())["scene_groups"]
    for f in range(folds):
        a = {scene[s] for s, k in fold_of_stem.items() if k == f}
        b = {scene[s] for s, k in fold_of_stem.items() if k != f}
        assert not a & b, "scene leaks across folds"
    base_lib.save_json(out / stage / "folds.json", {"fold_of_stem": fold_of_stem, "images_per_fold": fold_load,
                                                    "scenes_per_fold": {f: len({scene[s] for s, k in fold_of_stem.items() if k == f}) for f in range(folds)},
                                                    "scene_disjoint_asserted": True})

    stored_conf = np.array([packed[stems[i]]["conf"][c] for i, c in zip(F["img"], F["ci"])])
    stored_box = np.array([packed[stems[i]]["box"][c] for i, c in zip(F["img"], F["ci"])])

    cases, rows_by_case = {}, {}
    base_score = None

    def record(name, rows, note, kind="control"):
        nonlocal base_score
        sc = research.metrics(truth, rows)
        if name == "V09":
            base_score = sc
        e = base_lib.entry(base_score, sc)
        pf = {}
        for f in range(folds):
            sub = [s for s in stems if fold_of_stem[s] == f]
            if not sub:
                continue
            t = {s: truth[s] for s in sub}
            a, b = research.metrics(t, {s: rows[s] for s in sub}), research.metrics(t, {s: rows_by_case["V09"][s] for s in sub}) if "V09" in rows_by_case else None
            pf[f] = {"images": len(sub), "mAP50-95": a["mAP50-95"], "delta_v09_pp": 100 * (a["mAP50-95"] - b["mAP50-95"]) if b else 0.0}
        cases[name] = {**e, "kind": kind, "note": note, "per_fold": pf}
        rows_by_case[name] = rows
        research.cache(out / stage / "predictions" / f"{name}.json.gz", rows)
        print(f"{name:26s} " + " ".join(f"{k}={100*sc[k]:.3f}" for k in KEYS) + f"  d_mAP={e['delta_v09_pp']['mAP50-95']:+.3f}", flush=True)

    def geo_rows(g):
        return rows_from(packed, stems, F, g, stored_conf)

    # --- controls
    record("V09", rows_from(packed, stems, F, stored_box, stored_conf), "stored V09 geometry/conf (float32 WBF output)")
    if not args.limit:
        import r15_score
        assert max(abs(base_score[k] - r15_score.V09_METRICS[k]) for k in KEYS) <= 1e-12, "V09 not reproduced from pickle"
    record("V09_f64_recompute", geo_rows(weighted_geometry(F, np.ones(len(F["s"])))), "same weights in float64: numerical-noise floor")
    record("uniform_members", geo_rows(weighted_geometry(F, 1.0 / F["s"])), "every member weight 1 (ignores score and source weight); V09 conf")
    rng = np.random.default_rng(20261129)
    for seed in range(5):
        r = np.random.default_rng(seed).uniform(.3, 1, len(F["s"]))
        record(f"random_q_p4_seed{seed}", geo_rows(weighted_geometry(F, r ** P_PRIMARY)), "q ~ U(.3,1) independent of image content; p=4")
    ym = F["ym"]
    t = np.where(np.isnan(ym), 1.0, np.clip(ym, Q_LO, 1))
    record("ORACLE_w_p4", geo_rows(weighted_geometry(F, t ** P_PRIMARY)), "UPPER BOUND (GT): weights = true member IoU^4; unmatched clusters equal", "oracle")
    tm = np.where(np.isnan(ym), -1.0, ym)
    record("ORACLE_w_hard", geo_rows(hard_geometry(F, tm + 1e-9 * np.random.default_rng(0).random(len(tm)))),
           "UPPER BOUND (GT): pick the member with best true IoU in matched clusters", "oracle")

    # --- learned quality (OOF)
    fits_all, qstats = {}, {}
    q_hgb, fits_all["hgb"] = oof_predict("hgb", F["Xm"], ym, fold_m, folds)
    q_rid, fits_all["ridge"] = oof_predict("ridge", F["Xm"], ym, fold_m, folds)
    np.savez_compressed(out / stage / "oof_member_quality.npz", hgb=q_hgb, ridge=q_rid, mem_cluster=F["mem_cluster"], fold=fold_m)
    top = np.array([c < 100 for c in F["ci"]])
    for name, q in (("hgb", q_hgb), ("ridge", q_rid)):
        qstats[name] = quality_stats(F, q, top)
    for p in (2, 4, 8):
        record(f"hgb_p{p}", geo_rows(weighted_geometry(F, np.clip(q_hgb, Q_LO, 1) ** p)), "OOF HGB quality weights" + (" (PRIMARY, frozen)" if p == P_PRIMARY else " (sensitivity)"), "learned")
    record("hgb_hard", geo_rows(hard_geometry(F, q_hgb)), "OOF HGB, single member with highest predicted quality", "learned")
    record("ridge_p4", geo_rows(weighted_geometry(F, np.clip(q_rid, Q_LO, 1) ** P_PRIMARY)), "OOF Ridge quality weights, p=4 (simple control)", "learned")

    # --- learned rank (cluster level)
    yc = F["yc"].copy()
    qc, cfits = oof_predict("hgb", F["Xc"], yc, fold_c, folds, cats=(0,))
    fits_all["hgb_cluster_rank"] = cfits
    qcs = np.clip(qc, Q_LO, 1)
    for a in (.25, .5, 1.0):
        conf = stored_conf ** (1 - a) * qcs ** a
        record(f"rank_a{a}", rows_from(packed, stems, F, stored_box, conf), "OOF cluster IoU predictor; conf'=conf^(1-a)*q^a; V09 geometry" + (" (PRIMARY, frozen)" if a == A_PRIMARY else " (sensitivity)"), "learned")
    g4 = weighted_geometry(F, np.clip(q_hgb, Q_LO, 1) ** P_PRIMARY)
    record("combo_hgb_p4_rank_a0.5", rows_from(packed, stems, F, g4, stored_conf ** .5 * qcs ** .5), "geometry hgb_p4 + rank a=.5 (rank model trained against V09 box)", "learned")

    base_lib.save_json(out / stage / "fit_params.json", {
        "hgb": HGB, "ridge_alpha": RIDGE_ALPHA, "p_primary": P_PRIMARY, "a_primary": A_PRIMARY, "q_clip_low": Q_LO,
        "member_features": ["model_idx(cat)", "class(cat)", "raw_score", "weight", "iou_with_fused", "dev_x1", "dev_y1", "dev_x2", "dev_y2",
                            "cluster_conf", "n_members", "n_distinct_models", "n_yolo", "n_hetero", "sum_weights", "log_area", "log_aspect",
                            "log_image_density", "score_rank_in_cluster", "score_over_max"],
        "cluster_features": ["class(cat)", "cluster_conf", "n_members", "n_models", "n_yolo", "n_hetero", "sum_weights", "max_score", "mean_score",
                             "RT_score", "DEIM_score", "RF_score", "mean_abs_dev", "min_iou_with_fused", "log_area", "log_aspect", "log_density"],
        "target": "member: IoU(member, GT best-matched to the fused box, fused IoU>=.3 else excluded from fit); cluster: best same-class IoU of fused box (0 if none)",
        "fits": {k: {str(f): v[1] for f, v in d_.items()} for k, d_ in fits_all.items()},
        "ridge_feature_note": "design = one-hot(model 15) + one-hot(class 12) + standardized numeric (stats from train folds)"})
    with (out / stage / "fold_models.pkl").open("wb") as f:
        pickle.dump({k: {fo: v[0] for fo, v in d_.items()} for k, d_ in fits_all.items()}, f, protocol=4)

    # --- loss decomposition and AP95 attribution
    loss = loss_decomposition(packed, stems, truth, F)
    attrib = ap95_attribution(truth) if not args.limit else {}

    # --- statistics (scene-paired bootstrap, frozen list)
    stats = {}
    if not args.limit:
        from r4b_evaluate import rank_diagnostics, scene_resamples
        from r9_validate_cpu import weighted_metrics
        groups = scene_blocks(stems)
        samples = scene_resamples(list(groups.values()), len(stems), 300)
        largest = sorted(groups, key=lambda g: -len(groups[g]))[:8]
        omissions = []
        for g in largest:
            v = np.ones(len(stems), int); v[groups[g]] = 0; omissions.append(v)
        identity = np.ones(len(stems), int)
        listed = ["V09", "hgb_p4", "hgb_hard", "ridge_p4", "uniform_members", "rank_a0.5", "combo_hgb_p4_rank_a0.5"]
        tables = {}
        for name in listed:
            rank, counts, _ = rank_diagnostics(truth, rows_by_case[name], d["dims"])
            tables[name] = weighted_metrics(rank, counts, [identity, *samples, *omissions])
            assert max(abs(tables[name][0, i] - cases[name]["metrics"][k]) for i, k in enumerate(BOOT_KEYS if False else ["mAP50-95", "AP50", "AP75", "AP90", "AP95"])) < 1e-9, f"bootstrap identity {name}"
        names5 = ["mAP50-95", "AP50", "AP75", "AP90", "AP95"]
        for name in listed[1:]:
            delta = 100 * (tables[name] - tables["V09"])
            stats[name] = {
                "paired_scene_bootstrap": {k: {"point_delta_pp": float(delta[0, i]), "ci95_pp": np.quantile(delta[1:301, i], [.025, .975]).tolist(),
                                               "positive_fraction": float((delta[1:301, i] > 0).mean())} for i, k in enumerate(names5)},
                "largest_8_scene_omissions_mAP_delta_pp": {str(g): float(delta[301 + j, 0]) for j, g in enumerate(largest)}}
        stats["_meta"] = {"scenes": len(groups), "repeats": 300, "seed": 20261124,
                          "note": "conditional on frozen design; H600 historically reused; OOF removes fit leakage, not detector/recipe selection bias"}

    result = {"protocol": "mmd-r15-sonnet-learn-v1", "images": len(stems), "folds": folds, "images_per_fold": fold_load,
              "cases": cases, "quality_stats": qstats, "loss_decomposition": loss, "ap95_attribution": attrib, "statistics": stats,
              "clusters_pickle": str(pkl), "seconds": time.monotonic() - t0}
    base_lib.save_json(ledger_path, result)
    print("done", f"{time.monotonic()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("learn",))
    ap.add_argument("--output", default="runs/val/mmd-r15-sonnet")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--clusters", default="runs/val/mmd-r15-sonnet/v09_clusters_top300.pkl")
    args = ap.parse_args()
    assert str(args.output).replace("\\", "/").startswith("runs/val/mmd-r15-sonnet"), "Sonnet-only output"
    main_learn(args)
