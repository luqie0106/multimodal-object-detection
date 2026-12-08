"""R16 Sonnet: beyond-WBF fusion architecture study on the frozen H600 pool (CPU, one thread, no CUDA, no Test1000).

Phases (each writes a new file under runs/val/mmd-r16-sonnet/, refuses to overwrite):
  repro  - V09 from the cached R15 cluster pickle, scored with the frozen scorer, must match frozen metrics
  assoc  - label-aware association audit of the V09 WBF clusters (merge / split / same-source multi-vote)

Usage (repo root):  nice -n 10 python r16_sonnet_research.py <phase>
"""
import argparse
import json
import os
from pathlib import Path
import pickle
import time

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np

import r14_astra_research as research
import r15_score
import r15_sonnet_research as lib
from r9_cpu.util import iou_matrix

OUT = Path("runs/val/mmd-r16-sonnet")
CLUSTERS = Path("runs/val/mmd-r15-sonnet/v09_clusters_top300.pkl")
KEYS = research.KEYS


def save(name, value):
    path = OUT / name
    assert not path.exists(), f"refuse to overwrite {path}"
    lib.save_json(path, value)


def load_packed():
    d = research.load(members=False)
    return d, pickle.loads(CLUSTERS.read_bytes())


def packed_rows(packed, stems, k=100):
    return {s: lib.submit([lib.Box(int(l), ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]), min(float(c), 1.0))
                            for l, c, b in zip(packed[s]["label"], packed[s]["conf"], packed[s]["box"])], 0) for s in stems}


def phase_repro():
    d, packed = load_packed()
    rows = packed_rows(packed, d["stems"])
    sc = research.metrics(d["truth"], rows)
    diff = max(abs(sc[k] - r15_score.V09_METRICS[k]) for k in KEYS)
    print({k: sc[k] for k in KEYS}, "max_abs_diff", diff)
    assert diff < 1e-9, "cached clusters do not reproduce frozen V09"
    save("repro.json", {"metrics": {k: sc[k] for k in KEYS}, "frozen": r15_score.V09_METRICS, "max_abs_diff": diff,
                        "source": str(CLUSTERS)})


def phase_assoc():
    d, packed = load_packed()
    stats = dict(clusters=0, multi_member=0, multi_matched=0, mixed=0, same_source=0, same_source_weight=0.0, weight=0.0,
                 gt=0, gt_ge2_clusters_50=0, gt_ge2_clusters_75=0, dup_clusters_50=0, dup_highconf=0, dup_clusters_total_conf=0.0)
    by_size = {}
    t0 = time.monotonic()
    for s in d["stems"]:
        p = packed[s]
        gl = np.array([b.category for b in d["truth"][s]], int)
        gx = np.array([b.xyxy for b in d["truth"][s]], float).reshape(-1, 4)
        n = min(100, len(p["label"]))
        stats["gt"] += len(gl)
        mem = p["members"][:n]
        for ci, M in enumerate(mem):
            stats["clusters"] += 1
            k = len(M)
            model = M[:, 3].astype(int)
            w = M[:, 1]
            stats["weight"] += w.sum()
            if k >= 2:
                stats["multi_member"] += 1
                counts = np.bincount(model)
                if counts.max() >= 2:
                    stats["same_source"] += 1
                    rep = counts[model] >= 2
                    stats["same_source_weight"] += w[rep].sum() - sum(w[model == m].max() for m in np.flatnonzero(counts >= 2))
                if len(gl):
                    m = iou_matrix(M[:, 4:], gx) * (gl[None, :] == p["label"][ci])
                    j, v = m.argmax(1), m.max(1)
                    ok = v >= .5
                    if ok.sum() >= 2:
                        stats["multi_matched"] += 1
                        if len(set(j[ok].tolist())) > 1:
                            stats["mixed"] += 1
        if len(gl) and n:
            fm = iou_matrix(p["box"][:n], gx) * (p["label"][:n, None] == gl[None, :])
            for thr, key in ((.5, "gt_ge2_clusters_50"), (.75, "gt_ge2_clusters_75")):
                stats[key] += int(((fm >= thr).sum(0) >= 2).sum())
            hit = fm >= .5
            first = np.where(hit.any(0), hit.argmax(0), -1)   # best-ranked cluster per GT (clusters are conf-sorted)
            for j in range(len(gl)):
                dup = np.flatnonzero(hit[:, j])
                dup = dup[dup != first[j]]
                stats["dup_clusters_50"] += len(dup)
                stats["dup_highconf"] += int((p["conf"][dup] > .1).sum())
                stats["dup_clusters_total_conf"] += float(p["conf"][dup].sum())
    r = {k: v for k, v in stats.items()}
    r["rates"] = {
        "same_source_cluster_frac_of_multi": stats["same_source"] / stats["multi_member"],
        "same_source_weight_frac": stats["same_source_weight"] / stats["weight"],
        "mixed_gt_frac_of_multi_matched": stats["mixed"] / max(stats["multi_matched"], 1),
        "mixed_gt_frac_of_all_clusters": stats["mixed"] / stats["clusters"],
        "gt_with_ge2_clusters_iou50": stats["gt_ge2_clusters_50"] / stats["gt"],
        "gt_with_ge2_clusters_iou75": stats["gt_ge2_clusters_75"] / stats["gt"],
        "duplicate_clusters_per_gt_iou50": stats["dup_clusters_50"] / stats["gt"],
    }
    r["seconds"] = time.monotonic() - t0
    r["note"] = "top-100 clusters per image; label-aware diagnostics, not deployable features"
    print(json.dumps(r["rates"], indent=1))
    save("assoc.json", r)


def soft_decay(label, conf, box, kind, par):
    """Greedy same-class soft suppression over clusters (box is x1y1x2y2). Returns decayed confidences.
    gauss: s *= exp(-iou^2/par) for every higher-ranked kept box; linear: s *= (1-iou) when iou >= par."""
    n = len(conf)
    new = conf.astype(float).copy()
    if n == 0:
        return new
    iou = iou_matrix(box, box) * (label[:, None] == label[None, :])
    alive = np.ones(n, bool)
    for _ in range(n):
        i = int(np.argmax(np.where(alive, new, -1)))
        alive[i] = False
        if not alive.any():
            break
        v = iou[i]
        if kind == "gauss":
            f = np.exp(-(v ** 2) / par)
        else:
            f = np.where(v >= par, 1 - v, 1.0)
        new = np.where(alive, new * f, new)
    return new


# Pre-registered before any score: one Gaussian (the Soft-NMS paper default sigma), two linear thresholds.
SOFT = {"gauss_s0.5": ("gauss", .5), "linear_t0.5": ("linear", .5), "linear_t0.7": ("linear", .7)}


def phase_soft():
    d, packed = load_packed()
    stems = d["stems"]
    base = research.metrics(d["truth"], packed_rows(packed, stems))
    ledger = {"V09": {k: base[k] for k in KEYS}}
    for name, (kind, par) in SOFT.items():
        t0 = time.monotonic()
        rows = {}
        for s in stems:
            p = packed[s]
            conf = soft_decay(p["label"], p["conf"], p["box"], kind, par)
            rows[s] = lib.submit([lib.Box(int(l), ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]), min(float(c), 1.0))
                                  for l, c, b in zip(p["label"], conf, p["box"])], 0)
        sc = research.metrics(d["truth"], rows)
        research.cache(OUT / "predictions" / f"soft_{name}.json.gz", rows)
        ledger[name] = {"metrics": {k: sc[k] for k in KEYS}, "delta_v09_pp": {k: 100 * (sc[k] - base[k]) for k in KEYS},
                        "kind": kind, "param": par, "seconds": time.monotonic() - t0}
        print(name, {k: round(v, 3) for k, v in ledger[name]["delta_v09_pp"].items()}, flush=True)
    save("soft.json", ledger)


def box_of(label, conf, b):
    return lib.Box(int(label), ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]), min(float(conf), 1.0))


# Pre-registered before any score. Primary box/score = V09 cluster. Secondary box = one extra geometry hypothesis of the
# same cluster, emitted at conf*lam; skipped when it is (almost) the primary (IoU >= DUP_IOU) so exact duplicates are not added.
DUP_IOU = .98
MULTI = {  # name: (selector, lam)
    "top_member_l0.1": ("top", .1), "top_member_l0.3": ("top", .3), "rf_member_l0.1": ("rf", .1),
    "ORACLE_best_member_l0.1": ("oracle", .1),   # GT-aided ceiling of the mechanism, not deployable
}


def pick_secondary(M, F, label, gx, gl, kind):
    if kind == "top":
        return M[int(np.argmax(M[:, 1])), 4:]
    if kind == "rf":
        r = M[:, 3].astype(int) == 14
        return M[r][int(np.argmax(M[r, 1])), 4:] if r.any() else None
    if not len(gl):
        return None
    m = iou_matrix(F.reshape(1, 4), gx)[0] * (gl == label)
    j = int(m.argmax())
    if m[j] < .3:
        return None
    return M[int(np.argmax(iou_matrix(M[:, 4:], gx[j:j + 1])[:, 0])), 4:]


def phase_multi():
    d, packed = load_packed()
    stems = d["stems"]
    base = research.metrics(d["truth"], packed_rows(packed, stems))
    ledger = {"V09": {k: base[k] for k in KEYS}}
    for name, (kind, lam) in MULTI.items():
        t0 = time.monotonic()
        rows, added = {}, 0
        for s in stems:
            p = packed[s]
            gl = np.array([b.category for b in d["truth"][s]], int)
            gx = np.array([b.xyxy for b in d["truth"][s]], float).reshape(-1, 4)
            boxes = []
            for l, c, F, M in zip(p["label"], p["conf"], p["box"], p["members"]):
                boxes.append(box_of(l, c, F))
                sec = pick_secondary(M, F, l, gx, gl, kind)
                if sec is not None and iou_matrix(np.asarray(sec, float).reshape(1, 4), F.reshape(1, 4))[0, 0] < DUP_IOU:
                    boxes.append(box_of(l, c * lam, sec))
                    added += 1
            rows[s] = lib.submit(boxes, 0)
        sc = research.metrics(d["truth"], rows)
        research.cache(OUT / "predictions" / f"multi_{name}.json.gz", rows)
        ledger[name] = {"metrics": {k: sc[k] for k in KEYS}, "delta_v09_pp": {k: 100 * (sc[k] - base[k]) for k in KEYS},
                        "selector": kind, "lam": lam, "secondary_boxes_in_300_clusters": added, "seconds": time.monotonic() - t0}
        print(name, {k: round(v, 3) for k, v in ledger[name]["delta_v09_pp"].items()}, "added", added, flush=True)
    save("multi.json", ledger)



# ----------------------------------------------------------------------------- duplicate audit (scorer-defined)
def scorer_match_lists(truth, rows, thr_list=None):
    """Replicates e05.score_competition matching; also labels every unmatched prediction as duplicate (a same-class GT with
    IoU>=thr exists but is already matched by a higher-ranked box) or other FP. Returns per-threshold per-class records."""
    from e05_competition_eval import IOU_THRESHOLDS, top_predictions, iou as iou_fn, ap101
    thr_list = thr_list or IOU_THRESHOLDS
    targets, counts, ranked = {}, {}, {}
    for image, boxes in truth.items():
        for b in boxes:
            targets.setdefault((image, b.category), []).append(b.xyxy)
            counts[b.category] = counts.get(b.category, 0) + 1
    for image, boxes in rows.items():
        for b in top_predictions(boxes):
            ranked.setdefault(b.category, []).append((image, b.confidence, b.xyxy))
    out = {}
    for c in range(len(lib.CLASSES)):
        order = sorted(ranked.get(c, []), key=lambda r: -r[1])
        cand = []
        for image, conf, xy in order:
            cs = [(i, iou_fn(xy, g)) for i, g in enumerate(targets.get((image, c), []))]
            cs.sort(key=lambda t: -t[1])
            cand.append((image, conf, cs))
        per = {}
        for thr in thr_list:
            used, kinds = set(), []
            for image, conf, cs in cand:
                m = next(((image, i) for i, o in cs if o >= thr and (image, i) not in used), None)
                if m is not None:
                    used.add(m); kinds.append(0)           # TP
                elif any(o >= thr for _, o in cs):
                    kinds.append(1)                        # duplicate of an already matched GT
                else:
                    kinds.append(2)                        # no same-class GT at this IoU (background / mislocalized / wrong class)
            per[thr] = (np.array(kinds), np.array([c_[1] for c_ in cand]))
        out[c] = (per, counts.get(c, 0))
    return out


def ap_from_kinds(kinds, gt, drop_kind=None):
    from e05_competition_eval import ap101
    k = kinds if drop_kind is None else kinds[kinds != drop_kind]
    return ap101(list(k == 0), gt)


def phase_dup():
    d, packed = load_packed()
    stems = d["stems"]
    rows = packed_rows(packed, stems)
    rec = scorer_match_lists(d["truth"], rows)
    thrs = sorted(next(iter(rec.values()))[0])
    res = {"scope": "V09 final output: top-100 boxes per image after conf cutoff, 600 images (the exact scored set)",
           "definition": "per IoU threshold, scorer matching; duplicate = unmatched box that has IoU>=thr with a same-class GT already matched by a higher-ranked box",
           "n_boxes": int(sum(len(v[0][thrs[0]][0]) for v in rec.values())), "n_gt": int(sum(v[1] for v in rec.values())), "by_iou": {}}
    for thr in thrs:
        kinds = np.concatenate([v[0][thr][0] for v in rec.values()])
        confs = np.concatenate([v[0][thr][1] for v in rec.values()])
        dup = kinds == 1
        bins = [(.3, 1.01), (.1, .3), (.05, .1), (.02, .05), (0, .02)]
        res["by_iou"][f"{thr:.2f}"] = {
            "TP": int((kinds == 0).sum()), "duplicate_FP": int(dup.sum()), "other_FP": int((kinds == 2).sum()),
            "duplicate_by_conf": {f"[{a},{b})": int((dup & (confs >= a) & (confs < b)).sum()) for a, b in bins},
            "all_boxes_by_conf": {f"[{a},{b})": int(((confs >= a) & (confs < b)).sum()) for a, b in bins}}
    # label-aided diagnostic: remove duplicates (per threshold) and re-score; not deployable
    base_ap, drop_ap = [], []
    for thr in thrs:
        a = [ap_from_kinds(v[0][thr][0], v[1]) for v in rec.values()]
        b = [ap_from_kinds(v[0][thr][0], v[1], drop_kind=1) for v in rec.values()]
        base_ap.append(np.mean(a)); drop_ap.append(np.mean(b))
    res["map_scorer_replica"] = float(np.mean(base_ap))
    res["ORACLE_remove_duplicates_mAP"] = float(np.mean(drop_ap))
    res["ORACLE_remove_duplicates_delta_pp"] = 100 * float(np.mean(drop_ap) - np.mean(base_ap))
    res["ORACLE_AP_by_iou_delta_pp"] = {f"{t:.2f}": 100 * float(b - a) for t, a, b in zip(thrs, base_ap, drop_ap)}
    assert abs(res["map_scorer_replica"] - r15_score.V09_METRICS["mAP50-95"]) < 1e-9
    print(json.dumps({k: v for k, v in res.items() if k != "by_iou"}, indent=1))
    for t, v in res["by_iou"].items():
        print(t, v["TP"], v["duplicate_FP"], v["other_FP"], v["duplicate_by_conf"])
    save("dup.json", res)


# ----------------------------------------------------------------------------- source error covariance (prerequisite)
def gt_source_table(d, packed):
    """For every GT: per source (15) the top-scoring member (same class, IoU>=.5) -> normalized edge error. GT-assisted
    association, used ONLY to ask whether covariance-aware weighting could help given correct association."""
    S = 15
    rows = []
    fold_of, _ = lib.folds_for(d["stems"])
    for s in d["stems"]:
        p = packed[s]
        gl = np.array([b.category for b in d["truth"][s]], int)
        gx = np.array([b.xyxy for b in d["truth"][s]], float).reshape(-1, 4)
        if not len(gl) or not len(p["label"]):
            continue
        M = np.concatenate(p["members"])
        lab = np.concatenate([np.full(len(m), l) for m, l in zip(p["members"], p["label"])])
        conf = M[:, 1] / M[:, 2]
        iou = iou_matrix(M[:, 4:], gx) * (lab[:, None] == gl[None, :])
        for j in range(len(gl)):
            ok = np.flatnonzero(iou[:, j] >= .5)
            if not len(ok):
                continue
            E = np.full((S, 4), np.nan); C = np.zeros(S); W = np.zeros(S)
            w, h = gx[j, 2] - gx[j, 0], gx[j, 3] - gx[j, 1]
            for m in np.unique(M[ok, 3].astype(int)):
                sel = ok[M[ok, 3].astype(int) == m]
                k = sel[np.argmax(conf[sel])]
                E[m] = (M[k, 4:] - gx[j]) / np.array([w, h, w, h]); C[m] = conf[k]; W[m] = M[k, 2]
            rows.append((fold_of[s], E, C, W, gx[j]))
    return rows


def box_iou_vec(a, b):
    ix = np.clip(np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 0], b[:, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 1], b[:, 1]), 0, None)
    inter = ix * iy
    return inter / ((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter)


def phase_cov():
    d, packed = load_packed()
    tab = gt_source_table(d, packed)
    fold = np.array([t[0] for t in tab]); E = np.stack([t[1] for t in tab]); C = np.stack([t[2] for t in tab])
    W = np.stack([t[3] for t in tab]); G = np.stack([t[4] for t in tab])
    present = ~np.isnan(E[:, :, 0])
    ng = present.sum(1)
    res = {"gt_with_any_member_iou50": int(len(tab)), "gt_total": 4028,
           "sources_per_gt_mean": float(ng.mean()), "scope": "top-300 clusters' members, GT-assisted per-source best-conf member"}
    # per-source error scale and bias (edge order x1,y1,x2,y2, units of GT w/h)
    res["per_source"] = {}
    for s in range(15):
        e = E[present[:, s], s]
        res["per_source"][str(s)] = {"n": int(len(e)), "bias": np.nanmean(e, 0).tolist(), "std": np.nanstd(e, 0).tolist()}
    # inter-source error correlation (all edges pooled, pairwise complete)
    Z = E.copy()
    corr = np.full((15, 15), np.nan)
    for a in range(15):
        for b in range(a, 15):
            m = present[:, a] & present[:, b]
            if m.sum() > 50:
                x, y = Z[m, a].ravel(), Z[m, b].ravel()
                corr[a, b] = corr[b, a] = np.corrcoef(x, y)[0, 1]
    yy = corr[:12, :12][np.triu_indices(12, 1)]
    yh = corr[:12, 12:].ravel(); hh = corr[12:, 12:][np.triu_indices(3, 1)]
    res["error_corr"] = {"yolo_yolo_mean": float(np.nanmean(yy)), "yolo_hetero_mean": float(np.nanmean(yh)),
                         "hetero_hetero": corr[12:, 12:].tolist(), "yolo_yolo_min_max": [float(np.nanmin(yy)), float(np.nanmax(yy))]}
    # OOF fusion test on GTs with >=3 sources
    use = ng >= 3
    names = ["v09_like_score_x_weight", "equal_mean", "bias_corrected_v09_like", "blue_cov", "blue_cov_bias_corrected", "best_single_conf"]
    ious = {n: np.full(len(tab), np.nan) for n in names}
    boxes_true = G
    wh = np.stack([G[:, 2] - G[:, 0], G[:, 3] - G[:, 1]] * 2, 1)

    def fused_box(err):
        return boxes_true + err * wh
    for f in range(5):
        tr, te = (fold != f), (fold == f)
        # train-fold bias and covariance of the 15 sources (pairwise complete, per edge pooled), shrunk + PSD-clipped
        bias = np.array([np.nanmean(E[tr & present[:, s], s], 0) for s in range(15)])
        Ec = E - bias[None]
        Sg = np.zeros((15, 15))
        for a in range(15):
            for b in range(15):
                m = tr & present[:, a] & present[:, b]
                Sg[a, b] = np.mean(Ec[m, a] * Ec[m, b]) if m.sum() > 30 else 0.0
        dg = np.diag(Sg).copy()
        Sg = .9 * Sg + .1 * np.diag(dg)
        ev, U = np.linalg.eigh(Sg); Sg = (U * np.clip(ev, 1e-4 * ev.max(), None)) @ U.T
        for g in np.flatnonzero(te & use):
            idx = np.flatnonzero(present[g])
            e = E[g, idx]; ec = Ec[g, idx]
            w_sc = C[g, idx] * W[g, idx]
            ious_g = {}
            ious_g["v09_like_score_x_weight"] = (w_sc[:, None] * e).sum(0) / w_sc.sum()
            ious_g["equal_mean"] = e.mean(0)
            ious_g["bias_corrected_v09_like"] = (w_sc[:, None] * ec).sum(0) / w_sc.sum()
            Si = np.linalg.inv(Sg[np.ix_(idx, idx)]); one = np.ones(len(idx))
            wb = Si @ one / (one @ Si @ one)
            ious_g["blue_cov"] = wb @ e
            ious_g["blue_cov_bias_corrected"] = wb @ ec
            ious_g["best_single_conf"] = e[np.argmax(C[g, idx])]
            for n, v in ious_g.items():
                ious[n][g] = box_iou_vec(fused_box(v[None] if False else np.zeros((1, 4)))[:0] if False else (boxes_true[g] + v * wh[g])[None], boxes_true[g][None])[0]
    sel = use
    res["oof_fusion_given_correct_association"] = {"gt_evaluated": int(sel.sum()), "note": "mean IoU of fused box with its GT; GT-assisted association, not deployable"}
    for n in names:
        v = ious[n][sel]
        res["oof_fusion_given_correct_association"][n] = {"mean_iou": float(v.mean()), "ge90": float((v >= .9).mean()), "ge95": float((v >= .95).mean())}
    print(json.dumps({k: res[k] for k in ("gt_with_any_member_iou50", "sources_per_gt_mean", "error_corr", "oof_fusion_given_correct_association")}, indent=1, default=float))
    save("cov.json", res)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("repro", "assoc", "soft", "multi", "dup", "cov"))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"repro": phase_repro, "assoc": phase_assoc, "soft": phase_soft, "multi": phase_multi, "dup": phase_dup, "cov": phase_cov}[args.phase]()
