"""Stage B: GT-based mechanism diagnosis of SAM box evidence on H600 (CPU only).

GT is used only here, offline, to decide whether SAM carries geometric information
the frozen candidates lack. Nothing in this file is a deployable rule: Oracle arms
choose boxes with GT, and the permutation control measures how much of an Oracle
gain any equally sized random move would also produce (order statistics).

  python research/sam_geometry_20261212/diagnose.py --root /home/luqie/projects/mmd \
      --evidence runs/research/sam-geometry-20261212/evidence --stage probe
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import common as C
from e05_competition_eval import CLASSES  # noqa: E402  (repo root is on sys.path via common)

EDGES = ("L", "T", "R", "B")


def iou_same_class(d, dc, g, gc):
    from r9_cpu.util import iou_matrix
    m = iou_matrix(d, g)
    return m * (dc[:, None] == gc[None, :]) if m.size else np.zeros((len(d), len(g)))


def crowding(g):
    """Largest fraction of each GT box covered by any other GT box in the same image (all classes)."""
    if len(g) < 2:
        return np.zeros(len(g))
    iw = np.clip(np.minimum(g[:, None, 2], g[None, :, 2]) - np.maximum(g[:, None, 0], g[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(g[:, None, 3], g[None, :, 3]) - np.maximum(g[:, None, 1], g[None, :, 1]), 0, None)
    ioa = iw * ih / ((g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1]))[:, None]
    np.fill_diagonal(ioa, 0)
    return ioa.max(1)


def from_errors(g, e):
    """Box whose outward-signed errors against g are e."""
    return np.stack([g[:, 0] - e[:, 0], g[:, 1] - e[:, 1], g[:, 2] + e[:, 2], g[:, 3] + e[:, 3]], 1)


def extent(b):
    return np.stack([b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]] * 2, 1)


def permuted_moves(d, m, valid, groups, rng):
    """Control boxes: each valid row receives another valid row's relative move from the same group."""
    with np.errstate(divide="ignore", invalid="ignore"):   # only valid rows (positive extent) are used
        rel = np.where(valid[:, None], (m - d) / extent(d), 0.0)
    out = rel.copy()
    for gid in np.unique(groups[valid]):
        idx = np.flatnonzero(valid & (groups == gid))
        out[idx] = rel[rng.permutation(idx)]
    return d + out * extent(d)


def build(stems, truth, dims, scene, fold, rows, evid, an, s2_params=None):
    """GT-level table (one GT-primary candidate per GT) and candidate-level arrays for one source."""
    G, Cn = {k: [] for k in ("img", "cls", "side", "crowd", "res", "fold", "g", "has", "d", "m", "valid", "conf",
                             "iou_pred", "stability", "area", "inside", "ncomp", "largest")}, \
        {k: [] for k in ("img", "d", "m", "valid", "anchor_g", "has_anchor", "cls")}
    if s2_params is not None:
        G["s2"] = []
    for i, s in enumerate(stems):
        size = dims[s]
        gt = truth[s]
        g = C.to_pixel(gt, size)
        gc = np.array([b.category for b in gt], int)
        ev = evid[s]
        scored = np.array([C.valid_box(b) for b in rows[s]], bool).reshape(-1)  # rows the scorer keeps
        d, valid = ev["prompt"], (ev["area"] > 0) & scored
        m = np.where(valid[:, None], ev["sam"], d)
        pc = np.array([b.category for b in rows[s]], int)
        conf = np.array([b.confidence for b in rows[s]], float)
        iou = iou_same_class(d, pc, g, gc)
        best = np.where(scored, iou.max(1), 0.0) if len(g) else np.zeros(len(d))
        anchor = np.where(best > 0, iou.argmax(1) if len(g) else 0, -1)
        Cn["img"].append(np.full(len(d), i)); Cn["d"].append(d); Cn["m"].append(m); Cn["valid"].append(valid)
        Cn["anchor_g"].append(g[np.maximum(anchor, 0)] if len(g) else np.full((len(d), 4), np.nan))
        Cn["has_anchor"].append(anchor >= 0); Cn["cls"].append(pc)
        primary = np.full(len(g), -1)
        for j in range(len(g)):
            cand = np.flatnonzero((anchor == j) & (best >= an["match_iou"]))
            if len(cand):
                primary[j] = cand[np.argmax(conf[cand])]
        k = np.maximum(primary, 0)
        has = primary >= 0
        side = np.sqrt((g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1]))
        empty4 = np.full((len(g), 4), np.nan)
        G["img"].append(np.full(len(g), i)); G["cls"].append(gc); G["side"].append(side)
        G["crowd"].append(crowding(g)); G["res"].append(np.full(len(g), f"{size[0]}x{size[1]}"))
        G["fold"].append(np.full(len(g), fold[s])); G["g"].append(g); G["has"].append(has)
        G["d"].append(np.where(has[:, None], d[k], empty4) if len(d) else empty4)
        G["m"].append(np.where(has[:, None], m[k], empty4) if len(d) else empty4)
        if s2_params is not None:
            # Same S2 path as C/D, but keep the GT-primary rows chosen from S0.
            s2, _, _ = C.apply(rows[s], ev, size, "S2", s2_params)
            G["s2"].append(np.where(has[:, None], C.to_pixel(s2, size)[k], empty4) if len(d) else empty4)
        G["valid"].append(has & valid[k] if len(d) else has)
        G["conf"].append(np.where(has, conf[k], np.nan) if len(d) else np.full(len(g), np.nan))
        for key in ("iou_pred", "stability", "area", "inside", "ncomp", "largest"):
            G[key].append(np.where(has, ev[key][k].astype(float), np.nan) if len(d) else np.full(len(g), np.nan))
    T = {k: np.concatenate(v) for k, v in G.items()}
    A = {k: np.concatenate(v) for k, v in Cn.items()}
    return T, A


def derive(T, A, an):
    """IoUs, edge errors and the permutation control for the GT-level and candidate-level tables."""
    rng = np.random.default_rng(an["control_seed"])
    has, valid, g = T["has"], T["valid"], T["g"]
    d = np.where(has[:, None], T["d"], g)
    m = np.where(has[:, None], T["m"], g)
    band = C.size_band(T["side"], an["size_band_edges_px"])
    c = permuted_moves(d, m, valid, band, rng)
    T["band"] = band
    T["iou_d"] = np.where(has, C.iou_pairs(d, g), 0.0)
    T["iou_m"] = np.where(has, C.iou_pairs(m, g), 0.0)
    T["iou_c"] = np.where(has, C.iou_pairs(c, g), 0.0)
    T["e_d"], T["e_m"], T["e_c"] = C.outward(d, g), C.outward(m, g), C.outward(c, g)
    eo = np.where(np.abs(T["e_m"]) < np.abs(T["e_d"]), T["e_m"], T["e_d"])
    T["iou_eo"] = np.where(has, C.iou_pairs(from_errors(g, eo), g), 0.0)
    T["ext_g"] = extent(g)
    T["iou_dm"] = np.where(has, C.iou_pairs(d, m), np.nan)
    # Candidate level, anchored to each candidate's best same-class GT by its original box.
    ga, ok = A["anchor_g"], A["has_anchor"] & A["valid"]
    side = np.sqrt(np.prod(extent(A["d"])[:, :2], 1))
    A["c"] = permuted_moves(A["d"], A["m"], A["valid"], C.size_band(side, an["size_band_edges_px"]), rng)
    A["iou_d"] = np.where(A["has_anchor"], C.iou_pairs(A["d"], ga), 0.0)
    A["iou_m"] = np.where(ok, C.iou_pairs(A["m"], ga), A["iou_d"])
    A["iou_c"] = np.where(ok, C.iou_pairs(A["c"], ga), A["iou_d"])
    ed, em = C.outward(A["d"], ga), C.outward(A["m"], ga)
    A["eo"] = np.where(ok[:, None], from_errors(ga, np.where(np.abs(em) < np.abs(ed), em, ed)), A["d"])
    return T, A


def summarize(T, sel, an):
    p = sel & T["has"]
    v = p & T["valid"]
    out = {"gt": int(sel.sum()), "with_candidate": int(p.sum()), "valid_sam": int(v.sum())}
    if v.any():
        di = T["iou_m"][v] - T["iou_d"][v]
        out.update(median_iou_orig_vs_sam=float(np.median(T["iou_dm"][v])),
                   mean_iou_orig=float(T["iou_d"][v].mean()), mean_iou_sam=float(T["iou_m"][v].mean()),
                   mean_delta_iou=float(di.mean()), frac_sam_better=float((di > 0).mean()),
                   frac_sam_worse=float((di < 0).mean()))
    for t in an["thresholds"]:
        n = max(int(sel.sum()), 1)
        cov = {"orig": T["iou_d"], "sam_s1": T["iou_m"], "oracle": np.maximum(T["iou_d"], T["iou_m"]),
               "control_oracle": np.maximum(T["iou_d"], T["iou_c"]), "edge_oracle": T["iou_eo"]}
        a, b = T["iou_d"][v] >= t, T["iou_m"][v] >= t
        out[f"{t:.2f}"] = {
            "coverage_pp_of_gt": {k: 100.0 * float((x[sel] >= t).sum()) / n for k, x in cov.items()},
            "categories": {"both_correct": int((a & b).sum()), "orig_correct_sam_worse": int((a & ~b).sum()),
                           "orig_wrong_sam_improves": int((~a & b).sum()), "both_wrong": int((~a & ~b).sum())}}
    return out


def edge_report(T, sel, an):
    v = sel & T["has"] & T["valid"]
    if not v.any():
        return None
    ed, em, ext = T["e_d"][v], T["e_m"][v], T["ext_g"][v]
    move = em - ed
    big = np.abs(move) > an["edge_move_px"]
    better = np.abs(em) < np.abs(ed) - an["edge_move_px"]
    worse = np.abs(em) > np.abs(ed) + an["edge_move_px"]
    out = {"objects": int(v.sum()),
           "mixed_some_edge_better_some_worse": float((better.any(1) & worse.any(1)).mean()),
           "prompt_echo_all_moves_within_px": float((~big).all(1).mean())}
    for k, name in enumerate(EDGES):
        considered = big[:, k] & (ed[:, k] != 0)
        rel_d, rel_m = ed[:, k] / ext[:, k], em[:, k] / ext[:, k]
        out[name] = {
            "median_outward_px_orig": float(np.median(ed[:, k])), "median_outward_px_sam": float(np.median(em[:, k])),
            "median_abs_px_orig": float(np.median(np.abs(ed[:, k]))), "median_abs_px_sam": float(np.median(np.abs(em[:, k]))),
            "median_outward_rel_sam": float(np.median(rel_m)),
            "frac_better": float(better[:, k].mean()), "frac_worse": float(worse[:, k].mean()),
            "direction_accuracy": float((np.sign(move[considered, k]) == -np.sign(ed[considered, k])).mean())
            if considered.any() else None,
            "direction_accuracy_when_orig_outward": _acc(move[:, k], ed[:, k], considered & (ed[:, k] > 0)),
            "direction_accuracy_when_orig_inward": _acc(move[:, k], ed[:, k], considered & (ed[:, k] < 0)),
            "pearson_rel_error_orig_vs_sam": float(np.corrcoef(rel_d, rel_m)[0, 1]) if len(rel_d) > 2 else None,
        }
    return out


def _acc(move, err, mask):
    return float((np.sign(move[mask]) == -np.sign(err[mask])).mean()) if mask.any() else None


def auc(score, label):
    from scipy.stats import rankdata
    ok = np.isfinite(score)
    score, label = score[ok], label[ok].astype(bool)
    n1, n0 = int(label.sum()), int((~label).sum())
    if not n1 or not n0:
        return None
    r = rankdata(score)
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def spearman(a, b):
    from scipy.stats import spearmanr
    ok = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[ok], b[ok])[0]) if ok.sum() > 2 else None


def predictability(T):
    """Single GT-free features versus GT-measured box change. Descriptive; nothing is fitted."""
    v = T["has"] & T["valid"]
    di = T["iou_m"][v] - T["iou_d"][v]
    better = di > 0
    side_d = np.sqrt(np.prod(extent(T["d"][v])[:, :2], 1))
    feats = {"sam_iou_pred": T["iou_pred"][v], "stability": T["stability"][v],
             "fill_mask_over_box": T["area"][v] / side_d ** 2,
             "leak_outside_box": 1 - T["inside"][v] / np.maximum(T["area"][v], 1),
             "components": T["ncomp"][v], "largest_component": T["largest"][v],
             "iou_orig_vs_sam": T["iou_dm"][v], "box_side_px": side_d, "detector_conf": T["conf"][v]}
    folds = T["fold"][v]
    out = {"objects": int(v.sum()), "target": "SAM box IoU > original IoU (same GT)", "features": {}}
    for name, x in feats.items():
        x = np.asarray(x, float)
        out["features"][name] = {"auc_sam_better": auc(x, better), "spearman_delta_iou": spearman(x, di),
                                 "auc_by_fold": [auc(x[folds == f], better[folds == f]) for f in range(5)]}
    q = T["iou_pred"][v]
    out["mask_quality_vs_box_gain"] = {
        "auc_iou_pred_for_sam_iou_ge_0.90": auc(q, T["iou_m"][v] >= 0.9),
        "auc_iou_pred_for_sam_better": auc(q, better),
        "spearman_iou_pred_vs_sam_iou": spearman(q, T["iou_m"][v]),
        "spearman_iou_pred_vs_delta_iou": spearman(q, di)}
    if len(q) >= 10:
        edges = np.quantile(q, np.linspace(0, 1, 11))
        bins = np.clip(np.searchsorted(edges, q, side="right") - 1, 0, 9)
        out["iou_pred_deciles"] = [{"lo": float(edges[b]), "hi": float(edges[b + 1]), "n": int((bins == b).sum()),
                                    "mean_sam_iou": float(T["iou_m"][v][bins == b].mean()),
                                    "mean_delta_iou": float(di[bins == b].mean()),
                                    "frac_sam_better": float(better[bins == b].mean())}
                                   for b in range(10) if (bins == b).any()]
    return out


def mask_report(A, evid, stems, name):
    area = np.concatenate([evid[s][name]["area"] for s in stems]).astype(float)
    inside = np.concatenate([evid[s][name]["inside"] for s in stems]).astype(float)
    ncomp = np.concatenate([evid[s][name]["ncomp"] for s in stems])
    box_area = np.prod(extent(A["d"])[:, :2], 1)
    valid = A["valid"]                      # non-empty mask on a row the scorer keeps
    q = lambda x: np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist() if len(x) else None
    sam = A["m"][valid]
    return {"candidates": int(len(area)), "empty_masks": int((area == 0).sum()),
            "valid_fraction": float(valid.mean()) if len(area) else None,
            "multi_component": int((ncomp[valid] > 1).sum()),
            "fill_mask_over_box_q05_25_50_75_95": q(area[valid] / box_area[valid]),
            "leak_outside_box_q05_25_50_75_95": q(1 - inside[valid] / area[valid]),
            "sam_iou_pred_q05_25_50_75_95": q(np.concatenate([evid[s][name]["iou_pred"] for s in stems])[valid]),
            "stability_q05_25_50_75_95": q(np.concatenate([evid[s][name]["stability"] for s in stems])[valid]),
            "iou_orig_vs_sam_q05_25_50_75_95": q(C.iou_pairs(A["d"][valid], sam))}


def oracle_ap(truth, dims, stems, rows, A):
    """Unified-scorer AP of GT-chosen boxes (non-deployable upper bounds) on the stage images."""
    import r38_r39_evaluate as E
    arms = {"S0": A["d"],
            "oracle_box": np.where((A["iou_m"] > A["iou_d"])[:, None], A["m"], A["d"]),
            "oracle_edge": A["eo"],
            "control_oracle": np.where((A["iou_c"] > A["iou_d"])[:, None], A["c"], A["d"])}
    gt = {s: truth[s] for s in stems}
    out, base = {}, None
    for arm, xyxy in arms.items():
        pred, start = {}, 0
        for s in stems:
            n = len(rows[s])
            new = xyxy[start:start + n]
            pred[s] = [b if np.array_equal(new[i], A["d"][start + i]) else C.to_box(new[i], dims[s], b)
                       for i, b in enumerate(rows[s])]
            start += n
        met = E.metrics(gt, pred)
        row = {k: met[k] for k in ("mAP50-95", "AP50", "AP75", "AP90", "AP95")}
        base = base or row
        out[arm] = {**row, "delta_pp": {k: 100 * (row[k] - base[k]) for k in row}}
    return out


def probe_s2_coverage(T, t):
    """Paired GT-primary coverage only. Not AP, a gate, or permission to continue."""
    before = T["iou_d"] >= t
    after = T["has"] & (C.iou_pairs(T["s2"], T["g"]) >= t)
    gained = ~before & after
    new, lost = int(gained.sum()), int((before & ~after).sum())
    return {"iou_threshold": t, "gt": len(before), "new": new, "lost": lost, "net": new - lost,
            "new_missed_by_box_oracle": int((gained & (T["iou_m"] < t)).sum())}


def gate_metrics(T, weights, an):
    t = an["gate_threshold"]
    n_img = weights.shape[1]
    img = T["img"]
    count = lambda x: np.bincount(img, weights=x.astype(float), minlength=n_img)
    den_gt = count(np.ones(len(img), bool))
    gain = (np.maximum(T["iou_d"], T["iou_m"]) >= t).astype(float) - (np.maximum(T["iou_d"], T["iou_c"]) >= t)
    v = T["has"] & T["valid"]
    out = {"oracle_gain_over_control_pp": C.ratio_ci(count(gain), den_gt, weights, 100.0),
           "oracle_gain_pp": C.ratio_ci(count((np.maximum(T["iou_d"], T["iou_m"]) >= t) & ~(T["iou_d"] >= t)),
                                        den_gt, weights, 100.0),
           "control_oracle_gain_pp": C.ratio_ci(count((np.maximum(T["iou_d"], T["iou_c"]) >= t) & ~(T["iou_d"] >= t)),
                                                den_gt, weights, 100.0)}
    parts = {}
    for key, e in (("direction_accuracy", T["e_m"]), ("control_direction_accuracy", T["e_c"])):
        move = e - T["e_d"]
        considered = v[:, None] & (np.abs(move) > an["edge_move_px"]) & (T["e_d"] != 0)
        correct = considered & (np.sign(move) == -np.sign(T["e_d"]))
        parts[key] = (count(correct.sum(1)), count(considered.sum(1)))
        out[key] = C.ratio_ci(*parts[key], weights)
    # A shared systematic bias (e.g. detector boxes loose, SAM boxes tight) lifts both accuracies;
    # only the excess over the permuted control is instance-specific direction information.
    out["direction_accuracy_over_control"] = C.ratio_diff_ci(*parts["direction_accuracy"],
                                                             *parts["control_direction_accuracy"], weights)
    return out


def decide(stage, protocol, primary, gm):
    gates = protocol["gates"]
    gain, acc = gm["oracle_gain_over_control_pp"], gm["direction_accuracy_over_control"]
    if stage == "probe":
        g = gates["probe"]
        valid = primary["masks"]["valid_fraction"] or 0.0
        # Coordinate sanity on GT-primary candidates (real objects): a transform error drives this towards 0.
        median_iou = primary["objects"].get("median_iou_orig_vs_sam", 0.0)
        engineering = valid >= g["min_valid_mask_fraction"] and median_iou >= g["min_median_box_iou"]
        science = gain["point"] > 0 and acc["point"] > 0
        decision = "run-full" if engineering and science else ("debug-extraction" if not engineering else "close")
        return {"stage": "probe", "engineering_ok": engineering, "science_signal": science,
                "valid_mask_fraction": valid, "median_iou_orig_vs_sam": median_iou, "decision": decision,
                "passed": engineering and science}
    g = gates["B"]
    lo_gain = gain["ci95"][0] if gain["ci95"] else -np.inf
    lo_acc = acc["ci95"][0] if acc["ci95"] else -np.inf
    passed = (gain["point"] >= g["oracle_gain_over_control_pp"]["min_point"]
              and lo_gain > g["oracle_gain_over_control_pp"]["ci_lower_gt"]
              and lo_acc > g["direction_accuracy_over_control"]["ci_lower_gt"])
    return {"stage": "B", "oracle_gain_over_control_pp": gain, "direction_accuracy_over_control": acc,
            "direction_accuracy": gm["direction_accuracy"], "passed": bool(passed),
            "decision": "run-stage-CD" if passed else "close"}


def diagnose(stems, truth, dims, scene, fold, rows_by_source, evid, protocol, *, stage="full"):
    an = protocol["analysis"]
    weights = C.scene_draws(stems, scene, protocol["bootstrap"]["draws"], protocol["bootstrap"]["seed"])
    report = {}
    for name, rows in rows_by_source.items():
        probe_primary = stage == "probe" and name == protocol["primary_source"]
        T, A = build(stems, truth, dims, scene, fold, rows, {s: evid[s][name] for s in stems}, an,
                     s2_params=protocol["strategies"]["S2"] if probe_primary else None)
        T, A = derive(T, A, an)
        everyone = np.ones(len(T["img"]), bool)
        strata = {
            "size": {n: summarize(T, T["band"] == i, an) for i, n in enumerate(an["size_band_names"])},
            "class": {n: summarize(T, T["cls"] == i, an) for i, n in enumerate(CLASSES)},
            "resolution": {r: summarize(T, T["res"] == r, an) for r in sorted(set(T["res"]))},
            "crowding": {n: summarize(T, C.crowd_band(T["crowd"], an["crowding_ioa_edges"]) == i, an)
                         for i, n in enumerate(an["crowding_names"])},
        }
        report[name] = {
            "objects": summarize(T, everyone, an), "strata": strata,
            "edges": {"all": edge_report(T, everyone, an),
                      **{n: edge_report(T, T["band"] == i, an) for i, n in enumerate(an["size_band_names"])}},
            "predictability": predictability(T),
            "masks": mask_report(A, {s: evid[s] for s in stems}, stems, name),
            "oracle_ap": oracle_ap(truth, dims, stems, rows, A),
            "gate_metrics": gate_metrics(T, weights, an),
        }
        if probe_primary:
            report[name]["s2_vs_s0_coverage"] = probe_s2_coverage(T, an["gate_threshold"])
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--evidence", type=Path, required=True)
    ap.add_argument("--stage", choices=("probe", "full"), required=True)
    ap.add_argument("--out", type=Path, help="report path (default: <evidence>/../diagnosis-<stage>.json)")
    a = ap.parse_args()
    import r15_score as P
    P.configure_cpu_environment()
    protocol = C.load_protocol()
    root = a.root.resolve()
    evidence = (a.evidence if a.evidence.is_absolute() else root / a.evidence).resolve()
    out = a.out or evidence.parent / f"diagnosis-{a.stage}.json"
    spec, all_stems, _, dims, scene, fold = C.h600(root, protocol)
    stems = C.stage_stems(evidence, a.stage)
    if a.stage == "full" and stems != all_stems:
        raise SystemExit("Full-stage evidence must cover the 600 H600 images in manifest order.")
    gt = C.truth(root, spec, all_stems)
    sources = C.load_sources(root, protocol, all_stems)
    evid = {s: C.read_evidence(evidence, s, sources, dims[s]) for s in stems}
    report = diagnose(stems, gt, dims, scene, fold, sources, evid, protocol, stage=a.stage)
    primary = report[protocol["primary_source"]]
    gate = decide(a.stage, protocol, primary, primary["gate_metrics"])
    C.write_json(out, {"stage": a.stage, "images": len(stems), "gate": gate, "sources": report,
                       "identity": {"protocol_sha256": C.sha(C.PROTOCOL), "diagnose_sha256": C.sha(__file__),
                                    "common_sha256": C.sha(C.HERE / "common.py"),
                                    "evidence_config": json.loads((evidence / "config.json").read_text())},
                       "note": "Oracle and coverage values use GT and are mechanism evidence, not deployable gains.",
                       "exit_code": 0})
    print(json.dumps(gate, default=str), flush=True)


if __name__ == "__main__":
    main()
