"""R17 Sonnet: CPU-only diagnostics on saved RF Medium/Large H600 candidates.

geom: coverage, localization error vs object size / source resolution, score-IoU rank correlation.
boot: scene-block paired bootstrap of competition metrics between the four RF candidate sets.
No CUDA, no model inference, no Test1000. Run from the repo root.
"""
import argparse
import gzip
import json
import os
import sys
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, ".")

import numpy as np  # noqa: E402

OUT = Path("runs/val/mmd-r17-sonnet")
SETS = {
    "M_final": "runs/val/mmd-r12-rf-native/job-20261128-210723/result/candidates.json.gz",
    "M_best": "runs/val/mmd-r12-rf-native/job-20261128-212135/result/candidates.json.gz",
    "L_final": "runs/val/mmd-r15-jobs/job-20261129-003315/rf-large-1400/final/candidates.json.gz",
    "L_best": "runs/val/mmd-r15-jobs/job-20261129-003315/rf-large-1400/best/candidates.json.gz",
}
# Reference scores in H600 *manifest* order (R14 Astra for Medium, R15 score reports for Large).
# The R12 dual-score files use the original order (51.9496/53.4877); the 5e-3 pp gap is tie-ordering only.
EXPECTED = {"M_final": .51944027, "M_best": .53494190, "L_final": .511100, "L_best": .522644}
EFFECTIVE_LONG_SIDE = 1333  # RandomResize cap measured on the official transform (res>=750 is a no-op)


def read(path):
    return json.load(gzip.open(path, "rt"))


def truth_and_dims():
    truth = read("runs/val/mmd-r9b/joint-v1/truth.json.gz")["truth"]
    dims = json.load(open("runs/val/mmd-r9b/joint-v1/dimensions.json"))
    return truth, dims


def iou_matrix(a, b):
    ax1, ay1, ax2, ay2 = a[:, 0] - a[:, 2] / 2, a[:, 1] - a[:, 3] / 2, a[:, 0] + a[:, 2] / 2, a[:, 1] + a[:, 3] / 2
    bx1, by1, bx2, by2 = b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(ax1[:, None], bx1[None]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(ay1[:, None], by1[None]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return np.where(union > 0, inter / union, 0.0)


def spearman(x, y):
    from scipy.stats import spearmanr
    return float(spearmanr(x, y)[0])


def geom_one(cands, truth, dims):
    rows = []
    for stem, gts in truth.items():
        W, H = dims[stem]
        c = np.asarray(cands[stem], dtype=float).reshape(-1, 6)
        c = c[c[:, 5] > 0.001]
        for g in gts:
            cls, gx, gy, gw, gh = int(g[0]), *g[1:5]
            same = c[c[:, 0] == cls]
            size = (gw * W * gh * H) ** .5
            rec = dict(stem=stem, W=W, size=size, best=0.0, match_iou=np.nan, score=np.nan, err=[np.nan] * 4)
            if len(same):
                ious = iou_matrix(np.array([[gx, gy, gw, gh]]), same[:, 1:5])[0]
                rec["best"] = float(ious.max())
                ok = np.where(ious >= .5)[0]
                if len(ok):
                    j = ok[np.argmax(same[ok, 5])]  # highest-scoring candidate that overlaps >=.5
                    p = same[j]
                    rec.update(match_iou=float(ious[j]), score=float(p[5]))
                    # signed edge errors l,t,r,b in original pixels (pred - gt)
                    rec["err"] = [((p[1] - p[3] / 2) - (gx - gw / 2)) * W, ((p[2] - p[4] / 2) - (gy - gh / 2)) * H,
                                  ((p[1] + p[3] / 2) - (gx + gw / 2)) * W, ((p[2] + p[4] / 2) - (gy + gh / 2)) * H]
            rows.append(rec)
    return rows


def summarize(rows):
    def band(r):
        return "S<32" if r["size"] < 32 else "M32-96" if r["size"] < 96 else "L>96"
    out = {}
    groups = {"all": rows}
    for b in ("S<32", "M32-96", "L>96"):
        groups[b] = [r for r in rows if band(r) == b]
    for w in (1920, 640):
        groups[f"W{w}"] = [r for r in rows if r["W"] == w]
    for name, g in groups.items():
        if not g:
            continue
        best = np.array([r["best"] for r in g])
        m = np.array([r["match_iou"] for r in g])
        ok = ~np.isnan(m)
        err = np.abs(np.array([r["err"] for r in g], dtype=float))[ok]
        W = np.array([r["W"] for r in g], dtype=float)[ok]
        size = np.array([r["size"] for r in g])[ok]
        eff = EFFECTIVE_LONG_SIDE / W  # original px -> effective input px
        mean_edge = err.mean(axis=1)
        out[name] = {
            "n_gt": len(g),
            "pool_recall@.5/.75/.9/.95": [float((best >= t).mean()) for t in (.5, .75, .9, .95)],
            "matched_frac": float(ok.mean()),
            "matched_mean_iou": float(np.nanmean(m)),
            "median_abs_edge_err_orig_px": float(np.median(mean_edge)),
            "median_abs_edge_err_effective_px": float(np.median(mean_edge * eff)),
            "median_abs_edge_err_rel_size": float(np.median(mean_edge / size)),
            "spearman_score_vs_iou": spearman([r["score"] for r in g if not np.isnan(r["match_iou"])], m[ok]),
        }
    return out


def cmd_geom(_):
    truth, dims = truth_and_dims()
    res = {}
    for name, path in SETS.items():
        res[name] = summarize(geom_one(read(path), truth, dims))
        print(name, "done", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "geom.json").write_text(json.dumps(res, indent=1))


def boxes(raw, stems, truth_mode=False):
    from e05_competition_eval import Box
    return {s: [Box(int(r[0]), tuple(r[1:5]), 1.0 if truth_mode else float(r[5])) for r in raw[s]] for s in stems}


def cmd_boot(args):
    import postproc_eval
    from e05_competition_eval import score_competition
    from r4b_evaluate import scene_resamples
    truth, _ = truth_and_dims()
    stems = list(truth)
    groups = json.load(open("runs/val/mmd-r4a-scene-reviewed.json"))["scene_groups"]
    by = {}
    for i, s in enumerate(stems):
        by.setdefault(groups[s], []).append(i)
    blocks = list(by.values())
    gt = boxes(truth, stems, True)
    preds = {}
    for name, path in SETS.items():
        raw = read(path)
        preds[name] = {s: postproc_eval.submit(boxes(raw, [s])[s], 0) for s in stems}
    keys = ("mAP50-95", "AP75")
    point = {}
    for name in SETS:
        sc = score_competition(gt, preds[name])
        point[name] = {"mAP50-95": sc["mAP50-95"], "AP50": sc["mAP50"], "AP75": sc["AP75"],
                       "AP90": sc["by_iou"]["0.90"], "AP95": sc["by_iou"]["0.95"], "by_iou": sc["by_iou"]}
        print(name, point[name]["mAP50-95"], flush=True)
        if abs(point[name]["mAP50-95"] - EXPECTED[name]) > 5e-6:
            raise SystemExit(f"repro mismatch {name}: {point[name]['mAP50-95']}")
    reps = scene_resamples(blocks, len(stems), args.reps)
    pairs = [("M_best", "M_final"), ("L_final", "M_final"), ("L_best", "M_best"), ("L_best", "L_final")]
    diffs = {p: {k: [] for k in ("mAP50-95", "AP50", "AP75", "AP90", "AP95")} for p in pairs}
    for rep, counts in enumerate(reps):
        g2, pr = {}, {n: {} for n in SETS}
        for i, s in enumerate(stems):
            for k in range(int(counts[i])):
                key = f"{s}#{k}"
                g2[key] = gt[s]
                for n in SETS:
                    pr[n][key] = preds[n][s]
        sc = {n: score_competition(g2, pr[n]) for n in SETS}
        flat = {n: {"mAP50-95": sc[n]["mAP50-95"], "AP50": sc[n]["mAP50"], "AP75": sc[n]["AP75"],
                    "AP90": sc[n]["by_iou"]["0.90"], "AP95": sc[n]["by_iou"]["0.95"]} for n in SETS}
        for a, b in pairs:
            for k in diffs[(a, b)]:
                diffs[(a, b)][k].append(100 * (flat[a][k] - flat[b][k]))
        if rep % 20 == 0:
            print("rep", rep, flush=True)
    summary = {}
    for (a, b), d in diffs.items():
        summary[f"{a}-{b}"] = {k: {"point_pp": 100 * (point[a][k] - point[b][k]),
                                   "boot_mean": float(np.mean(v)), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
                                   "pos_frac": float(np.mean(np.array(v) > 0))} for k, v in d.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "boot.json").write_text(json.dumps({"point": point, "pairs": summary, "scenes": len(blocks), "reps": args.reps,
                                               "seed": 20261124, "note": "conditional on H600 scenes; excludes seed/training variance"}, indent=1))


def cmd_slices(_):
    import postproc_eval
    from e05_competition_eval import score_competition
    truth, _d = truth_and_dims()
    stems = list(truth)
    lists = json.load(open("runs/val/mmd-r4-claude-diagnostics/scene_lists.json"))
    canon = {s.casefold(): s for s in stems}
    sl = {k: [canon[v.casefold()] for v in vs] for k, vs in lists.items()}
    gt = boxes(truth, stems, True)
    out = {}
    for name, path in SETS.items():
        raw = read(path)
        pr = {s: postproc_eval.submit(boxes(raw, [s])[s], 0) for s in stems}
        out[name] = {}
        for sk, ss in list(sl.items()) + [("all", stems)]:
            sc = score_competition({s: gt[s] for s in ss}, {s: pr[s] for s in ss})
            out[name][sk] = {"n": len(ss), "mAP50-95": sc["mAP50-95"], "AP50": sc["mAP50"], "AP75": sc["AP75"],
                             "AP90": sc["by_iou"]["0.90"], "AP95": sc["by_iou"]["0.95"]}
        out[name]["per_class_mAP"] = {c: v["AP50-95"] for c, v in sc["per_class"].items()}
        print(name, {k: round(v["mAP50-95"], 4) for k, v in out[name].items() if k != "per_class_mAP"}, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "slices.json").write_text(json.dumps(out, indent=1))


def cmd_fp(_):
    truth, _d = truth_and_dims()
    out = {}
    for name, path in SETS.items():
        raw = read(path)
        res = {}
        for tau in (.3, .5, .7):
            for thr in (.5, .75):
                tp = fp_dup = fp_other = 0
                ngt = 0
                for stem, gts in truth.items():
                    c = np.asarray(raw[stem], dtype=float).reshape(-1, 6)
                    c = c[c[:, 5] >= tau]
                    g = np.asarray(gts, dtype=float).reshape(-1, 6)
                    ngt += len(g)
                    for cls in range(12):
                        cc = c[c[:, 0] == cls]
                        gg = g[g[:, 0] == cls]
                        if not len(cc):
                            continue
                        cc = cc[np.argsort(-cc[:, 5])]
                        if not len(gg):
                            fp_other += len(cc)
                            continue
                        m = iou_matrix(cc[:, 1:5], gg[:, 1:5])
                        used = set()
                        for i in range(len(cc)):
                            order = np.argsort(-m[i])
                            hit = next((j for j in order if m[i, j] >= thr and j not in used), None)
                            if hit is not None:
                                used.add(hit)
                                tp += 1
                            elif (m[i] >= thr).any():
                                fp_dup += 1
                            else:
                                fp_other += 1
                res[f"tau{tau}_iou{thr}"] = {"tp": tp, "fp_duplicate": fp_dup, "fp_no_overlap": fp_other,
                                             "precision": tp / max(1, tp + fp_dup + fp_other), "recall": tp / ngt,
                                             "fp_per_image": (fp_dup + fp_other) / len(truth)}
        out[name] = res
        print(name, {k: (v["tp"], v["fp_duplicate"], v["fp_no_overlap"]) for k, v in res.items()}, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fp.json").write_text(json.dumps(out, indent=1))


def cmd_sliceboot(args):
    import postproc_eval
    from e05_competition_eval import score_competition
    from r4b_evaluate import scene_resamples
    truth, _d = truth_and_dims()
    stems = list(truth)
    groups = json.load(open("runs/val/mmd-r4a-scene-reviewed.json"))["scene_groups"]
    lists = json.load(open("runs/val/mmd-r4-claude-diagnostics/scene_lists.json"))
    canon = {s.casefold(): s for s in stems}
    gt = boxes(truth, stems, True)
    preds = {n: {s: postproc_eval.submit(boxes(read(p), [s])[s], 0) for s in stems} for n, p in SETS.items()}
    pairs = [("M_best", "M_final"), ("L_best", "L_final"), ("L_final", "M_final"), ("L_best", "M_best")]
    out = {}
    for sk, vs in lists.items():
        ss = [canon[v.casefold()] for v in vs]
        by = {}
        for i, s in enumerate(ss):
            by.setdefault(groups[s], []).append(i)
        reps = scene_resamples(list(by.values()), len(ss), args.reps)
        d = {pr: [] for pr in pairs}
        for counts in reps:
            g2, pp = {}, {n: {} for n in SETS}
            for i, s in enumerate(ss):
                for k in range(int(counts[i])):
                    g2[f"{s}#{k}"] = gt[s]
                    for n in SETS:
                        pp[n][f"{s}#{k}"] = preds[n][s]
            sc = {n: score_competition(g2, pp[n]) for n in SETS}
            for a, b in pairs:
                d[(a, b)].append(100 * (sc[a]["mAP50-95"] - sc[b]["mAP50-95"]))
        pt = {n: score_competition({s: gt[s] for s in ss}, {s: preds[n][s] for s in ss})["mAP50-95"] for n in SETS}
        out[sk] = {"images": len(ss), "scenes": len(by),
                   "pairs": {f"{a}-{b}": {"point_pp": 100 * (pt[a] - pt[b]), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
                                          "pos_frac": float(np.mean(np.array(v) > 0))} for (a, b), v in d.items()}}
        print(sk, json.dumps(out[sk]), flush=True)
    (OUT / "sliceboot.json").write_text(json.dumps(out, indent=1))


def best_overlap(cands, gt_row):
    cls, gx, gy, gw, gh = int(gt_row[0]), *gt_row[1:5]
    same = cands[cands[:, 0] == cls]
    if not len(same):
        return None
    ious = iou_matrix(np.array([[gx, gy, gw, gh]]), same[:, 1:5])[0]
    ok = np.where(ious >= .5)[0]
    if not len(ok):
        return None
    return same[ok[np.argmax(same[ok, 5])]]


def edges(b):
    return np.array([b[1] - b[3] / 2, b[2] - b[4] / 2, b[1] + b[3] / 2, b[2] + b[4] / 2])


def cmd_errcorr(_):
    truth, dims = truth_and_dims()
    raws = {n: {s: np.asarray(v, dtype=float).reshape(-1, 6) for s, v in read(p).items()} for n, p in SETS.items()}
    pairs = [("M_final", "L_final"), ("M_final", "M_best"), ("M_best", "L_best"), ("L_final", "L_best")]
    out = {}
    for a, b in pairs:
        ea, eb, ia, ib, iavg = [], [], [], [], []
        for stem, gts in truth.items():
            for g in gts:
                pa = best_overlap(raws[a][stem][raws[a][stem][:, 5] > .001], g)
                pb = best_overlap(raws[b][stem][raws[b][stem][:, 5] > .001], g)
                if pa is None or pb is None:
                    continue
                ge = edges([0, *g[1:5]])
                sz = np.array([g[3], g[4], g[3], g[4]])
                ea.append((edges(pa) - ge) / sz)
                eb.append((edges(pb) - ge) / sz)
                avg = (edges(pa) + edges(pb)) / 2
                gt = np.array([[g[1], g[2], g[3], g[4]]])
                def iou_e(e):
                    box = np.array([[(e[0] + e[2]) / 2, (e[1] + e[3]) / 2, e[2] - e[0], e[3] - e[1]]])
                    return float(iou_matrix(box, gt)[0, 0])
                ia.append(iou_e(edges(pa))); ib.append(iou_e(edges(pb))); iavg.append(iou_e(avg))
        ea, eb = np.array(ea), np.array(eb)
        ia, ib, iavg = map(np.array, (ia, ib, iavg))
        rho = float(np.corrcoef(ea.ravel(), eb.ravel())[0, 1])
        r = {"n_gt_both_matched": len(ea), "edge_error_corr": rho,
             "rms_rel_err_a": float(np.sqrt((ea ** 2).mean())), "rms_rel_err_b": float(np.sqrt((eb ** 2).mean())),
             "rms_rel_err_avg": float(np.sqrt((((ea + eb) / 2) ** 2).mean())),
             "mean_iou_a": float(ia.mean()), "mean_iou_b": float(ib.mean()), "mean_iou_avgbox": float(iavg.mean()),
             "frac_iou>=.9_a/b/avg": [float((x >= .9).mean()) for x in (ia, ib, iavg)],
             "frac_iou>=.95_a/b/avg": [float((x >= .95).mean()) for x in (ia, ib, iavg)]}
        out[f"{a}|{b}"] = r
        print(a, b, json.dumps(r), flush=True)
    (OUT / "errcorr.json").write_text(json.dumps(out, indent=1))


def cmd_fpkind(_):
    truth, _d = truth_and_dims()
    out = {}
    for name, path in SETS.items():
        raw = read(path)
        cnt = {"tp": 0, "dup_same_class_iou>=.5": 0, "loc_fail_same_class_.1-.5": 0, "class_confusion_other_class_iou>=.5": 0,
               "weak_other_class_.1-.5": 0, "background": 0}
        ngt = sum(len(v) for v in truth.values())
        for stem, gts in truth.items():
            c = np.asarray(raw[stem], dtype=float).reshape(-1, 6)
            c = c[c[:, 5] >= .5]
            g = np.asarray(gts, dtype=float).reshape(-1, 6)
            used = set()
            for row in c[np.argsort(-c[:, 5])]:
                ious = iou_matrix(row[None, 1:5], g[:, 1:5])[0] if len(g) else np.zeros(0)
                same = np.where(g[:, 0] == row[0])[0] if len(g) else np.array([], int)
                free = [j for j in same if ious[j] >= .5 and j not in used]
                if free:
                    used.add(max(free, key=lambda j: ious[j])); cnt["tp"] += 1; continue
                si = ious[same].max() if len(same) else 0
                oth = np.where(g[:, 0] != row[0])[0] if len(g) else np.array([], int)
                oi = ious[oth].max() if len(oth) else 0
                if si >= .5: cnt["dup_same_class_iou>=.5"] += 1
                elif si >= .1: cnt["loc_fail_same_class_.1-.5"] += 1
                elif oi >= .5: cnt["class_confusion_other_class_iou>=.5"] += 1
                elif oi >= .1: cnt["weak_other_class_.1-.5"] += 1
                else: cnt["background"] += 1
        cnt["n_gt"] = ngt
        cnt["missed_gt_at_.5_tau.5"] = ngt - cnt["tp"]
        out[name] = cnt
        print(name, json.dumps(cnt), flush=True)
    (OUT / "fpkind.json").write_text(json.dumps(out, indent=1))


def cmd_floor(_):
    """Is edge error constant in original pixels (label-noise floor) or in network-input pixels (resolution-limited)?"""
    truth, dims = truth_and_dims()
    out = {}
    for name in ("M_final", "L_final"):
        raw = {s: np.asarray(v, dtype=float).reshape(-1, 6) for s, v in read(SETS[name]).items()}
        rows = []
        for stem, gts in truth.items():
            W, H = dims[stem]
            c = raw[stem][raw[stem][:, 5] > .001]
            for g in gts:
                p = best_overlap(c, g)
                if p is None:
                    continue
                e = np.abs(edges(p) - edges([0, *g[1:5]])) * np.array([W, H, W, H])
                size = (g[3] * W * g[4] * H) ** .5
                rows.append((W, size, e.mean(), size * EFFECTIVE_LONG_SIDE / W))
        a = np.array(rows)
        res = {}
        for lo, hi in ((15, 30), (30, 60), (60, 120), (120, 400)):  # bins in ORIGINAL pixels
            r = {}
            for W in (1920, 640):
                m = (a[:, 0] == W) & (a[:, 1] >= lo) & (a[:, 1] < hi)
                if m.sum() >= 15:
                    r[str(W)] = {"n": int(m.sum()), "median_err_orig_px": float(np.median(a[m, 2])),
                                 "median_err_effective_px": float(np.median(a[m, 2] * EFFECTIVE_LONG_SIDE / W)),
                                 "median_err_over_size": float(np.median(a[m, 2] / a[m, 1]))}
            res[f"orig_size_{lo}-{hi}"] = r
        out[name] = res
        print(name, json.dumps(res), flush=True)
    (OUT / "floor.json").write_text(json.dumps(out, indent=1))


def cmd_classsize(_):
    truth, dims = truth_and_dims()
    names = ["person", "boat", "animal", "seat", "sign", "bicycle", "car", "ball", "light", "garbage can", "uav", "tricycle"]
    raw = {s: np.asarray(v, dtype=float).reshape(-1, 6) for s, v in read(SETS["M_final"]).items()}
    out = {}
    for c, name in enumerate(names):
        sizes, hit = [], []
        for stem, gts in truth.items():
            W, H = dims[stem]
            cand = raw[stem][(raw[stem][:, 5] > .001) & (raw[stem][:, 0] == c)]
            for g in gts:
                if int(g[0]) != c:
                    continue
                sizes.append((g[3] * W * g[4] * H) ** .5)
                hit.append(len(cand) > 0 and iou_matrix(np.array([g[1:5]]), cand[:, 1:5]).max() >= .5)
        sz = np.array(sizes)
        out[name] = {"n_gt": len(sz), "median_size_orig_px": float(np.median(sz)), "frac_lt32": float((sz < 32).mean()),
                     "frac_lt96": float((sz < 96).mean()), "pool_recall@.5_M_final": float(np.mean(hit))}
        print(name, out[name], flush=True)
    miss = {"S": 0, "M": 0, "L": 0}
    for stem, gts in truth.items():
        W, H = dims[stem]
        for g in gts:
            cand = raw[stem][(raw[stem][:, 5] > .001) & (raw[stem][:, 0] == g[0])]
            if len(cand) and iou_matrix(np.array([g[1:5]]), cand[:, 1:5]).max() >= .5:
                continue
            sz = (g[3] * W * g[4] * H) ** .5
            miss["S" if sz < 32 else "M" if sz < 96 else "L"] += 1
    out["_pool_misses_at_.5_M_final_by_size"] = miss
    print(miss)
    (OUT / "classsize.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("geom").set_defaults(fn=cmd_geom)
    sub.add_parser("slices").set_defaults(fn=cmd_slices)
    sub.add_parser("fp").set_defaults(fn=cmd_fp)
    sub.add_parser("classsize").set_defaults(fn=cmd_classsize)
    sub.add_parser("floor").set_defaults(fn=cmd_floor)
    sub.add_parser("errcorr").set_defaults(fn=cmd_errcorr)
    sub.add_parser("fpkind").set_defaults(fn=cmd_fpkind)
    sb = sub.add_parser("sliceboot")
    sb.add_argument("--reps", type=int, default=200)
    sb.set_defaults(fn=cmd_sliceboot)
    b = sub.add_parser("boot")
    b.add_argument("--reps", type=int, default=200)
    b.set_defaults(fn=cmd_boot)
    a = ap.parse_args()
    a.fn(a)
