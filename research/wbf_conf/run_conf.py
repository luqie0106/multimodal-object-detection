#!/usr/bin/env python3
"""CPU study: WBF cluster-confidence aggregation x candidate thresholds in the frozen R44 no-Full H600 proxies (V35-V38).

H600 only, cached per-box predictions only, no GPU, no Test1000, no weight/model search, no head refit here.
Order of work (stops on any mismatch):
  1. rebuild the frozen proxy streams and reproduce the recorded baseline score with the library path (postproc_eval.fuse);
  2. rebuild the same baseline with wbf_conf_core (one clustering pass, several confidence types) and require exact row
     equality with the library path, at both levels;
  3. bit-compare the library's other conf_type values with wbf_conf_core on real images;
  4. score the requested (tau, cut, type, level) arms.

Levels: "nohead"  = WBF -> cutoff -> top100 (no quality head).
        "frozen"  = the frozen production path: WBF -> make_pool -> frozen OOF head -> NMS .9 -> top100.
Thresholds: tau = skip_box_thr inside WBF (identical to filtering every stream after NMS, because greedy NMS commutes
with a score floor); cut = final fused-score cutoff before ranking. R6/R7 head witnesses stay unfiltered.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

CONF_TYPES = ("avg", "max_lib", "max_raw", "box_and_model_avg", "absent_model_aware_avg", "arith_mean", "w_mean")
REFERENCE = {"V35": 0.59807044, "V36": 0.59983360, "V37": 0.59947048, "V38": 0.60025514}
TOL = 1e-7
SEED = 20261207  # same scene bootstrap as the teammate r44_boot.py / spatial pool rescore
IDX = {"AP50": 0, "AP75": 5, "AP90": 8, "AP95": 9}
HIT = (0.5, 0.75, 0.9, 0.95)
COVER = (0.75, 0.9, 0.95)
FAMILY = {"RT1400-1024": "RT-DETR", "DEIM-Native-Final": "DEIM", "RF-native-Final": "RF-DETR"}


def family(name):
    return "YOLO" if name.startswith("F1/") else FAMILY.get(name, name)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as s:
        for block in iter(lambda: s.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def key(tau, cut):
    return f"tau{tau:g}|cut{cut:g}"


def main(a: argparse.Namespace) -> None:
    started = time.monotonic()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    root = a.root.resolve(strict=True)
    os.chdir(root)
    sys.path.insert(0, str(root))
    sys.dont_write_bytecode = True

    import joblib
    import numpy as np
    from ensemble_boxes import weighted_boxes_fusion
    from threadpoolctl import threadpool_limits

    import r15_score as P
    import r38_r39_evaluate as E
    import wbf_conf_core as C
    from dfine_bootstrap import Prepared
    from e05_competition_eval import CLASSES, Box, valid_box
    from postproc_eval import CUTOFF, fuse, submit
    from r9_cpu.d2_rt_duplicates_lib import nms
    from r9_cpu.util import arr, same_class_iou
    from research.r44_production import common as R44
    from research.r44_production.fusion import make_pool, rerank_pool
    from research.r45 import evaluate as Eval
    from struct import pack, unpack

    versions = a.versions.split(",")
    types = tuple(a.types.split(","))
    levels = tuple(a.levels.split(","))
    taus = [float(x) for x in a.taus.split(",")]
    cuts = [float(x) for x in a.cuts.split(",")]
    grid = {}  # tau -> sorted cuts; --grid "tau:cut,..." overrides the tau x cut product
    pairs = ([tuple(float(v) for v in p.split(":")) for p in a.grid.split(",")] if a.grid
             else [(t_, c_) for t_ in taus for c_ in cuts])
    for t_, c_ in pairs:
        grid.setdefault(t_, set()).add(c_)
    grid = {t_: sorted(c_) for t_, c_ in sorted(grid.items())}
    if (0.001 not in grid) or (0.001 not in grid[0.001]):
        raise ValueError("the frozen reference setting tau=cut=0.001 must be part of the grid")
    taus = list(grid)
    if any(v not in REFERENCE for v in versions) or any(t not in CONF_TYPES for t in types):
        raise ValueError("bad --versions or --types")
    if any(l not in ("nohead", "frozen") for l in levels):
        raise ValueError("bad --levels")
    f32 = lambda x: unpack("f", pack("f", float(x)))[0]  # noqa: E731  (same float32 rounding as postproc_eval.CUTOFF)
    a.output.mkdir(parents=True, exist_ok=False)

    recipe, _ = Eval.frozen_assets(root)
    adaptation = R44.read(R44.OPS / "adaptation/report.json")
    spec = P.read(root / "mmd_r38_r39_v16.json")
    all_stems = [p.stem for p in Eval.validation_images(Eval.checked(root, spec["manifest"]), root)]
    if len(all_stems) != 600 or len(set(all_stems)) != 600:
        raise ValueError("Expected the pinned 600-image H600 manifest")
    stems = all_stems[:a.limit] if a.limit else all_stems
    folds = P.read(Eval.checked(root, spec["folds"]))["folds"]
    fold_by_stem = {r["stem"]: i for i, rows in enumerate(folds) for r in rows}
    scene = {r["stem"]: r["scene"] for rows in folds for r in rows}
    truth_all, _ = E.truth_inputs(root, spec, all_stems)
    truth = {s: truth_all[s] for s in stems}
    gt_arr = {s: arr(truth[s]) for s in stems}

    base_records, extras = Eval.source_records(root, spec)
    weights = [float(r["weight"]) for r in base_records]
    base_names = [r["name"] for r in base_records]
    r6_i, r7_i = (base_names.index(n) for n in spec["witnesses"])
    desc = P.read(root / "research/round8/box_inputs.json")
    final_record = {**next(r for r in desc["banks"] if r["name"] == "Final"), "name": "Final"}
    c3_record = {"name": "C3", "path": "runs/ops/r38-c3/endpoint/candidates.json.gz",
                 "sha256": "168e1c920eed4ef801ebb4ce8435debaf43f839ab4abf1fce173bd291466d9cc"}
    sub = lambda bank: {s: bank[s] for s in stems}  # noqa: E731  (caches must be loaded for all 600 stems)
    with threadpool_limits(limits=1):
        base_banks = [sub(Eval.load_bank(root, r, all_stems)) for r in base_records]
        src = {"Best": sub(Eval.load_bank(root, extras["Best"], all_stems)),
               "C4": sub(Eval.load_bank(root, extras["C4"], all_stems)),
               "C3": sub(Eval.load_bank(root, c3_record, all_stems)),
               "Final": sub(Eval.load_bank(root, final_record, all_stems))}
    c4_90 = {s: nms(src["C4"][s], .9) for s in stems}
    best_70 = {s: nms(src["Best"][s], .7) for s in stems}
    heads35 = {}
    for context in ("V30", "V32"):
        recs = {r["held_fold"]: r for r in adaptation["oof_models"] if r.get("context") == context}
        heads35[context] = {f: joblib.load(Eval.checked(root, r)) for f, r in recs.items()}
    heads32 = [joblib.load(Eval.checked(root, r)) for r in spec["heads"]]
    print(f"loaded sources in {time.monotonic() - started:.0f}s", flush=True)

    cases = R44.cases(recipe)
    scenes = sorted({scene[s] for s in stems})
    sid = np.array([scenes.index(scene[s]) for s in stems])
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(len(scenes), np.full(len(scenes), 1 / len(scenes)), size=a.draws)[:, sid]
    ones = np.ones(len(stems), np.int64)

    report = {"schema": "mmd-wbf-conf-threshold-v1", "scope": "H600 only; cached per-box predictions; frozen heads; no refit; "
              "no Test1000/GPU/weight search", "args": {k: str(v) for k, v in vars(a).items()},
              "bootstrap": {"scenes": len(scenes), "draws": a.draws, "seed": SEED}, "versions": {}}

    def write_report():
        P.write(a.output / "score.json", report)

    for version in versions:
        v0 = time.monotonic()
        case = cases[version]
        context, method = case["base_version"], case["method"]
        names = base_names + list(case["additions"])
        fam = [family(n) for n in names]
        families = sorted(set(fam))
        total_w = float(sum(weights) + sum(float(w) for w in case["additions"].values()))
        if abs(total_w - float(case["proxy_total_weight"])) > 1e-8 or len(names) != case["streams"] - 1:
            raise ValueError(f"Frozen {version} no-Full stream/weight contract changed")
        best_w = float(case["best_weight"])
        added = {s: [nms(src[n][s], case["c4_nms"] if n == "C4" else .7) for n in case["additions"]] for s in stems}
        ww = weights + [float(w) for w in case["additions"].values()]

        def streams(stem):
            return [b[stem] for b in base_banks] + added[stem]

        def head_for(stem):
            return heads32[fold_by_stem[stem]] if method == "TransferExpanded" else heads35[context][fold_by_stem[stem]]

        # independent single-family detections at IoU>=.75 (unfiltered caches), per GT
        indep = {f: {} for f in families}
        for s in stems:
            per = streams(s)
            for f in families:
                rows = [b for i, m in enumerate(per) if fam[i] == f for b in m]
                m_ = same_class_iou(truth[s], rows)
                indep[f][s] = (m_.max(0) >= .75) if m_.size else np.zeros(len(truth[s]), bool)
        n_gt = sum(len(truth[s]) for s in stems)
        any_ind = {s: np.any([indep[f][s] for f in families], axis=0) if len(truth[s]) else np.zeros(0, bool) for s in stems}
        uniq_ind = {s: (np.sum([indep[f][s] for f in families], axis=0) == 1) if len(truth[s]) else np.zeros(0, bool) for s in stems}

        # ---- step 1: frozen baseline through the library path
        lib_none, lib_head = {}, {}
        for s in stems:
            per = streams(s)
            fused = fuse(per, .75, ww)
            lib_none[s] = submit(fused, 0)
            pool, kinds = make_pool(fused, c4_90[s], best_70[s], total_w, best_w)
            lib_head[s] = rerank_pool(pool, per[r6_i], per[r7_i], kinds, head_for(s), method)
        with threadpool_limits(limits=1):
            lib_m = E.metrics(truth, lib_head)
        diff = lib_m["mAP50-95"] - REFERENCE[version]
        rec = {"context": context, "method": method, "stream_names": names, "stream_weights": ww,
               "reference_mAP": REFERENCE[version], "baseline_raw_diff": diff,
               "baseline_reproduced": bool(a.limit) or abs(diff) <= TOL, "arms": {}}
        report["versions"][version] = rec
        write_report()
        print(f"{version} frozen baseline {100 * lib_m['mAP50-95']:.6f}% ref {100 * REFERENCE[version]:.6f}% diff {diff:+.2e}"
              + (" (smoke subset: reference check skipped)" if a.limit else ""), flush=True)
        if not a.limit and abs(diff) > TOL:
            raise SystemExit(f"{version} frozen baseline not reproduced; stopping")

        # ---- helpers for one (tau, cut) pass
        def sig(rows):
            return [(b.category, b.xywh, b.confidence) for b in rows]

        def one_stem(stem, tau, wants):
            per = streams(stem)
            boxes = [[[min(max(v, 0.0), 1.0) for v in b.xyxy] for b in m] for m in per]
            scores = [[b.confidence for b in m] for m in per]
            labels = [[b.category for b in m] for m in per]
            clusters, w = C.cluster(boxes, scores, labels, ww, .75, float(tau))
            agg = C.aggregate(clusters, w, wants)
            out = {}
            for t in wants:
                g = agg[t]
                rows = [Box(int(l), ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1), min(float(sc), 1.0))
                        for (x1, y1, x2, y2), sc, l in zip(g["coords"], g["conf"], g["labels"])]
                out[t] = (rows, list(zip(g["n_streams"].tolist(), g["stream_mask"].tolist())), per, boxes, scores, labels)
            return out

        def rank_nohead(rows, sup, cut):
            kept = [(b, s_) for b, s_ in zip(rows, sup) if b.confidence > cut and valid_box(b)]
            kept.sort(key=lambda p: -p[0].confidence)
            kept = kept[:100]
            return [b for b, _ in kept], [s_ for _, s_ in kept]

        def rank_frozen(stem, rows, sup, per, cut):
            sel = [(b, s_) for b, s_ in zip(rows, sup) if b.confidence > cut]
            pool, kinds = make_pool([b for b, _ in sel], c4_90[stem], best_70[stem], total_w, best_w)
            ranked = rerank_pool(pool, per[r6_i], per[r7_i], kinds, head_for(stem), method)
            by_key = {(b.category, b.xywh): s_ for b, s_ in sel}
            return ranked, [by_key.get((b.category, b.xywh), (0, 0)) for b in ranked]

        # ---- steps 2 and 3: exact equality with the library path, bit checks of the other library types
        checks = {"equal_nohead": True, "equal_frozen": True, "library_types_bit_equal": {}}
        lib_types = {"max_lib": "max", "box_and_model_avg": "box_and_model_avg", "absent_model_aware_avg": "absent_model_aware_avg"}
        for n_, stem in enumerate(stems):
            o = one_stem(stem, .001, ("avg", *lib_types))
            rows, sup, per, boxes, scores, labels = o["avg"]
            r1, _ = rank_nohead(rows, sup, CUTOFF)
            r2, _ = rank_frozen(stem, rows, sup, per, CUTOFF)
            checks["equal_nohead"] &= sig(r1) == sig(lib_none[stem])
            checks["equal_frozen"] &= sig(r2) == sig(lib_head[stem])
            if n_ < a.bit_images:
                for t, lib in lib_types.items():
                    fb, fs, fl = weighted_boxes_fusion(boxes, scores, labels, weights=ww, iou_thr=.75, skip_box_thr=.001, conf_type=lib)
                    ok = (len(fs) == len(o[t][0]) and all(
                        b.category == int(l) and b.confidence == min(float(sc), 1.0)
                        and b.xywh == ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
                        for b, ((x1, y1, x2, y2), sc, l) in zip(o[t][0], zip(fb, fs, fl))))
                    checks["library_types_bit_equal"][t] = checks["library_types_bit_equal"].get(t, True) and bool(ok)
        rec["checks"] = checks
        write_report()
        print(f"{version} checks {json.dumps(checks)}", flush=True)
        if not (checks["equal_nohead"] and checks["equal_frozen"] and all(checks["library_types_bit_equal"].values())):
            raise SystemExit(f"{version} wbf_conf_core disagrees with the library path; stopping")

        # ---- step 4: arms
        results = {}  # (level, tau, cut, type) -> dict(preds, sup, stats)

        def collect(tau, cut_list):
            wants = tuple(dict.fromkeys(("avg", *types)))
            acc = {(l, c, t): ({}, {}) for l in levels for c in cut_list for t in wants}
            dist = {(c, t): [] for c in cut_list for t in wants}
            dist_s = {(c, t): [] for c in cut_list for t in wants}
            dist_m = {(c, t): [] for c in cut_list for t in wants}
            ncl = {(c, t): [0, 0] for c in cut_list for t in wants}
            for stem in stems:
                o = one_stem(stem, tau, wants)
                for t in wants:
                    rows, sup, per, _, _, _ = o[t]
                    conf = np.array([b.confidence for b in rows], np.float32)
                    for c in cut_list:
                        cut = f32(c)
                        mask = conf > cut
                        single = np.array([s_[0] == 1 for s_ in sup], bool)
                        dist[(c, t)].append(conf[mask])
                        dist_s[(c, t)].append(conf[mask & single])
                        dist_m[(c, t)].append(conf[mask & ~single])
                        ncl[(c, t)][0] += int(mask.sum())
                        ncl[(c, t)][1] += int((mask & single).sum())
                        for l in levels:
                            r_, s_ = rank_nohead(rows, sup, cut) if l == "nohead" else rank_frozen(stem, rows, sup, per, cut)
                            acc[(l, c, t)][0][stem], acc[(l, c, t)][1][stem] = r_, s_
            return acc, (dist, dist_s, dist_m), ncl, wants

        def mechanism(preds, sup):
            per_bucket = {"single": [0, 0, 0, 0, 0], "multi": [0, 0, 0, 0, 0], "native": [0, 0, 0, 0, 0]}
            fam_rows = {f: [0, 0] for f in families}
            gt_best, sat, conf100 = {}, 0, []
            for stem, rows in preds.items():
                m_ = same_class_iou(truth[stem], rows)
                best_p = m_.max(1) if m_.size else np.zeros(len(rows))
                gt_best[stem] = m_.max(0) if m_.size else np.zeros(len(truth[stem]))
                if len(rows) == 100:
                    sat += 1
                    conf100.append(rows[-1].confidence)
                for (n, mask), bp in zip(sup[stem], best_p):
                    bk = "native" if n == 0 else ("single" if n == 1 else "multi")
                    pb = per_bucket[bk]
                    pb[0] += 1
                    for j, t_ in enumerate((.5, .75, .9, .95)):
                        pb[1 + j] += int(bp >= t_)
                    if n:
                        for f in {fam[i] for i in range(len(names)) if mask >> i & 1}:
                            fam_rows[f][0] += 1
                            fam_rows[f][1] += int(bp >= .75)
            retained = {"any": [0, 0], "unique": [0, 0], **{f: [0, 0] for f in families}}
            for stem in preds:
                got = gt_best[stem] >= .75
                for name_, flag in (("any", any_ind[stem]), ("unique", uniq_ind[stem]), *((f, indep[f][stem]) for f in families)):
                    retained[name_][0] += int(flag.sum())
                    retained[name_][1] += int((flag & got).sum())
            return {"top100_rows": sum(len(r) for r in preds.values()), "saturated_images": sat,
                    "median_conf_at_rank100": float(np.median(conf100)) if conf100 else None,
                    "bucket_rows_tp50_tp75_tp90_tp95": per_bucket, "family_supported_rows_tp75": fam_rows,
                    "independent_gt_retention_[n_independent,n_retained_in_top100]": retained,
                    "gt_total": n_gt}, gt_best

        def coverage(base_best, other_best):
            out = {}
            for t in COVER:
                nh = lh = bc = ac = 0
                for stem in base_best:
                    bh, oh = base_best[stem] >= t, other_best[stem] >= t
                    nh += int((~bh & oh).sum())
                    lh += int((bh & ~oh).sum())
                    bc += int(bh.sum())
                    ac += int(oh.sum())
                out[str(t)] = {"new_top100_hits": nh, "lost_top100_hits": lh, "base_covered": bc, "arm_covered": ac}
            return out

        for tau in taus:
            t0 = time.monotonic()
            cut_list = grid[tau]
            acc, (dist, dist_s, dist_m), ncl, wants = collect(tau, cut_list)
            print(f"{version} tau={tau:g} cuts={cut_list}: clustered and ranked in {time.monotonic() - t0:.0f}s "
                  f"rss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024}MiB", flush=True)
            for c in cut_list:
                for l in levels:
                    for t in wants:
                        results[(l, tau, c, t)] = {"preds": acc[(l, c, t)][0], "sup": acc[(l, c, t)][1],
                                                  "dist": np.concatenate(dist[(c, t)]), "ncl": ncl[(c, t)],
                                                  "dist_s": np.concatenate(dist_s[(c, t)]),
                                                  "dist_m": np.concatenate(dist_m[(c, t)])}
            del acc
            # frozen reference arm exists only when tau=.001/cut=.001 is requested
            for l in levels:
                ref_key = (l, .001, .001, "avg")
                if ref_key not in results:
                    continue
            # score this tau's arms
            for c in cut_list:
                for l in levels:
                    for t in wants:
                        if t not in types and t != "avg":
                            continue
                        k = (l, tau, c, t)
                        r = results[k]
                        # alias identical-to-avg arms
                        avg_r = results[(l, tau, c, "avg")]
                        alias = (t != "avg" and all(sig(r["preds"][s]) == sig(avg_r["preds"][s]) for s in stems))
                        if alias:
                            r["alias_of_avg"] = True
                            continue
                        with threadpool_limits(limits=1):
                            r["metrics"] = E.metrics(truth, r["preds"])
                        r["mech"], r["gt_best"] = mechanism(r["preds"], r["sup"])
                        r["prepared"] = Prepared(r["preds"], truth, stems)
                        r["point"] = r["prepared"].evaluate(ones)
                        r["dv"] = np.array([r["prepared"].evaluate(d) for d in draws])
                        if a.save_predictions:
                            E.save_bank(a.output / f"{version}-{l}-{t}-{key(tau, c)}.json.gz", r["preds"])
                        print(f"{version} {l:6s} {t:22s} {key(tau, c)}: {100 * r['metrics']['mAP50-95']:.4f}%", flush=True)
            write_arms(rec, version, results, taus, cuts, levels, types, P, np, C, coverage, key)
            report["versions"][version]["seconds_so_far"] = time.monotonic() - v0
            write_report()
            # release the heavy per-arm structures of this tau (keep the frozen reference and the same-setting avg arms' stats)
            for k in list(results):
                if k[1] == tau and not (k[1] == .001 and k[2] == .001):
                    results[k] = {kk: vv for kk, vv in results[k].items() if kk in ("dv", "point", "metrics", "gt_best", "mech", "alias_of_avg", "dist", "ncl")}
                    results[k].pop("dist", None)
        rec["seconds"] = time.monotonic() - v0
        write_report()
        print(f"{version} done in {rec['seconds']:.0f}s", flush=True)

    report["runtime"] = {"seconds": time.monotonic() - started, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                         "exit_code": 0}
    write_report()
    P.write(a.output / "complete.json", {"exit_code": 0, "score_sha256": sha(a.output / "score.json"), **report["runtime"]})
    print("DONE", flush=True)


def write_arms(rec, version, results, taus, cuts, levels, types, P, np, C, coverage, key):
    """Fill rec['arms'] for every scored arm; compare with the frozen reference and with avg at the same setting."""
    def stat(x, y, name):
        i = IDX.get(name)
        f = (lambda v: v.mean(1)) if name == "mAP50-95" else (lambda v: v[:, i])
        pf = (lambda v: v.mean()) if name == "mAP50-95" else (lambda v: v[i])
        lo, hi = np.percentile(100 * (f(x["dv"]) - f(y["dv"])), [2.5, 97.5])
        return {"delta_pp": 100 * float(pf(x["point"]) - pf(y["point"])), "ci95_pp": [float(lo), float(hi)]}

    for (l, tau, c, t), r in results.items():
        if "metrics" not in r and not r.get("alias_of_avg"):
            continue
        name = f"{version}|{l}|{t}|{key(tau, c)}"
        if name in rec["arms"]:
            continue
        src = results[(l, tau, c, "avg")] if r.get("alias_of_avg") else r
        out = {"level": l, "conf_type": t, "tau": tau, "cut": c, "alias_of_avg": bool(r.get("alias_of_avg"))}
        if "metrics" in src:
            out["metrics"] = {k: src["metrics"][k] for k in P.KEYS}
            out["per_class_AP50-95"] = {k: v["AP50-95"] for k, v in src["metrics"]["per_class"].items()}
            out["mechanism"] = src["mech"]
        if "dist" in r:
            d = r["dist"]
            qs = lambda x: [float(np.quantile(x, q)) for q in (.5, .9, .99)] if len(x) else None  # noqa: E731
            out["clusters_above_cut"] = {"total": r["ncl"][0], "single_stream": r["ncl"][1],
                                         "conf_quantiles_.5_.9_.99": qs(d),
                                         "single_stream_conf_quantiles_.5_.9_.99": qs(r["dist_s"]),
                                         "multi_stream_conf_quantiles_.5_.9_.99": qs(r["dist_m"])}
        ref = results.get(("frozen" if l == "frozen" else l, .001, .001, "avg"))
        if ref is not None and "dv" in src and "dv" in ref:
            out["vs_frozen_avg_tau.001_cut.001"] = {k: stat(src, ref, k) for k in ("mAP50-95", *IDX)}
            out["top100_gt_coverage_vs_frozen_avg"] = coverage(ref["gt_best"], src["gt_best"])
            out["per_class_delta_pp_vs_frozen_avg"] = {k: 100 * (src["metrics"]["per_class"][k]["AP50-95"] - ref["metrics"]["per_class"][k]["AP50-95"])
                                                       for k in src["metrics"]["per_class"]}
        same = results.get((l, tau, c, "avg"))
        if same is not None and "dv" in same and "dv" in src and t != "avg":
            out["vs_avg_same_setting"] = {k: stat(src, same, k) for k in ("mAP50-95", *IDX)}
        rec["arms"][name] = out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--versions", default="V36,V38")
    ap.add_argument("--types", default=",".join(CONF_TYPES))
    ap.add_argument("--levels", default="nohead,frozen")
    ap.add_argument("--taus", default="0.001", help="skip_box_thr inside WBF (== per-stream floor)")
    ap.add_argument("--cuts", default="0.001", help="final fused-score cutoff before ranking")
    ap.add_argument("--grid", default="", help="explicit 'tau:cut,tau:cut' pairs; overrides --taus x --cuts")
    ap.add_argument("--draws", type=int, default=600)
    ap.add_argument("--limit", type=int, default=0, help="smoke: first N stems; skips the reference check")
    ap.add_argument("--bit-images", type=int, default=25)
    ap.add_argument("--save-predictions", action="store_true")
    ap.add_argument("--output", type=Path, required=True)
    main(ap.parse_args())
