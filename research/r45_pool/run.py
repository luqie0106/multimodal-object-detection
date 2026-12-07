#!/usr/bin/env python3
"""Frozen R45 Final/Best WBF-stream experiments in the R44 V35-V38 H600 pools.

This runner adds one R45 stream at fixed weight 4, applies NMS .70 to that
stream, and retains the frozen WBF .75 and V35-V38 OOF quality heads. It does
not fit heads, read Test1000, or search weights. Run on tx with the existing
fusion environment and repository assets.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import platform
import resource
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

REFERENCE = {
    "V35": 0.59807044,
    "V36": 0.59983360,
    "V37": 0.59947048,
    "V38": 0.60025514,
}
CONTEXT = {
    "V35": ("V30", "ExpandedContext"),
    "V36": ("V32", "TransferExpanded"),
    "V37": ("V32", "ExpandedContext"),
    "V38": ("V28", "TransferExpanded"),
}
THRESHOLDS = (0.50, 0.75, 0.90, 0.95)
R45_WEIGHT = 4.0
R45_NMS = 0.70
WBF_IOU = 0.75


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def save_bank_atomic(E, path: Path, bank) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.gz")
    E.save_bank(tmp, bank)
    os.replace(tmp, path)
    return __import__("hashlib").sha256(path.read_bytes()).hexdigest()


def exact_key(box):
    return (int(box.category), tuple(box.xywh))


def exact_bank_equal(a, b, stems):
    return all([exact_key(x) + (x.confidence,) for x in a[s]] ==
               [exact_key(x) + (x.confidence,) for x in b[s]] for s in stems)


def resource_snapshot():
    snap = {"platform": platform.platform(), "python": platform.python_version(),
            "max_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 if sys.platform == "darwin" else 1)),
            "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "load_average": list(os.getloadavg()) if hasattr(os, "getloadavg") else None}
    try:
        mem = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            if k in ("MemAvailable", "MemFree", "SwapFree"):
                mem[k] = int(v.strip().split()[0])
        snap["memory_kib"] = mem
    except OSError:
        pass
    return snap


def metric_delta(base, arm):
    scalar = ("mAP50-95", "mAP50", "AP50", "AP75", "AP90", "AP95")
    out = {k: 100.0 * (arm[k] - base[k]) for k in scalar if k in base and k in arm}
    out["by_iou"] = {k: 100.0 * (v - base["by_iou"][k]) for k, v in arm["by_iou"].items()}
    out["per_class"] = {}
    for name, row in arm["per_class"].items():
        br = base["per_class"][name]
        out["per_class"][name] = {
            k: 100.0 * (row[k] - br[k]) for k in ("AP50-95", "AP50", "AP75") if k in br and k in row
        }
        out["per_class"][name]["by_iou"] = {
            k: 100.0 * (v - br["by_iou"][k]) for k, v in row["by_iou"].items()
        }
    return out


def stage_quality(E, truth, bank):
    return {s: E.quality(truth[s], bank[s]) for s in truth}


def summarize_coverage(E, truth, stages, candidate_raw, candidate_nms, old_raw, added_final, baseline_final, classes):
    """GT-wise same-class max-IoU coverage; these counts are not one-to-one recall or AP."""
    q = {name: stage_quality(E, truth, bank) for name, bank in stages.items()}
    qr, qn = stage_quality(E, truth, candidate_raw), stage_quality(E, truth, candidate_nms)
    qo = stage_quality(E, truth, old_raw)
    qb, qa = q["top100_baseline"], q["top100_added"]
    report = {"unit": "GT instances covered by at least one same-class box at max IoU; not AP or one-to-one recall",
              "thresholds": {}, "final_top100_gain_lost": {}}
    for t in THRESHOLDS:
        key = f"{t:.2f}"
        uniq = {"raw_candidate_unique_vs_old_input": 0, "after_nms70_unique_vs_old_input": 0,
                "after_wbf_covered": 0, "after_expanded_pool_covered": 0,
                "after_quality_nms90_pre_top100_covered": 0, "after_top100_covered": 0,
                "per_class": {}}
        gain = {"gained": 0, "lost": 0, "per_class_gain_lost": {}}
        stage_names = ("wbf_added", "pool_added", "quality_nms_pre_top100_added", "top100_added")
        survival = {name: 0 for name in stage_names}
        for s, gt in truth.items():
            old, raw, nmsq = qo[s], qr[s], qn[s]
            baseq, addq = qb[s], qa[s]
            for j, g in enumerate(gt):
                cname = classes[int(g.category)]
                c = uniq["per_class"].setdefault(cname, {k: 0 for k in (
                    "raw_candidate_unique_vs_old_input", "after_nms70_unique_vs_old_input",
                    "after_wbf_covered", "after_expanded_pool_covered",
                    "after_quality_nms90_pre_top100_covered", "after_top100_covered")})
                raw_unique = old[j] < t and raw[j] >= t
                nms_unique = old[j] < t and nmsq[j] >= t
                if raw_unique:
                    uniq["raw_candidate_unique_vs_old_input"] += 1
                    c["raw_candidate_unique_vs_old_input"] += 1
                if nms_unique:
                    uniq["after_nms70_unique_vs_old_input"] += 1
                    c["after_nms70_unique_vs_old_input"] += 1
                    for stage, outkey in zip(stage_names, ("after_wbf_covered", "after_expanded_pool_covered",
                                                           "after_quality_nms90_pre_top100_covered", "after_top100_covered")):
                        if q[stage][s][j] >= t:
                            uniq[outkey] += 1
                            c[outkey] += 1
                            survival[stage] += 1
                if addq[j] >= t and baseq[j] < t:
                    gain["gained"] += 1
                    gain["per_class_gain_lost"].setdefault(cname, [0, 0])[0] += 1
                elif baseq[j] >= t and addq[j] < t:
                    gain["lost"] += 1
                    gain["per_class_gain_lost"].setdefault(cname, [0, 0])[1] += 1
        uniq["unique_survival_counts"] = survival
        report["thresholds"][key] = uniq
        report["final_top100_gain_lost"][key] = gain
    return report, q


def prepare_ranked(pool, kinds, r6, r7, head, method, F, nms, submit, valid_box):
    """Mirror rerank_pool and return its pre-top100 rows plus its exact official output."""
    if not pool:
        return [], []
    x = F.pool_features(pool, r6, r7, kinds, method)
    utility = head.predict(x)
    if not __import__("numpy").isfinite(utility).all():
        raise ValueError("Frozen quality head returned nonfinite utility")
    ranked = [F.Box(b.category, b.xywh, float(__import__("numpy").sqrt(
        b.confidence * __import__("numpy").clip(u, .001, 1.0)))) for b, u in zip(pool, utility)]
    after_nms = nms(ranked, .9)
    pretop = sorted((b for b in after_nms if valid_box(b) and b.confidence > F.CUTOFF), key=lambda b: -b.confidence)
    top100 = submit(after_nms, 0)
    reproduced = F.rerank_pool(pool, r6, r7, kinds, head, method)
    if top100 != reproduced:
        raise AssertionError("Independent pre-Top100 reconstruction differs from frozen rerank_pool output")
    return pretop, reproduced


def class_counts(boxes, classes):
    counts = Counter(int(b.category) for b in boxes)
    return {classes[i]: int(counts.get(i, 0)) for i in range(len(classes)) if counts.get(i, 0)}


def row_quality_losses(E, truth, displaced_by_stem, final_bank, classes):
    out = {f"{t:.2f}": {"gt_covered_by_displaced_rows_but_not_added_top100": 0,
                         "per_class": {}} for t in THRESHOLDS}
    for s, rows in displaced_by_stem.items():
        if not rows:
            continue
        by_cls = defaultdict(list)
        for b in rows:
            by_cls[b.category].append(b)
        for t in THRESHOLDS:
            key = f"{t:.2f}"
            qlost = E.quality(truth[s], rows)
            qfinal = E.quality(truth[s], final_bank[s])
            for i, gt in enumerate(truth[s]):
                if qlost[i] >= t and qfinal[i] < t:
                    name = classes[int(gt.category)]
                    out[key]["gt_covered_by_displaced_rows_but_not_added_top100"] += 1
                    out[key]["per_class"][name] = out[key]["per_class"].get(name, 0) + 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path.cwd())
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--versions", default="V35,V36,V37,V38")
    ap.add_argument("--endpoint-root", type=Path, default=Path("/mnt/mmdtraining/r45-large-1616-01"))
    args = ap.parse_args()
    if sys.platform != "linux":
        raise RuntimeError("R45 strong-pool numeric work is authorized on Tianxuan Linux only")
    versions = [v.strip() for v in args.versions.split(",") if v.strip()]
    if not versions or any(v not in CONTEXT for v in versions):
        raise ValueError(f"versions must be a nonempty subset of {sorted(CONTEXT)}")
    root, endpoint_root, output = args.root.resolve(), args.endpoint_root.resolve(), args.output.resolve()
    os.chdir(root)
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(root))

    import joblib
    import numpy as np
    from threadpoolctl import threadpool_limits
    import r15_score as P
    import r38_r39_evaluate as E
    from e05_competition_eval import CLASSES, Box, valid_box
    from postproc_eval import CUTOFF, fuse, submit
    from r9_cpu.d2_rt_duplicates_lib import nms
    from research.r44_production import fusion as F
    from research.r45 import evaluate as Eval

    sys.dont_write_bytecode = True
    recipe, seal = Eval.frozen_assets(root)
    adaptation_path = root / "runs/ops/r44-production/adaptation/report.json"
    adaptation = P.read(adaptation_path)
    if adaptation.get("exit_code") != 0 or adaptation.get("recipe_sha256") != P.sha(root / "research/r44_production/recipes.json"):
        raise ValueError("R44 adaptation report does not match the frozen production recipe")
    if adaptation.get("scene_disjoint") is not True or adaptation.get("folds") != 5:
        raise ValueError("Expected five frozen scene-disjoint OOF folds")
    spec = P.read(root / "mmd_r38_r39_v16.json")
    manifest = Eval.checked(root, spec["manifest"])
    stems = [p.stem for p in Eval.validation_images(manifest, root)]
    if len(stems) != 600 or len(set(stems)) != 600:
        raise ValueError("Expected exactly 600 fixed H600 images")
    truth, _dims = E.truth_inputs(root, spec, stems)
    if len(truth) != len(stems):
        raise ValueError("H600 labels do not cover the fixed image manifest")
    folds = P.read(Eval.checked(root, spec["folds"]))["folds"]
    fold_by_stem = {row["stem"]: j for j, fold in enumerate(folds) for row in fold}
    if len(fold_by_stem) != 600 or set(fold_by_stem) != set(stems):
        raise ValueError("Frozen OOF fold assignment does not cover H600 exactly once")
    records, standard_extras = Eval.source_records(root, spec)
    desc = P.read(root / "research/round8/box_inputs.json")
    desc_by_name = {r["name"]: r for r in desc["banks"]}
    c3_record = {"name": "C3", "path": "runs/ops/r38-c3/endpoint/candidates.json.gz",
                 "sha256": "168e1c920eed4ef801ebb4ce8435debaf43f839ab4abf1fce173bd291466d9cc"}
    adaptation_heads = defaultdict(dict)
    for rec in adaptation["oof_models"]:
        ctx = rec.get("context")
        fold = rec.get("held_fold")
        if ctx in ("V30", "V32") and fold in range(5):
            adaptation_heads[ctx][fold] = rec
    runtime = {
        "python": platform.python_version(), "platform": platform.platform(),
        "numpy": np.__version__, "scikit_learn": __import__("sklearn").__version__,
        "joblib": joblib.__version__, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "numeric_threads": 1, "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "started_unix": time.time(), "root": str(root), "endpoint_root": str(endpoint_root),
    }
    code_files = ("research/r45/evaluate.py", "research/r44_production/fusion.py", "research/r44_production/adapt.py",
                  "r38_r39_evaluate.py", "r38_r39_credit.py", "postproc_eval.py",
                  "r15_score.py", "e05_competition_eval.py", "r9_cpu/d2_rt_duplicates_lib.py")
    code_sha = {rel: P.sha(root / rel) for rel in code_files}
    code_sha["runner"] = P.sha(Path(__file__).resolve())
    atomic_json(output / "run.json", {"schema": "mmd-r45-strong-pool-v1", "versions": versions,
                                       "weight": R45_WEIGHT, "r45_nms": R45_NMS, "wbf_iou": WBF_IOU,
                                       "contexts": {v: CONTEXT[v] for v in versions},
                                       "candidate_root": str(endpoint_root), "recipe_sha256": P.sha(root / "research/r44_production/recipes.json"),
                                       "freeze_sha256": P.sha(root / "runs/ops/r44-production/freeze.json"),
                                       "adaptation_sha256": P.sha(adaptation_path), "code_sha256": code_sha, "runtime": runtime,
                                       "test_reads": 0, "gpu_forwards": 0, "training": False})

    # Bind the experiment to both signed endpoint exports; load one prediction bank at a time below.
    candidate_receipts = {}
    for label, dirname in (("R45Final", "endpoint-final"), ("R45Best", "endpoint-best")):
        folder = endpoint_root / dirname
        candidate_path, report_path = folder / "candidates.json.gz", folder / "report.json"
        report = P.read(report_path)
        if P.sha(candidate_path) != report.get("candidate_sha256"):
            raise ValueError(f"{label} candidate digest differs from its export report")
        candidate_receipts[label] = {"candidate_sha256": P.sha(candidate_path), "report_sha256": P.sha(report_path),
                                     "checkpoint_sha256": report["checkpoint_sha256"],
                                     "checkpoint_selection": report["checkpoint_selection"],
                                     "checkpoint_epoch": report["checkpoint_epoch"], "checkpoint_step": report["checkpoint_step"],
                                     "valid_rows_per_image": report.get("valid_rows_per_image")}
    atomic_json(output / "candidates.json", candidate_receipts)

    def source_records_for(context):
        cfg = recipe["contexts"][context]
        extras = {}
        for name in cfg["additions"]:
            if name in standard_extras:
                extras[name] = standard_extras[name]
            elif name == "Final":
                if name not in desc_by_name:
                    raise ValueError("Frozen R44 Final WBF input record is missing")
                extras[name] = {**desc_by_name[name], "name": name}
            elif name == "C3":
                extras[name] = c3_record
            else:
                raise ValueError(f"No frozen H600 source record for {context}/{name}")
        for rec in [*records, *extras.values()]:
            Eval.checked(root, rec)
        return cfg, extras

    def load_context(context, method):
        cfg, extras = source_records_for(context)
        base_banks = [Eval.load_bank(root, rec, stems) for rec in records]
        weights = [float(r["weight"]) for r in records]
        names = [r["name"] for r in records]
        added_banks = {name: Eval.load_bank(root, rec, stems) for name, rec in extras.items()}
        for name, weight in cfg["additions"].items():
            threshold = cfg["c4_nms"] if name == "C4" else .7
            base_banks.append({s: nms(added_banks[name][s], threshold) for s in stems})
            weights.append(float(weight))
            names.append(name)
        if len(names) != cfg["streams"] - 1 or abs(sum(weights) - cfg["proxy_total_weight"]) > 1e-9:
            raise ValueError(f"Frozen {context} no-Full stream order/weight mismatch")
        r6, r7 = names.index("R6"), names.index("R7")
        fold_heads = {}
        if method == "TransferExpanded":
            for fold, rec in enumerate(spec["heads"]):
                path = Eval.checked(root, rec)
                head = joblib.load(path)
                if getattr(head, "n_features_in_", None) != 32:
                    raise ValueError(f"RealCredit OOF head {fold} must have 32 features")
                fold_heads[fold] = (head, P.sha(path))
        else:
            by_fold = adaptation_heads[context]
            if sorted(by_fold) != list(range(5)):
                raise ValueError(f"Missing frozen {context} ExpandedContext OOF heads")
            for fold, rec in by_fold.items():
                path = Eval.checked(root, rec)
                head = joblib.load(path)
                if getattr(head, "n_features_in_", None) != 35:
                    raise ValueError(f"{context} OOF head {fold} must have 35 features")
                fold_heads[fold] = (head, P.sha(path))
        return {"cfg": cfg, "weights": weights, "names": names, "banks": base_banks,
                "r6": r6, "r7": r7, "heads": fold_heads,
                "c4_90": {s: nms(added_banks["C4"][s], .9) for s in stems},
                "best_70": {s: nms(added_banks["Best"][s], .7) for s in stems},
                "method": method, "context": context}

    def cached_v35_metrics(endpoint_label, fresh_bank, expected_head_sha, candidate_label=None):
        if "V35" not in versions:
            return None
        folder = endpoint_root / ("evaluation-final" if endpoint_label == "R45Final" else "evaluation-best")
        report_path = folder / "report.json"
        cache_path = folder / ("proxy_v35_oof.json.gz" if candidate_label is None else "proxy_v35_plus_lt_wbf.json.gz")
        name = "proxy_v35_oof" if candidate_label is None else "proxy_v35_plus_lt_wbf"
        if not report_path.is_file() or not cache_path.is_file():
            return None
        report = P.read(report_path)
        result = report.get("results", {}).get(name)
        expected_folds = {str(k): v for k, v in expected_head_sha.items()}
        if (report.get("exit_code") != 0 or report.get("candidate_sha256") != candidate_receipts[endpoint_label]["candidate_sha256"]
                or report.get("r44_recipe_sha256") != P.sha(root / "research/r44_production/recipes.json")
                or report.get("r44_freeze_sha256") != P.sha(root / "runs/ops/r44-production/freeze.json")
                or report.get("r44_context_fold_heads") != expected_folds):
            return None
        frozen_source = report.get("source_sha256", {})
        required_source_keys = ("research/r45/evaluate.py", "research/r44_production/fusion.py",
                                "research/r44_production/adapt.py", "r38_r39_evaluate.py",
                                "r38_r39_credit.py", "postproc_eval.py", "r15_score.py")
        if any(frozen_source.get(rel) != code_sha[rel] for rel in required_source_keys):
            return None
        if not result or P.sha(cache_path) != result.get("prediction_sha256"):
            return None
        cached_bank = E.unpack(P.read(cache_path))
        if not exact_bank_equal(fresh_bank, cached_bank, stems):
            return None
        metrics = result.get("metrics")
        if not metrics:
            return None
        Eval.validate_metric_schema(metrics)
        return {"metrics": metrics, "cache_prediction_sha256": result["prediction_sha256"],
                "cache_report_sha256": P.sha(report_path), "reused": True}

    def score_group(version, arm, bank, baseline_metrics, method, metadata, cached=None):
        dest = output / version / arm
        dest.mkdir(parents=True, exist_ok=False)
        started = time.monotonic()
        pred_path = dest / "predictions.json.gz"
        pred_sha = save_bank_atomic(E, pred_path, bank)
        if cached:
            metrics = cached["metrics"]
            score_source = "reused-verified-unified-score"
        else:
            with threadpool_limits(limits=1):
                metrics = E.metrics(truth, bank)
            score_source = "fresh-unified-score"
        result = {"schema": "mmd-r45-strong-pool-group-v1", "version": version, "arm": arm,
                  "context": CONTEXT[version][0], "method": method, "fixed_weight": R45_WEIGHT if arm != "baseline" else None,
                  "baseline_reference_mAP50-95": REFERENCE[version], "metrics": metrics,
                  "baseline_reproduced": arm != "baseline" or abs(metrics["mAP50-95"] - REFERENCE[version]) <= 1e-7,
                  "delta_pp_vs_baseline": None if baseline_metrics is None else metric_delta(baseline_metrics, metrics),
                  "score_source": score_source, "prediction_path": str(pred_path), "prediction_sha256": pred_sha,
                  "candidate": candidate_receipts.get(arm), "head_sha256": metadata["head_sha256"],
                  "source_sha256": metadata["source_sha256"], "runner_sha256": P.sha(Path(__file__).resolve()),
                  "code_sha256": code_sha,
                  "recipe_sha256": P.sha(root / "research/r44_production/recipes.json"),
                  "freeze_sha256": P.sha(root / "runs/ops/r44-production/freeze.json"),
                  "seconds": time.monotonic() - started, "resource": resource_snapshot(),
                  "test_reads": 0, "gpu_forwards": 0}
        if cached:
            result["reused_score_evidence"] = cached
        atomic_json(dest / "result.json", result)
        exit_code = 0 if result["baseline_reproduced"] else 3
        atomic_json(dest / "exit_code.json", {"exit_code": exit_code, "result_sha256": P.sha(dest / "result.json"),
                                               "finished_unix": time.time()})
        return result, exit_code

    try:
        for version in versions:
            context, method = CONTEXT[version]
            model = load_context(context, method)
            base_predictions, base_fused, base_pre, base_pools = {}, {}, {}, {}
            for stem in stems:
                per = [b[stem] for b in model["banks"]]
                fused = fuse(per, WBF_IOU, model["weights"])
                pool, kinds = F.make_pool(fused, model["c4_90"][stem], model["best_70"][stem],
                                          sum(model["weights"]), model["cfg"]["best_weight"])
                head = model["heads"][fold_by_stem[stem]][0]
                pretop, final = prepare_ranked(pool, kinds, per[model["r6"]], per[model["r7"]],
                                               head, method, F, nms, submit, valid_box)
                base_predictions[stem], base_fused[stem], base_pre[stem], base_pools[stem] = final, fused, pretop, pool
            head_hashes = {str(f): sh for f, (_head, sh) in model["heads"].items()}
            source_hashes = {r["name"]: r["sha256"] for r in records}
            cfg, extras = source_records_for(context)
            source_hashes.update({r["name"]: r["sha256"] for r in extras.values()})
            meta = {"head_sha256": head_hashes, "source_sha256": source_hashes}
            baseline_cached = None
            # Final and Best share the same V35 baseline cache; use it only after byte-level scoring-bank equality.
            if version == "V35":
                for cache_label in ("R45Final", "R45Best"):
                    cached = cached_v35_metrics(cache_label, base_predictions, head_hashes)
                    if cached:
                        baseline_cached = cached
                        break
            base_result, code = score_group(version, "baseline", base_predictions, None, method, meta, baseline_cached)
            if code:
                raise SystemExit(code)
            baseline_metrics = base_result["metrics"]

            # The baseline row banks and intermediate stages are retained while each candidate is scored immediately.
            for label in ("R45Final", "R45Best"):
                folder = endpoint_root / ("endpoint-final" if label == "R45Final" else "endpoint-best")
                _candidate_report, raw_bank = Eval.validate_candidate(folder / "candidates.json.gz",
                                                                       folder / "report.json", stems)
                nms_bank = {s: nms(raw_bank[s], R45_NMS) for s in stems}
                added_predictions, added_fused, added_pools, added_pre = {}, {}, {}, {}
                old_raw = {}
                per_image_lines = []
                displaced_by_stem = {}
                aggregate_comp = {"exact_row_counts": {k: Counter() for k in ("retained", "lost", "new")},
                                  "per_class": {k: Counter() for k in ("retained", "lost", "new")},
                                  "pretop_truncated": {"baseline": Counter(), "added": Counter()},
                                  "baseline_rows_displaced_by_added_top100": Counter()}
                for stem in stems:
                    per = [b[stem] for b in model["banks"]]
                    old_raw[stem] = [row for bank0 in per for row in bank0]
                    ww = [*model["weights"], R45_WEIGHT]
                    fused = fuse([*per, nms_bank[stem]], WBF_IOU, ww)
                    pool, kinds = F.make_pool(fused, model["c4_90"][stem], model["best_70"][stem],
                                              sum(ww), model["cfg"]["best_weight"])
                    head = model["heads"][fold_by_stem[stem]][0]
                    pretop, final = prepare_ranked(pool, kinds, per[model["r6"]], per[model["r7"]],
                                                   head, method, F, nms, submit, valid_box)
                    added_predictions[stem], added_fused[stem] = final, fused
                    added_pools[stem], added_pre[stem] = pool, pretop
                    bkeys = {exact_key(b): b for b in base_predictions[stem]}
                    akeys = {exact_key(b): b for b in final}
                    pkeys = {exact_key(b): b for b in pretop}
                    sets = {"retained": bkeys.keys() & akeys.keys(), "lost": bkeys.keys() - akeys.keys(),
                            "new": akeys.keys() - bkeys.keys()}
                    for kind, keys in sets.items():
                        for key in keys:
                            aggregate_comp["exact_row_counts"][kind]["total"] += 1
                            aggregate_comp["per_class"][kind][CLASSES[key[0]]] += 1
                    truncated_base = {exact_key(b): b for b in base_pre[stem] if exact_key(b) not in {exact_key(x) for x in base_predictions[stem]}}
                    truncated_added = {exact_key(b): b for b in pretop if exact_key(b) not in akeys}
                    for b in truncated_base.values():
                        aggregate_comp["pretop_truncated"]["baseline"][CLASSES[b.category]] += 1
                    for b in truncated_added.values():
                        aggregate_comp["pretop_truncated"]["added"][CLASSES[b.category]] += 1
                    displaced = [bkeys[k] for k in bkeys.keys() - akeys.keys() if k in pkeys]
                    displaced_by_stem[stem] = displaced
                    for b in displaced:
                        aggregate_comp["baseline_rows_displaced_by_added_top100"][CLASSES[b.category]] += 1
                    per_image_lines.append({"stem": stem,
                        "exact_rows": {kind: [[cat, *xywh] for cat, xywh in sorted(keys)] for kind, keys in sets.items()},
                        "pretop_count": {"baseline": len(base_pre[stem]), "added": len(pretop)},
                        "top100_count": {"baseline": len(base_predictions[stem]), "added": len(final)},
                        "top100_truncated_per_class": {"baseline": class_counts(truncated_base.values(), CLASSES),
                                                        "added": class_counts(truncated_added.values(), CLASSES)},
                        "baseline_rows_present_in_added_pretop_but_absent_from_added_top100":
                            [[cat, *xywh] for cat, xywh in sorted(bkeys.keys() - akeys.keys()) if (cat, xywh) in pkeys]})

                stage_banks = {
                    "wbf_baseline": base_fused,
                    "pool_baseline": base_pools,
                    "quality_nms_pre_top100_baseline": base_pre,
                    "wbf_added": added_fused,
                    "pool_added": added_pools,
                    "quality_nms_pre_top100_added": added_pre,
                    "top100_added": added_predictions,
                    "top100_baseline": base_predictions,
                }
                # Keep a compact per-image quality/competition receipt rather than duplicating large stage banks.
                coverage, stage_q = summarize_coverage(E, truth, stage_banks, raw_bank, nms_bank,
                                                       old_raw, added_predictions, base_predictions, CLASSES)
                row_loss = row_quality_losses(E, truth, displaced_by_stem, added_predictions, CLASSES)
                dest = output / version / label
                dest.mkdir(parents=True, exist_ok=False)
                with gzip.open(dest / "per_image_competition.jsonl.gz", "wt", encoding="utf-8", compresslevel=6) as stream:
                    for item in per_image_lines:
                        stream.write(json.dumps(item, separators=(",", ":"), allow_nan=False) + "\n")
                raw_q, nms_q, old_q = (stage_quality(E, truth, raw_bank), stage_quality(E, truth, nms_bank),
                                       stage_quality(E, truth, old_raw))
                with gzip.open(dest / "stage_gt_quality.jsonl.gz", "wt", encoding="utf-8", compresslevel=6) as stream:
                    for stem in stems:
                        record = {"stem": stem, "gt_classes": [int(g.category) for g in truth[stem]],
                                  "quality": {name: [float(x) for x in q[stem]] for name, q in stage_q.items()},
                                  "r45_raw": [float(x) for x in raw_q[stem]],
                                  "r45_nms70": [float(x) for x in nms_q[stem]],
                                  "old_input_union": [float(x) for x in old_q[stem]]}
                        stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
                comp = {"interpretation": "Exact category/xywh equality only; coordinate changes appear as lost/new rows and do not establish causal replacement.",
                        "exact_row_counts": {k: dict(v) for k, v in aggregate_comp["exact_row_counts"].items()},
                        "per_class": {k: dict(v) for k, v in aggregate_comp["per_class"].items()},
                        "pretop_truncated_per_class": {k: dict(v) for k, v in aggregate_comp["pretop_truncated"].items()},
                        "baseline_rows_displaced_by_added_top100_per_class": dict(aggregate_comp["baseline_rows_displaced_by_added_top100"]),
                        "displaced_rows_gt_coverage_loss": row_loss}
                # Persist fresh prediction first, then use the pre-scored V35 result only if this exact output matches it.
                pred_path = dest / "predictions.json.gz"
                pred_sha = save_bank_atomic(E, pred_path, added_predictions)
                score_cache = None
                if version == "V35":
                    endpoint_label = label
                    cached = cached_v35_metrics(endpoint_label, added_predictions, head_hashes, label)
                    if cached:
                        score_cache = cached
                with threadpool_limits(limits=1):
                    metrics = score_cache["metrics"] if score_cache else E.metrics(truth, added_predictions)
                result = {"schema": "mmd-r45-strong-pool-group-v1", "version": version, "arm": label,
                          "context": context, "method": method, "fixed_weight": R45_WEIGHT, "r45_nms": R45_NMS,
                          "wbf_iou": WBF_IOU, "baseline_reference_mAP50-95": REFERENCE[version],
                          "baseline_reproduced": True, "baseline_raw_diff": baseline_metrics["mAP50-95"] - REFERENCE[version],
                          "metrics": metrics, "delta_pp_vs_baseline": metric_delta(baseline_metrics, metrics),
                          "score_source": "reused-verified-unified-score" if score_cache else "fresh-unified-score",
                          "prediction_path": str(pred_path), "prediction_sha256": pred_sha,
                          "candidate": candidate_receipts[label], "head_sha256": head_hashes,
                          "source_sha256": source_hashes, "runner_sha256": P.sha(Path(__file__).resolve()),
                          "code_sha256": code_sha,
                          "recipe_sha256": P.sha(root / "research/r44_production/recipes.json"),
                          "freeze_sha256": P.sha(root / "runs/ops/r44-production/freeze.json"),
                          "coverage": coverage, "top100_competition": comp,
                          "per_image_competition_path": str(dest / "per_image_competition.jsonl.gz"),
                          "stage_gt_quality_path": str(dest / "stage_gt_quality.jsonl.gz"),
                          "resource": resource_snapshot(), "test_reads": 0, "gpu_forwards": 0,
                          "seconds": time.time() - runtime["started_unix"]}
                if score_cache:
                    result["reused_score_evidence"] = score_cache
                atomic_json(dest / "result.json", result)
                atomic_json(dest / "exit_code.json", {"exit_code": 0, "result_sha256": P.sha(dest / "result.json"),
                                                       "finished_unix": time.time()})
                print(f"{version}+{label} mAP={metrics['mAP50-95']:.8f} "
                      f"delta={result['delta_pp_vs_baseline']['mAP50-95']:+.5f}pp", flush=True)
                # Release the large per-arm products before the next scoring group.
                del added_fused, added_pools, added_pre, stage_q, raw_bank, nms_bank, raw_q, nms_q, old_q
            del model, base_predictions, base_fused, base_pre, base_pools
    except SystemExit:
        raise
    except Exception as exc:
        atomic_json(output / "failure.json", {"exit_code": 1, "error": repr(exc), "finished_unix": time.time(),
                                               "resource": resource_snapshot()})
        raise
    atomic_json(output / "complete.json", {"exit_code": 0, "finished_unix": time.time(),
                                            "resource": resource_snapshot()})
    print(f"DONE {output}", flush=True)


if __name__ == "__main__":
    main()
