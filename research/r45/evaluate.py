"""Fixed H600 evaluation of an LT-DETR ConvNeXt native candidate cache.

The experiment reuses the frozen R44 V30 no-Full proxy and its scene-fold
heads. It reports fixed WBF add4, the kind-independent TransferExpanded
native-candidate path, and the V35 ExpandedContext path where LT-DETR enters
through WBF. It does not fit heads, read Test1000, or select fusion weights.

Example (Windows fusion environment):
  python -B research/r45/evaluate.py --candidates runs/research/mmd-r45/lt-large/h600/candidates.json.gz --output runs/research/mmd-r45/lt-large/evaluation --asset-root .
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from importlib.metadata import version
import json
import os
from pathlib import Path, PureWindowsPath
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import r15_score as P
import r38_r39_evaluate as E
from e05_competition_eval import CLASSES, valid_box, validation_images


DEFAULT_SPEC = ROOT / "mmd_r38_r39_v16.json"
RECIPE = ROOT / "research/r44_production/recipes.json"
ADAPTATION = ROOT / "runs/ops/r44-production/adaptation/report.json"
BOX_INPUTS = ROOT / "research/round8/box_inputs.json"
C4 = {
    "name": "C4",
    "path": "runs/incoming/r43-c4/endpoint/candidates.json.gz",
    "sha256": "875e5e7a9f569e150c9606fedb6a87e922781157d28b7b8150b2d7eb4d183e08",
}
CONTEXT = "V30"
WEIGHT = 4.0
THRESHOLDS = (0.5, 0.75, 0.9, 0.95)


def checked(root: Path, record: dict) -> Path:
    raw = record["path"]
    windows = PureWindowsPath(raw)
    # Historical R44 receipts retain their original Windows locations and hashes.
    # Relocate only assets under the known repository, never guess by basename.
    if windows.is_absolute() and os.name != "nt":
        parts = windows.parts
        anchors = [i for i in range(len(parts) - 2)
                   if tuple(p.lower() for p in parts[i:i + 3]) == ("projects", "mmd", "runs")]
        if len(anchors) != 1 or ".." in parts:
            raise ValueError(f"Cannot relocate Windows asset outside projects/mmd/runs: {raw}")
        path = Path(*parts[anchors[0] + 2:])
    else:
        path = Path(raw.replace("\\", "/"))
    if not path.is_absolute():
        path = root / path
    if P.sha(path) != record["sha256"]:
        raise ValueError(f"Asset SHA256 mismatch: {path}")
    return path


def frozen_assets(root: Path):
    """R44's frozen() checks with portable paths; never rewrite the sealed sources."""
    seal = P.read(root / "runs/ops/r44-production/freeze.json")
    recipe_path = checked(root, {"path": "research/r44_production/recipes.json",
                                 "sha256": seal["recipe_sha256"]})
    for path, sha256 in seal["sources"].items():
        checked(root, {"path": path, "sha256": sha256})
    adaptation = P.read(root / "runs/ops/r44-production/adaptation/report.json")
    if adaptation["exit_code"] != 0 or adaptation["recipe_sha256"] != seal["recipe_sha256"]:
        raise ValueError("R44 adaptation does not match the frozen recipe")
    checked(root, {"path": "research/r44_production/adapt.py", "sha256": adaptation["source_sha256"]})
    checked(root, {"path": "research/r44_production/fusion.py", "sha256": adaptation["feature_source_sha256"]})
    return P.read(recipe_path), seal


def validate_candidate(path: Path, report_path: Path, stems: list[str]):
    report = P.read(report_path)
    required = ("split", "training_images", "candidate_sha256", "checkpoint_sha256",
                "identity", "classes", "images", "image_stems", "h600_training_overlap",
                "candidate_contract", "raw_pairs_per_image", "checkpoint_selection",
                "checkpoint_epoch", "checkpoint_step", "total_optimizer_steps")
    if any(key not in report for key in required):
        raise ValueError("LT-DETR H600 report is missing required identity/contract fields")
    if (report["split"] != "H600" or report["training_images"] != 1400
            or report["h600_training_overlap"] is not False
            or report["raw_pairs_per_image"] != 3600
            or report["total_optimizer_steps"] != 6300):
        raise ValueError("Expected a Train1400 checkpoint with no H600 training overlap")
    if (report["images"] != len(stems) or report["classes"] != list(CLASSES)
            or report["image_stems"] != stems):
        raise ValueError("LT-DETR class order or H600 manifest order differs")
    for key in ("candidate_sha256", "checkpoint_sha256"):
        if not isinstance(report[key], str) or not re.fullmatch(r"[0-9a-f]{64}", report[key]):
            raise ValueError(f"Invalid/missing {key}")
    if P.sha(path) != report["candidate_sha256"]:
        raise ValueError("LT-DETR candidate SHA256 differs from report.json")
    if report["checkpoint_selection"] not in ("fixed-final72", "h600-selected-best"):
        raise ValueError("Unknown checkpoint selection policy")
    epoch, step = report["checkpoint_epoch"], report["checkpoint_step"]
    if (isinstance(epoch, bool) or not isinstance(epoch, (int, float))
            or not 0 < epoch <= 72 or isinstance(step, bool) or not isinstance(step, int)
            or not 0 < step <= 6300):
        raise ValueError("Checkpoint epoch/step is outside the fixed 72 epoch schedule")
    if report["checkpoint_selection"] == "fixed-final72" and (epoch != 72 or step != 6300):
        raise ValueError("fixed-final72 must identify epoch 72 / optimizer step 6300")
    contract = report["candidate_contract"]
    if (contract.get("input_size") != [1024, 1024]
            or contract.get("weights") != "native exported EMA"
            or not contract.get("normalization")
            or contract.get("coordinates") != "clipped-original-normalized-cxcywh"
            or contract.get("nms") is not False):
        raise ValueError("Expected raw RGB1024 EMA candidates in original normalized cxcywh")
    # Preserve all 300 queries for each of 12 classes. There is no score
    # threshold, flattened top-K, NMS, or truncation at the cache boundary.
    bank = P.read_candidate_rows(path, stems, max_rows=3600)
    counts = {len(rows) for rows in bank.values()}
    if any(n > 3600 or n % len(CLASSES) for n in counts):
        raise ValueError(f"Clipped valid row counts must be multiples of 12 up to 3600, got {sorted(counts)}")
    declared_counts = report.get("valid_rows_per_image")
    if declared_counts is not None:
        if declared_counts != {s: len(bank[s]) for s in stems}:
            raise ValueError("Per-image valid row counts differ from candidates.json.gz")
    return report, bank


def load_bank(root: Path, record: dict, stems: list[str]):
    raw = P.read(checked(root, record))
    for key in record.get("selector", "").replace("\\", ".").split("."):
        if key:
            raw = raw[key]
    if set(raw) != set(stems):
        raise ValueError(f"H600 source coverage differs: {record['path']}")
    rows = E.unpack(raw)
    bank = {s: rows[s] for s in stems}
    if record.get("nms") is not None:
        from r9_cpu.d2_rt_duplicates_lib import nms
        bank = {s: nms(bank[s], float(record["nms"])) for s in stems}
    return bank


def source_records(root: Path, spec: dict):
    records = E.baseline_streams(spec)
    description = P.read(BOX_INPUTS)
    best = next((r for r in description["banks"] if r["name"] == "Best"), None)
    if best is None:
        raise ValueError("Frozen Best H600 candidate source is missing")
    best = {**best, "name": "Best"}
    for record in [*records, best, C4]:
        checked(root, record)
    return records, {"Best": best, "C4": C4}


def add_native_rows(rows, kinds, bank, total_weight):
    """Append LT raw candidates to a kind-independent 32-D transfer pool."""
    from e05_competition_eval import Box
    from postproc_eval import CUTOFF

    additions = [Box(b.category, b.xywh, b.confidence * WEIGHT / total_weight)
                 for b in bank if valid_box(b) and b.confidence > CUTOFF]
    pairs = [(b, int(k)) for b, k in zip(rows, kinds)] + [(b, -1) for b in additions]
    pairs.sort(key=lambda pair: -pair[0].confidence)
    result, result_kinds, seen = [], [], set()
    for box, kind in pairs:
        key = (box.category, box.xywh)
        if key in seen:
            continue
        seen.add(key)
        result.append(box)
        result_kinds.append(kind)
    return result, result_kinds


def top300(bank):
    return {s: sorted(rows, key=lambda b: -b.confidence)[:300] for s, rows in bank.items()}


def validate_metric_schema(metrics):
    required = ("mAP50-95", "AP50", "AP75", "AP90", "AP95", "per_class")
    if any(key not in metrics for key in required):
        raise ValueError(f"Unified scorer omitted required fields: {required}")
    if set(metrics["per_class"]) != set(CLASSES):
        raise ValueError("Unified scorer did not return all 12 classes")
    for name, row in metrics["per_class"].items():
        if any(key not in row for key in ("AP50-95", "AP50", "AP75", "by_iou")):
            raise ValueError(f"Unified scorer omitted per-class AP values for {name}")
        if "0.90" not in row["by_iou"] or "0.95" not in row["by_iou"]:
            raise ValueError(f"Unified scorer omitted AP90/AP95 for {name}")
    return metrics


def preflight(args):
    """Verify frozen H600 assets and model-head schemas without fusion/AP."""
    started = time.monotonic()
    import gc
    import joblib
    from threadpoolctl import threadpool_limits

    root = args.asset_root.resolve()
    os.chdir(root)
    if version("scikit-learn") != "1.7.2":
        raise RuntimeError("Frozen RealCredit heads require scikit-learn 1.7.2")
    spec = P.read(args.baseline_spec)
    verified = E.check_assets(root, spec)
    stems = [p.stem for p in validation_images(checked(root, spec["manifest"]), Path("."))]
    if len(stems) != 600 or len(set(stems)) != 600:
        raise ValueError("Expected the fixed 600-image H600 manifest")
    truth, _dims = E.truth_inputs(root, spec, stems)
    recipe, seal = frozen_assets(root)
    if recipe["contexts"][CONTEXT]["additions"] != {"Best": 4, "C4": 4}:
        raise ValueError("Frozen V30 proxy composition changed")
    adaptation = P.read(ADAPTATION)
    if adaptation.get("exit_code") != 0 or adaptation.get("recipe_sha256") != P.sha(RECIPE):
        raise ValueError("V35 adaptation report does not match the frozen R44 recipe")
    if adaptation.get("scene_disjoint") is not True or adaptation.get("folds") != 5:
        raise ValueError("Expected five scene-disjoint V30 OOF heads")
    by_fold = {r["held_fold"]: r for r in adaptation["oof_models"] if r["context"] == CONTEXT}
    if sorted(by_fold) != list(range(5)):
        raise ValueError("V30 OOF head manifest is incomplete")
    head_shapes = {"V30_ExpandedContext": {}, "RealCredit": {}}
    for fold, rec in by_fold.items():
        path = checked(root, rec)
        model = joblib.load(path)
        if getattr(model, "n_features_in_", None) != 35 or rec.get("n_features") != 35:
            raise ValueError(f"V35 OOF head schema mismatch at fold {fold}")
        head_shapes["V30_ExpandedContext"][str(fold)] = P.sha(path)
        del model
    for fold, rec in enumerate(spec["heads"]):
        path = checked(root, rec)
        model = joblib.load(path)
        if getattr(model, "n_features_in_", None) != 32:
            raise ValueError(f"RealCredit head schema mismatch at fold {fold}")
        head_shapes["RealCredit"][str(fold)] = P.sha(path)
        del model
    folds = P.read(checked(root, spec["folds"]))["folds"]
    fold_id = {r["stem"]: j for j, fold in enumerate(folds) for r in fold}
    if len(fold_id) != 600 or set(fold_id) != set(stems):
        raise ValueError("Frozen OOF folds do not cover H600 exactly once")
    records, extras = source_records(root, spec)
    loaded_sources = []
    with threadpool_limits(limits=1):
        for rec in [*records, *extras.values()]:
            bank = load_bank(root, rec, stems)
            if len(bank) != len(stems):
                raise ValueError(f"Loaded source schema differs: {rec['name']}")
            loaded_sources.append({"name": rec["name"], "path": rec["path"],
                                   "sha256": rec["sha256"], "images": len(bank),
                                   "rows": sum(map(len, bank.values()))})
            del bank
            gc.collect()
    candidate_receipt = None
    if args.candidates is not None:
        report_path = args.candidate_report or args.candidates.parent / "report.json"
        report, _bank = validate_candidate(args.candidates, report_path, stems)
        candidate_receipt = {"candidate_sha256": report["candidate_sha256"],
                             "report_sha256": P.sha(report_path),
                             "checkpoint_selection": report["checkpoint_selection"],
                             "h600_checkpoint_selection_bias": report["checkpoint_selection"] == "h600-selected-best",
                             "checkpoint_epoch": report["checkpoint_epoch"],
                             "checkpoint_step": report["checkpoint_step"],
                             "valid_rows_per_image": sorted({len(v) for v in _bank.values()})}
        del _bank
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "protocol": "mmd-r45-preflight-v1",
        "source_sha256": P.sha(Path(__file__).resolve()),
        "passed": True,
        "scope": "frozen H600 paths, bytes, labels, source-bank and OOF-head schemas; no WBF, AP, model forward, or candidate parameter selection",
        "h600_images": len(stems),
        "h600_ground_truth_boxes": sum(map(len, truth.values())),
        "h600_training_overlap_for_new_parent": False,
        "recipe_sha256": P.sha(RECIPE),
        "freeze_sha256": P.sha(root / "runs/ops/r44-production/freeze.json"),
        "adaptation_report_sha256": P.sha(ADAPTATION),
        "asset_check": verified,
        "loaded_sources": loaded_sources,
        "head_sha256": head_shapes,
        "folds": len(folds),
        "scene_disjoint": adaptation["scene_disjoint"],
        "candidate": candidate_receipt,
        "versions": {n: version(n) for n in ("numpy", "scikit-learn", "joblib", "ensemble-boxes")},
        "workers": 0,
        "numeric_threads": 1,
        "test_reads": 0,
        "gpu_forwards": 0,
        "exit_code": 0,
        "seconds": time.monotonic() - started,
    }
    P.write(args.output / "report.json", report)
    print(args.output / "report.json", flush=True)


def coverage_report(truth, old_raw, lt_raw, lt_nms, cases):
    from r38_r39_evaluate import quality

    counts = {str(t): {"old_pool_unique_raw": 0, "after_lt_nms70": 0,
                       **{f"covered_by_{name}": 0 for name in cases}}
              for t in THRESHOLDS}
    for stem, gt in truth.items():
        old_q = quality(gt, old_raw[stem])
        raw_q = quality(gt, lt_raw[stem])
        nms_q = quality(gt, lt_nms[stem])
        case_q = {name: quality(gt, rows[stem]) for name, rows in cases.items()}
        for threshold in THRESHOLDS:
            key = str(threshold)
            unique = (old_q < threshold) & (raw_q >= threshold)
            counts[key]["old_pool_unique_raw"] += int(unique.sum())
            counts[key]["after_lt_nms70"] += int((unique & (nms_q >= threshold)).sum())
            for name, q in case_q.items():
                counts[key][f"covered_by_{name}"] += int((unique & (q >= threshold)).sum())
    return {
        "thresholds": list(THRESHOLDS),
        "unit": "GT instances with same-class max-IoU coverage; not AP/one-to-one recall",
        "unique_reference": "Union of the raw pre-existing V30 proxy source banks",
        "retention": "covered_by_* means the final fixed output still covers the same unique GT at this IoU; it is not exact candidate-row survival",
        "counts": counts,
    }


def main(args):
    started = time.monotonic()
    root = args.asset_root.resolve()
    os.chdir(root)
    if args.check:
        preflight(args)
        return
    spec = P.read(args.baseline_spec)
    verified = E.check_assets(root, spec)
    manifest_path = checked(root, spec["manifest"])
    stems = [p.stem for p in validation_images(manifest_path, Path("."))]
    if len(stems) != 600 or len(set(stems)) != 600:
        raise ValueError("Expected the fixed 600-image H600 manifest")
    truth, _dims = E.truth_inputs(root, spec, stems)
    report, lt_raw = validate_candidate(args.candidates, args.candidate_report, stems)

    # Use the exact frozen no-Full proxy that produced the V35 context OOF
    # heads: base V16 records + Best4 + C4_4, sum weight 28.5. The omitted
    # R34 Full parent is trained on H600, and remains outside this diagnostic.
    from research.r44_production.fusion import make_pool, rerank_pool
    from postproc_eval import fuse
    from r38_r39_credit import credited
    from r9_cpu.d2_rt_duplicates_lib import nms
    import joblib
    import numpy as np
    from threadpoolctl import threadpool_limits

    recipe, seal = frozen_assets(root)
    if recipe["contexts"][CONTEXT]["additions"] != {"Best": 4, "C4": 4}:
        raise ValueError("Frozen V30 proxy composition changed")
    adaptation = P.read(ADAPTATION)
    if adaptation.get("exit_code") != 0 or adaptation.get("recipe_sha256") != P.sha(RECIPE):
        raise ValueError("V35 adaptation report does not match the frozen R44 recipe")
    if adaptation.get("scene_disjoint") is not True or adaptation.get("folds") != 5:
        raise ValueError("Expected five scene-disjoint V30 OOF heads")
    by_fold = {r["held_fold"]: r for r in adaptation["oof_models"] if r["context"] == CONTEXT}
    if sorted(by_fold) != list(range(5)):
        raise ValueError("V30 OOF head manifest is incomplete")
    heads35 = {}
    for fold, rec in by_fold.items():
        p = checked(root, rec)
        head = joblib.load(p)
        if getattr(head, "n_features_in_", None) != 35 or P.sha(p) != rec["sha256"]:
            raise ValueError(f"V35 OOF head identity/dimension mismatch in fold {fold}")
        heads35[fold] = head
    heads32 = [joblib.load(checked(root, r)) for r in spec["heads"]]
    if len(heads32) != 5 or any(getattr(h, "n_features_in_", None) != 32 for h in heads32):
        raise ValueError("Expected five frozen 32-feature RealCredit OOF heads")
    folds = P.read(checked(root, spec["folds"]))["folds"]
    fold_id = {r["stem"]: j for j, fold in enumerate(folds) for r in fold}
    if len(fold_id) != len(stems) or set(fold_id) != set(stems):
        raise ValueError("Frozen folds do not cover H600 exactly once")

    records, extras = source_records(root, spec)
    banks = [load_bank(root, rec, stems) for rec in records]
    weights = [float(rec["weight"]) for rec in records]
    extra_banks = {name: load_bank(root, rec, stems) for name, rec in extras.items()}
    if abs(sum(weights) + 8.0 - 28.5) > 1e-8:
        raise ValueError(f"Frozen V30 no-Full proxy total changed: {sum(weights)+8.0}")

    lt_top300 = top300(lt_raw)
    lt_nms = {s: nms(lt_raw[s], .7) for s in stems}
    lt_top300_nms = {s: nms(lt_top300[s], .7) for s in stems}
    cases = {name: {} for name in (
        "proxy_realcredit", "proxy_add4_full_raw", "proxy_add4_top300",
        "proxy_v35_oof", "proxy_v35_plus_lt_wbf",
        "proxy_transfer_expanded_oof", "proxy_transfer_plus_lt_native",
        "proxy_transfer_plus_lt_top300_native",
    )}
    baseline_raw = {}

    with threadpool_limits(limits=1):
        for stem in stems:
            per = [bank[stem] for bank in banks]
            additions = [extra_banks["Best"][stem], extra_banks["C4"][stem]]
            add_nms = [nms(additions[0], .7), nms(additions[1], .7)]
            old_per = [*per, *add_nms]
            old_weights = [*weights, 4.0, 4.0]
            old_total = sum(old_weights)
            if abs(old_total - 28.5) > 1e-8:
                raise ValueError("V30 proxy expected sum weight 28.5")
            source_names = [rec["name"] for rec in records]
            r6, r7 = per[source_names.index("R6")], per[source_names.index("R7")]
            head32 = heads32[fold_id[stem]]
            head35 = heads35[fold_id[stem]]
            lt70 = lt_nms[stem]
            lt30070 = lt_top300_nms[stem]
            fused_old = fuse(old_per, .75, old_weights)
            fused_full = fuse([*old_per, lt70], .75, [*old_weights, WEIGHT])
            fused_top300 = fuse([*old_per, lt30070], .75, [*old_weights, WEIGHT])
            total_with_lt = old_total + WEIGHT

            cases["proxy_realcredit"][stem] = credited(fused_old, r6, r7, head32)
            cases["proxy_add4_full_raw"][stem] = credited(fused_full, r6, r7, head32)
            cases["proxy_add4_top300"][stem] = credited(fused_top300, r6, r7, head32)

            baseline_raw[stem] = sum(old_per, [])
            pool_old, kinds_old = make_pool(
                fused_old, nms(additions[1], .9), nms(additions[0], .7), old_total, 4.0)
            pool_full, kinds_full = make_pool(
                fused_full, nms(additions[1], .9), nms(additions[0], .7), total_with_lt, 4.0)
            pool_top, kinds_top = make_pool(
                fused_top300, nms(additions[1], .9), nms(additions[0], .7), total_with_lt, 4.0)
            cases["proxy_v35_oof"][stem] = rerank_pool(
                pool_old, r6, r7, kinds_old, head35, "ExpandedContext")
            cases["proxy_v35_plus_lt_wbf"][stem] = rerank_pool(
                pool_full, r6, r7, kinds_full, head35, "ExpandedContext")
            cases["proxy_transfer_expanded_oof"][stem] = rerank_pool(
                pool_old, r6, r7, kinds_old, head32, "TransferExpanded")

            direct_full, direct_full_kinds = add_native_rows(pool_full, kinds_full, lt70, total_with_lt)
            direct_top, direct_top_kinds = add_native_rows(pool_top, kinds_top, lt30070, total_with_lt)
            cases["proxy_transfer_plus_lt_native"][stem] = rerank_pool(
                direct_full, r6, r7, direct_full_kinds, head32, "TransferExpanded")
            cases["proxy_transfer_plus_lt_top300_native"][stem] = rerank_pool(
                direct_top, r6, r7, direct_top_kinds, head32, "TransferExpanded")

    args.output.mkdir(parents=True, exist_ok=False)
    results = {}
    for name, rows in cases.items():
        dest = args.output / f"{name}.json.gz"
        E.save_bank(dest, rows)
        scores = validate_metric_schema(E.metrics(truth, rows))
        results[name] = {
            "metrics": scores,
            "prediction_sha256": P.sha(dest),
            "prediction_path": str(dest),
            "rows": sum(map(len, rows.values())),
        }
    coverage = coverage_report(truth, baseline_raw, lt_raw, lt_nms, cases)
    # The competition's per-image limit is 100. Derive the conventional
    # flattened top-300 from the raw all-query cache, then apply the official
    # threshold/box-cap adapter without NMS for an independent native score.
    from postproc_eval import submit
    single_rows = {s: submit(lt_top300[s], 0) for s in stems}
    single_path = args.output / "native_single_top300.json.gz"
    E.save_bank(single_path, single_rows)
    single_metrics = validate_metric_schema(E.metrics(truth, single_rows))
    result = {
        "protocol": "mmd-r45-ltdetr-h600-fixed-fusion-v1",
        "candidate_report": report,
        "candidate_report_sha256": P.sha(args.candidate_report),
        "candidate_sha256": P.sha(args.candidates),
        "checkpoint_selection": report["checkpoint_selection"],
        "h600_checkpoint_selection_bias": report["checkpoint_selection"] == "h600-selected-best",
        "checkpoint_epoch": report["checkpoint_epoch"],
        "checkpoint_step": report["checkpoint_step"],
        "baseline": "R44 V30 no-Full historical proxy: frozen V16 streams + Best4 + C4_4; total weight 28.5",
        "historical_limitations": [
            "H600 was repeatedly inspected across prior research and shares scenes with training data.",
            "This is a diagnostic historical holdout, not a fresh validation set or a calibrated prediction of leaderboard gain.",
            "R34 Full is excluded because its detector training includes H600; production V35 adds Full and has a separate distribution shift.",
            "V35 ExpandedContext has only WBF/C4/Best kind features; LT raw rows enter that path through WBF. Direct LT native candidates are tested only through the kind-independent 32-feature TransferExpanded head.",
        ],
        "results": results,
        "native_single_model": {
            "source": "global confidence top300 derived from the unthresholded 3600 query/class cache per image",
            "official_adapter": "score cutoff and max100 submission cap; no NMS",
            "metrics": single_metrics,
            "prediction_sha256": P.sha(single_path),
            "prediction_path": str(single_path),
            "rows": sum(map(len, single_rows.values())),
        },
        "deltas_vs": {
            "proxy_add4_full_raw_vs_proxy_add4_top300": {
                k: 100 * (results["proxy_add4_full_raw"]["metrics"][k]
                          - results["proxy_add4_top300"]["metrics"][k]) for k in P.KEYS},
            "proxy_transfer_plus_lt_native_vs_transfer_baseline": {
                k: 100 * (results["proxy_transfer_plus_lt_native"]["metrics"][k]
                          - results["proxy_transfer_expanded_oof"]["metrics"][k]) for k in P.KEYS},
            "proxy_v35_plus_lt_wbf_vs_v35_baseline": {
                k: 100 * (results["proxy_v35_plus_lt_wbf"]["metrics"][k]
                          - results["proxy_v35_oof"]["metrics"][k]) for k in P.KEYS},
        },
        "coverage": coverage,
        "asset_check": verified,
        "r44_recipe_sha256": P.sha(RECIPE),
        "r44_freeze_sha256": P.sha(root / "runs/ops/r44-production/freeze.json"),
        "r44_adaptation_report_sha256": P.sha(ADAPTATION),
        "r44_context_fold_heads": {str(j): rec["sha256"] for j, rec in by_fold.items()},
        "r44_transfer_heads": [r["sha256"] for r in spec["heads"]],
        "source_sha256": {str(p.relative_to(ROOT)): P.sha(p) for p in (
            Path(__file__).resolve(), ROOT / "research/r44_production/fusion.py",
            ROOT / "research/r44_production/adapt.py", ROOT / "r38_r39_evaluate.py",
            ROOT / "r38_r39_credit.py", ROOT / "postproc_eval.py", ROOT / "r15_score.py")},
        "versions": {n: version(n) for n in ("numpy", "scikit-learn", "joblib", "ensemble-boxes")},
        "head_fits": 0,
        "gpu_forwards": 0,
        "test_reads": 0,
        "workers": 0,
        "numeric_threads": 1,
        "seconds": time.monotonic() - started,
        "exit_code": 0,
    }
    P.write(args.output / "report.json", result)
    print(args.output / "report.json", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path,
                        help="raw 3600-row-per-image H600 JSON.gz candidate bank")
    parser.add_argument("--candidate-report", type=Path,
                        help="defaults to report.json beside --candidates")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", action="store_true",
                        help="preflight frozen local CPU assets and schemas only")
    parser.add_argument("--asset-root", type=Path, default=ROOT)
    parser.add_argument("--baseline-spec", type=Path, default=DEFAULT_SPEC)
    args = parser.parse_args()
    if args.candidates is None and not args.check:
        parser.error("--candidates is required unless --check is selected")
    if args.candidate_report is None and args.candidates is not None:
        args.candidate_report = args.candidates.parent / "report.json"
    return args


if __name__ == "__main__":
    args = parse_args()
    P.configure_cpu_environment()
    main(args)
