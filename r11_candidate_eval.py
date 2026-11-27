"""Offline H600 comparison for a DEIM or infrared candidate cache.

This evaluator is exploratory: Train2000 contains the historical H600 split.
It performs no inference and does not read Test1000.
"""
import argparse
import gzip
import json
import math
from pathlib import Path
import re

from e05_competition_eval import Box, CLASSES, iou, read_labels, score_competition, valid_box, validation_images
from r4b_collect_candidates import digest
from r7_11m_complement import f1_holdout
from r9_cpu.d2_rt_duplicates_lib import nms as class_aware_nms


DEFAULT_DATASET = Path("datasets/Train2000")
DEFAULT_VAL = Path(".e02-split/multimodal_val_30.txt")
RT_CACHE = Path("runs/val/mmd-r7-rtdetr-jobs/job-20261126-101940/candidate-export/candidates.json.gz")
RT_SHA256 = "4263af9034293d800b2ba76678bde7eef52f5bec89c295a3ac9c9357a4237725"
YOLO26_CACHE = Path("runs/val/mmd-r8-night/job-20261126-180528/yolo26-candidates/candidates.json.gz")
YOLO26_SHA256 = "12079ee102a06f12a842e3c9c30dd196e9f847c22c5e657d347302b79aabe6ef"
F1_MAP_EXPECTED = 0.4984485990872848
ENHANCED_MAP_EXPECTED = 0.5298393701059879
YOLO_BUDGET = 11.0
RT_WEIGHT = 4.0
FUSION_IOU = 0.75
FAMILY_WEIGHT = {"deim": 1.0, "ir": 1.0}


def _read_rows(path, stems=None):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        raw = json.load(stream)
    if stems is not None and (set(raw) != set(stems) or len(raw) != len(stems)):
        raise ValueError(f"Candidate image IDs differ from H600: {path}")
    rows = {}
    for stem, values in raw.items():
        converted = []
        for row in values:
            if len(row) != 6:
                raise ValueError(f"Invalid candidate row for {stem}: expected class, xywh, confidence")
            category = row[0]
            if isinstance(category, bool) or not isinstance(category, (int, float)) or not math.isfinite(category) or int(category) != category:
                raise ValueError(f"Invalid non-integer class ID for {stem}: {category!r}")
            box = Box(int(category), tuple(map(float, row[1:5])), float(row[5]))
            if not (0 <= box.category < len(CLASSES) and all(math.isfinite(x) for x in (*box.xywh, box.confidence))
                    and valid_box(box, max_coordinate=1.0)):
                raise ValueError(f"Invalid candidate box for {stem}")
            converted.append(box)
        rows[stem] = converted
    return rows


def _fusion_backend():
    from postproc_eval import fuse, submit
    return (lambda models, weights, threshold: fuse(models, threshold, weights)), (lambda boxes: submit(boxes, 0))


def _predictions(truth_stems, channels, weights, members, rt, candidate, candidate_weight,
                 *, fuse_fn, submit_fn, stop_file=None):
    slot = list(channels).index("r0_1024")
    if float(weights[slot]) != 1.0 or abs(sum(map(float, weights)) - YOLO_BUDGET) > 1e-8:
        raise ValueError("Frozen F1 weights must preserve the r0_1024 weight-1 slot and YOLO budget 11")
    result = {name: {} for name in (
        "F1", "F1+RT4", "candidate-single", "F1+candidate-w1",
        "F1-replace-r0-with-candidate", "F1+RT4+candidate-budget11",
    )}
    norm = [float(w) * (YOLO_BUDGET - candidate_weight) / YOLO_BUDGET for w in weights]
    for stem in truth_stems:
        if stop_file is not None and Path(stop_file).is_file():
            raise SystemExit(75)
        base = [members[channel][stem] for channel in channels]
        result["F1"][stem] = submit_fn(fuse_fn(base, weights, FUSION_IOU))
        result["F1+RT4"][stem] = submit_fn(fuse_fn([*base, rt[stem]], [*weights, RT_WEIGHT], FUSION_IOU))
        result["candidate-single"][stem] = submit_fn(candidate[stem])
        result["F1+candidate-w1"][stem] = submit_fn(fuse_fn([*base, candidate[stem]], [*weights, candidate_weight], FUSION_IOU))
        replaced = list(base)
        replaced[slot] = candidate[stem]
        result["F1-replace-r0-with-candidate"][stem] = submit_fn(fuse_fn(replaced, weights, FUSION_IOU))
        result["F1+RT4+candidate-budget11"][stem] = submit_fn(
            fuse_fn([*base, candidate[stem], rt[stem]], [*norm, candidate_weight, RT_WEIGHT], FUSION_IOU))
    return result


def _score_summary(truth, predictions):
    full = score_competition(truth, predictions)
    return {"mAP50-95": full["mAP50-95"], "mAP50": full["mAP50"], "AP75": full["AP75"],
            "AP90": full["by_iou"]["0.90"], "AP95": full["by_iou"]["0.95"],
            "by_iou": full["by_iou"], "per_class": full["per_class"]}


def _unique_gt_hits(truth, reference, source, thresholds=(0.75, 0.90), scene_membership=None):
    """Count uniquely matched GTs using score-ordered, same-class one-to-one matching."""
    def matched(gt_rows, predictions, threshold):
        found = set()
        for box in sorted(predictions, key=lambda b: -b.confidence):
            options = [(iou(gt.xyxy, box.xyxy), index) for index, gt in enumerate(gt_rows)
                       if gt.category == box.category and index not in found]
            overlap, index = max(options, default=(0.0, -1))
            if overlap >= threshold:
                found.add(index)
        return found

    output = {}
    for threshold in thresholds:
        per_class = {name: {"unique_hits": 0, "reference_hits": 0, "source_hits": 0, "ground_truth": 0}
                     for name in CLASSES}
        total = {key: 0 for key in ("unique_hits", "reference_hits", "source_hits", "ground_truth")}
        by_scene, by_size = {}, {}
        for stem, labels in truth.items():
            ref_hits = matched(labels, reference[stem], threshold)
            src_hits = matched(labels, source[stem], threshold)
            for index, gt in enumerate(labels):
                category = CLASSES[gt.category]
                ref_hit = index in ref_hits
                src_hit = index in src_hits
                row = per_class[category]
                row["ground_truth"] += 1
                row["reference_hits"] += int(ref_hit)
                row["source_hits"] += int(src_hit)
                row["unique_hits"] += int(src_hit and not ref_hit)
                total["ground_truth"] += 1
                total["reference_hits"] += int(ref_hit)
                total["source_hits"] += int(src_hit)
                total["unique_hits"] += int(src_hit and not ref_hit)
                area = gt.xywh[2] * gt.xywh[3]
                band = 'small' if area < .001 else ('medium' if area < .01 else 'large')
                size_row = by_size.setdefault(band, {key: 0 for key in total})
                size_row['ground_truth'] += 1
                size_row['reference_hits'] += int(ref_hit)
                size_row['source_hits'] += int(src_hit)
                size_row['unique_hits'] += int(src_hit and not ref_hit)
                if scene_membership is not None:
                    group = scene_membership[stem]
                    row = by_scene.setdefault(group, {key: 0 for key in total})
                    row["ground_truth"] += 1
                    row["reference_hits"] += int(ref_hit)
                    row["source_hits"] += int(src_hit)
                    row["unique_hits"] += int(src_hit and not ref_hit)
        output[f"{threshold:.2f}"] = {"total": total, "per_class": per_class, "by_scene_novelty": by_scene,
            "by_normalized_gt_area": by_size,
            "area_definition": "width*height in normalized image coordinates: small<.001, medium<.01, otherwise large; not COCO pixel-area AP"}
    return output


def evaluate_rows(candidate, truth, channels, weights, members, rt_raw, *, candidate_family="deim",
                  reference_models=None, scene_membership=None, fuse_fn=None, submit_fn=None, stop_file=None):
    """Pure scoring helper for candidate rows and synthetic tests."""
    if candidate_family not in FAMILY_WEIGHT:
        raise ValueError(f"Unsupported candidate family: {candidate_family}")
    stems = list(truth)
    for name, rows in (("candidate", candidate), ("RT", rt_raw), *[(k, v) for k, v in members.items()]):
        if set(rows) != set(stems):
            raise ValueError(f"{name} image IDs differ from truth")
    if set(channels) - set(members):
        raise ValueError("Frozen F1 members are incomplete")
    if fuse_fn is None or submit_fn is None:
        default_fuse, default_submit = _fusion_backend()
        fuse_fn = fuse_fn or default_fuse
        submit_fn = submit_fn or default_submit
    rt = {stem: class_aware_nms(rt_raw[stem], 0.70) for stem in stems}
    predictions = _predictions(stems, channels, weights, members, rt, candidate, FAMILY_WEIGHT[candidate_family],
                               fuse_fn=fuse_fn, submit_fn=submit_fn, stop_file=stop_file)
    metrics = {name: _score_summary(truth, pred) for name, pred in predictions.items()}
    reference = predictions["F1+RT4"]
    sources = {"candidate": predictions["candidate-single"], "RT1400-NMS.70": rt}
    if reference_models:
        sources.update(reference_models)
    # Compare hit sets under the same final per-image budget as AP, while retaining
    # complete raw candidate banks above for fusion.
    sources = {name: {stem: submit_fn(rows) for stem, rows in bank.items()}
               for name, bank in sources.items()}
    unique = {name: _unique_gt_hits(truth, reference, pred, scene_membership=scene_membership)
              for name, pred in sources.items()}
    reference_scores = {name: _score_summary(truth, rows) for name, rows in sources.items()
                        if name != "candidate"}
    from r11_rt_views import _hit_correlation
    error_correlation = {name: _hit_correlation(truth, rows, sources['candidate'])
                         for name, rows in sources.items() if name != 'candidate'}
    return {
        "metrics": metrics,
        "reference_single_metrics": reference_scores,
        "delta_pp_vs_F1": {name: (value["mAP50-95"] - metrics["F1"]["mAP50-95"]) * 100
                           for name, value in metrics.items()},
        "unique_gt_hits_vs_F1+RT4": unique,
        "candidate_family": candidate_family,
        "candidate_hit_correlation": error_correlation,
        "weights": {"candidate_single": None, "F1_add_candidate": FAMILY_WEIGHT[candidate_family],
                    "F1_replace_r0": FAMILY_WEIGHT[candidate_family],
                    "enhanced_yolo_budget": YOLO_BUDGET, "enhanced_candidate": FAMILY_WEIGHT[candidate_family],
                    "enhanced_rt_fixed": RT_WEIGHT,
                    "enhanced_policy": "Scale each original F1 YOLO weight by 10/11, append candidate at weight 1; keep RT-NMS.70 at weight 4. Total fusion weight remains 15."},
        "predictions": predictions,
    }


def _validate_candidate_dir(candidate_dir, stems, candidate_family):
    cache, report_path = candidate_dir / "candidates.json.gz", candidate_dir / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    required = ("protocol", "scope", "images", "image_stems", "checkpoint_sha256", "candidate_sha256", "classes")
    if any(key not in report for key in required):
        raise ValueError(f"Candidate report is missing required identity fields: {report_path}")
    if (not isinstance(report["protocol"], str) or not report["protocol"]
            or report["scope"] != "holdout" or report["images"] != 600
            or report["image_stems"] != stems or report["classes"] != list(CLASSES)
            or not isinstance(report["checkpoint_sha256"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", report["checkpoint_sha256"])):
        raise ValueError("Candidate provenance does not identify the exact H600 image/class/checkpoint set")
    if report.get("preview") is True:
        raise ValueError("Preview candidate caches are not eligible for H600 evaluation")
    training_images = report.get("training_images")
    if training_images not in (None, 1400):
        raise ValueError("Candidate training set must be explicitly 1,400 images or unspecified; full-Train2000 models are ineligible")
    if report.get("candidate_family", candidate_family) != candidate_family:
        raise ValueError("Candidate family differs from the requested family")
    if digest(cache) != report["candidate_sha256"]:
        raise ValueError("Candidate cache SHA-256 differs from report.json")
    return cache, report_path, report


def evaluate(candidate_dir, output, dataset=DEFAULT_DATASET, val_list=DEFAULT_VAL, candidate_family="deim", stop_file=None):
    candidate_dir, output, dataset, val_list = map(Path, (candidate_dir, output, dataset, val_list))
    if candidate_family not in FAMILY_WEIGHT:
        raise ValueError("--candidate-family must be deim or ir")
    if output.exists():
        raise FileExistsError(output)
    stems, channels, weights, members = f1_holdout(dataset, val_list)
    cache, report_path, report = _validate_candidate_dir(candidate_dir, stems, candidate_family)
    candidate = _read_rows(cache, stems)
    rt_path = RT_CACHE
    if digest(rt_path) != RT_SHA256:
        raise ValueError("RT1400 raw candidate cache hash differs from the registered R9 cache")
    rt_raw = _read_rows(rt_path, stems)
    y26 = _read_rows(YOLO26_CACHE, stems)
    if digest(YOLO26_CACHE) != YOLO26_SHA256:
        raise ValueError("YOLO26 raw candidate cache hash differs from the registered R10 cache")
    truth = {stem: read_labels(dataset / "labels" / f"{stem}.txt")[0] for stem in stems}
    from r9_cpu.util import novel_set
    novel = novel_set()
    if not novel.issubset(set(stems)):
        raise ValueError("Novel-scene manifest contains IDs outside the H600 split")
    scene_membership = {stem: ("novel" if stem in novel else "shared") for stem in stems}
    ref_models = {"YOLO11-R0-1024": members["r0_1024"], "YOLO11-R1-1280": members["r1_1280"],
                  "YOLO26-raw": y26}
    result = evaluate_rows(candidate, truth, channels, weights, members, rt_raw,
                           candidate_family=candidate_family, reference_models=ref_models,
                           scene_membership=scene_membership, stop_file=stop_file)
    parity = {"F1": {"actual": result["metrics"]["F1"]["mAP50-95"], "expected": F1_MAP_EXPECTED},
              "F1+RT4": {"actual": result["metrics"]["F1+RT4"]["mAP50-95"], "expected": ENHANCED_MAP_EXPECTED},
              "tolerance": 1e-7}
    parity["passed"] = all(abs(row["actual"] - row["expected"]) <= parity["tolerance"]
                           for row in (parity["F1"], parity["F1+RT4"]))
    if not parity["passed"]:
        raise ValueError("Pinned WBF did not reproduce frozen F1 / RT4 baselines: " + json.dumps(parity))
    candidate_gates = {}
    for case, baseline in (("F1+candidate-w1", "F1"), ("F1-replace-r0-with-candidate", "F1"),
                           ("F1+RT4+candidate-budget11", "F1+RT4")):
        delta_map = (result["metrics"][case]["mAP50-95"] - result["metrics"][baseline]["mAP50-95"]) * 100
        delta_ap90 = (result["metrics"][case]["AP90"] - result["metrics"][baseline]["AP90"]) * 100
        candidate_gates[case] = {"baseline": baseline, "delta_mAP50-95_pp": delta_map,
                                 "delta_AP90_pp": delta_ap90,
                                 "eligible_for_targeted_statistics": delta_map >= 0.3 and delta_ap90 > -0.5}
    result.update({"protocol": "r11-candidate-eval-v1",
        "scope": "frozenTrain1400/H600, historical selection bias; full-data models ineligible",
        "score_protocol": "101-point AP, 12 fixed classes, IoU .50:.05:.95, top 100 per image",
        "candidate_report": str(report_path), "candidate_provenance": report,
        "candidate_sha256": digest(cache), "baseline_sources": {
            "RT1400_raw": {"path": str(rt_path), "sha256": digest(rt_path), "postprocess": "class-aware NMS IoU .70"},
            "YOLO26_raw": {"path": str(YOLO26_CACHE), "sha256": digest(YOLO26_CACHE)},
            "YOLO11_R0": "frozen F1 member r0_1024", "YOLO11_R1": "frozen F1 member r1_1280"},
        "baseline_parity": parity,
        "selection_bias": "H600 overlaps Train2000 and was historically used for model/fusion selection.",
        "gate": {"cases": candidate_gates,
                 "any_eligible_for_targeted_statistics": any(row["eligible_for_targeted_statistics"] for row in candidate_gates.values()),
                 "rule": "At least +0.3 percentage points mAP50-95 and AP90 decline less than 0.5 percentage points versus its matched baseline.",
                 "meaning": "Eligibility for separately targeted paired statistics only; not a deployment decision."}})
    output.mkdir(parents=True, exist_ok=True)
    prediction_path = output / "predictions.json.gz"
    wire = {case: {stem: [[b.category, *map(float, b.xywh), float(b.confidence)] for b in rows]
                   for stem, rows in predictions.items()} for case, predictions in result.pop("predictions").items()}
    prediction_path.write_bytes(gzip.compress(json.dumps(wire, separators=(",", ":"), allow_nan=False).encode(), mtime=0))
    result["saved_predictions"] = str(prediction_path)
    result["saved_predictions_sha256"] = digest(prediction_path)
    (output / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--val-list", type=Path, default=DEFAULT_VAL)
    parser.add_argument("--candidate-family", choices=tuple(FAMILY_WEIGHT), default="deim")
    parser.add_argument("--stop-file", type=Path)
    args = parser.parse_args()
    result = evaluate(args.candidate_dir, args.output, args.dataset, args.val_list, args.candidate_family, args.stop_file)
    print(json.dumps({"protocol": result["protocol"], "output": str(args.output / "comparison.json"),
                      "cases": list(result["metrics"])}))


if __name__ == "__main__":
    main()
