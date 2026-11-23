"""Test one Top-100 policy, one coordinate estimator, and one added flip member."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from bt1ab_candidate_eval import (
    A, COMBINATIONS, FOUR, WBF_IOU, decode_members, delta_pp, horizontal_flip_predictor, load_cache, reference_metrics,
    top100_coverage,
)
from e05_competition_eval import MAX_BOXES, Box, iou, read_labels, score_competition, valid_box, validation_images, write_json
from make_results_zip import check_archive, collect, comparison_metrics, write_archive
from postproc_eval import above_cutoff, fuse, submit


MIN_COORD_SUPPORT = 3
CLASS_QUOTA = 1
FIVE = COMBINATIONS["four_plus_flip"]


def median_coordinates(boxes, members):
    """Replace only coordinates, using the closest same-class box per supporting member."""
    by_class = []
    for member in members:
        index = defaultdict(list)
        for box in member:
            if valid_box(box):
                index[box.category].append((box.xyxy, box.confidence))
        by_class.append(index)
    output = []
    for box in boxes:
        coords = box.xyxy
        matched = []
        for index in by_class:
            best = max(
                ((iou(coords, candidate), confidence, candidate) for candidate, confidence in index[box.category]),
                default=None,
            )
            if best is not None and best[0] >= WBF_IOU:
                matched.append(best[2])
        if len(matched) < MIN_COORD_SUPPORT:
            output.append(box)
            continue
        x1, y1, x2, y2 = (median(values) for values in zip(*matched))
        output.append(Box(box.category, ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1), box.confidence))
    return output


def measure_case(output, name, boxes, stems, truth, reference, before=None):
    archive = output / f"{name}.zip"
    write_archive(boxes, archive)
    parsed = check_archive(archive, stems)
    result = {"images_at_submission_cap": sum(len(rows) == MAX_BOXES for rows in parsed.values())}
    if truth is not None:
        score = score_competition(truth, parsed)
        metrics = comparison_metrics(score)
        result.update(
            metrics=metrics, competition_score=score, delta_vs_verified_four_pp=delta_pp(metrics, reference),
        )
        if before is not None:
            result["top100_coverage"] = top100_coverage(truth, before, boxes)
        print(f"{name}: holdout mAP50-95={metrics['mAP50-95']:.6f}", flush=True)
    return result


def run_offline(cache, stems, truth, reference, output):
    predictions = decode_members(cache, FOUR)
    fused, top100, quota, median_boxes = {}, {}, {}, {}
    for stem in stems:
        member_boxes = [predictions[name][stem] for name in FOUR]
        fused[stem] = fuse(member_boxes, WBF_IOU)
        top100[stem] = submit(fused[stem], 0)
        quota[stem] = submit(fused[stem], CLASS_QUOTA)
        median_boxes[stem] = median_coordinates(top100[stem], member_boxes)
    before = {stem: list(filter(valid_box, above_cutoff(boxes))) for stem, boxes in fused.items()}
    cases = {}
    for name, boxes, coverage_before in (
        ("four", top100, before), ("class_quota_1", quota, before), ("median_coordinates", median_boxes, None),
    ):
        cases[name] = measure_case(output, name, boxes, stems, truth, reference, coverage_before)
        if truth is not None:
            cases[name]["delta_vs_control_pp"] = delta_pp(cases[name]["metrics"], cases["four"]["metrics"])
    cases["class_quota_1"]["images_with_replacements"] = sum(
        set(quota[stem]) != set(top100[stem]) for stem in stems
    )
    cases["class_quota_1"]["inserted_boxes"] = sum(len(set(quota[stem]) - set(top100[stem])) for stem in stems)
    cases["median_coordinates"]["updated_boxes"] = sum(
        old.xywh != new.xywh for stem in stems for old, new in zip(top100[stem], median_boxes[stem])
    )
    return cases


def run_tta(cache, images, stems, truth, reference, output, device):
    predictions = decode_members(cache, FIVE)
    started = perf_counter()
    a_flip = collect(A.resolve(strict=True), images, 1024, device, predictor=horizontal_flip_predictor())
    inference_seconds = perf_counter() - started
    with gzip.open(output / "a1024_flip.json.gz", "wt", encoding="utf-8") as stream:
        json.dump({
            "holdout_sha256": cache["holdout_sha256"], "checkpoint": str(A), "imgsz": 1024, "horizontal_flip": True,
            "predictions": {
                stem: [[box.category, *box.xywh, box.confidence] for box in boxes] for stem, boxes in a_flip.items()
            },
        }, stream, separators=(",", ":"), allow_nan=False)
    results = {}
    for name, extra in (("five", False), ("six_plus_a_flip", True)):
        boxes = {}
        for stem in stems:
            member_boxes = [predictions[member][stem] for member in FIVE]
            if extra:
                member_boxes.append(a_flip[stem])
            boxes[stem] = submit(fuse(member_boxes, WBF_IOU), 0)
        results[name] = measure_case(output, name, boxes, stems, truth, reference)
        results[name]["delta_vs_control_pp"] = delta_pp(results[name]["metrics"], results["five"]["metrics"])
    return results, inference_seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("offline", "tta"), required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--val-list", type=Path, required=True)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--reference", type=Path, required=True, help="Verified four-member comparison JSON")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--predictions-only", action="store_true", help="Build offline ZIPs without labels or scoring")
    args = parser.parse_args()
    if args.predictions_only and args.stage != "offline":
        parser.error("--predictions-only requires --stage offline")
    if not args.predictions_only and args.dataset is None:
        parser.error("--dataset is required for competition scoring")

    started = perf_counter()
    manifest_hash = sha256(args.val_list.read_bytes()).hexdigest()
    dataset = args.dataset.resolve(strict=True) if args.dataset else Path(".")
    images = validation_images(args.val_list, dataset)
    stems = dict.fromkeys(image.stem for image in images).keys()
    cache = load_cache(args.cache, manifest_hash, stems)
    reference = reference_metrics(args.reference, manifest_hash)
    truth = None if args.predictions_only else {
        stem: read_labels(dataset / "labels" / f"{stem}.txt")[0] for stem in stems
    }
    args.output.mkdir()
    if args.stage == "offline":
        cases = run_offline(cache, stems, truth, reference, args.output)
        config = {"cache_members": FOUR, "class_quota": CLASS_QUOTA, "minimum_coordinate_support": MIN_COORD_SUPPORT}
    else:
        cases, seconds = run_tta(cache, images, stems, truth, reference, args.output, args.device)
        config = {"cache_members": FIVE, "added_member": "a1024_flip", "inference_seconds": seconds, "device": args.device}
    write_json(args.output / "comparison.json", {
        "stage": args.stage, "holdout_sha256": manifest_hash, "images": len(stems),
        "scored": truth is not None, "cache": str(args.cache), "verified_four_metrics": reference,
        "inference_options": cache["inference_options"], "wbf_iou": WBF_IOU, "wbf_weights": "equal",
        "submission_max_boxes": MAX_BOXES, "config": config, "cases": cases,
        "total_seconds": perf_counter() - started,
    })


if __name__ == "__main__":
    main()
