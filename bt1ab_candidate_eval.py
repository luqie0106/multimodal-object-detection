"""Cache BT1 candidates and compare fixed WBF members and Top-100 coverage."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from e05_competition_eval import Box, MAX_BOXES, iou, read_labels, score_competition, valid_box, validation_images, write_json
from e06_inference_eval import INFERENCE
from make_results_zip import check_archive, collect, comparison_metrics, horizontal_flip_predictor, write_archive
from postproc_eval import above_cutoff, fuse, submit


MODEL_ROOT = Path("runs/rgbdt")
A = MODEL_ROOT / "bt1-rgbdt-yolo11s-1024-b4-60ep/weights/best.pt"
B = MODEL_ROOT / "bt1-rgb-yolo11s-1024-b4-60ep/weights/best.pt"
MEMBERS = {
    "a1024": (A, 1024), "b1024": (B, 1024),
    "a1152": (A, 1152), "b1152": (B, 1152),
    "b1024_flip": (B, 1024),
}
BASE = ("a1024", "b1024")
FOUR = (*BASE, "a1152", "b1152")
COMBINATIONS = {
    "two": BASE,
    "plus_a1152": (*BASE, "a1152"),
    "plus_b1152": (*BASE, "b1152"),
    "four": FOUR,
    "four_plus_flip": (*FOUR, "b1024_flip"),
}
WBF_IOU = 0.75
COVERAGE_IOUS = (0.50, 0.75, 0.90)


def maximum_matched_count(neighbors):
    """Count one-to-one matches from a list of candidate indices for each ground-truth box."""
    owners = {}

    def augment(target, visited):
        for candidate in neighbors[target]:
            if candidate in visited:
                continue
            visited.add(candidate)
            if candidate not in owners or augment(owners[candidate], visited):
                owners[candidate] = target
                return True
        return False

    return sum(augment(target, set()) for target in range(len(neighbors)))


def top100_coverage(truth, before, after):
    """Compare same-class one-to-one coverage before and after the submission cap."""
    matched = {threshold: [0, 0] for threshold in COVERAGE_IOUS}
    total = sum(map(len, truth.values()))
    for stem, targets in truth.items():
        for stage, boxes in enumerate((before[stem], after[stem])):
            candidates = defaultdict(list)
            for index, box in enumerate(boxes):
                candidates[box.category].append((index, box.xyxy))
            overlaps = [
                [(index, iou(target.xyxy, xyxy)) for index, xyxy in candidates[target.category]]
                for target in targets
            ]
            for threshold, counts in matched.items():
                neighbors = [[index for index, overlap in row if overlap >= threshold] for row in overlaps]
                counts[stage] += maximum_matched_count(neighbors)
    return {
        f"{threshold:.2f}": {
            "ground_truth": total,
            "matched_before": before_count,
            "matched_after": after_count,
            "coverage_loss_percentage_points": 100 * (before_count - after_count) / total if total else 0.0,
        }
        for threshold, (before_count, after_count) in matched.items()
    }


def collect_cache(images, holdout_hash, device, destination):
    flip_predictor = horizontal_flip_predictor()
    members = {}
    for name, (checkpoint, size) in MEMBERS.items():
        print(f"Collecting {name}", flush=True)
        started = perf_counter()
        predictor = flip_predictor if name == "b1024_flip" else None
        predictions = collect(checkpoint.resolve(strict=True), images, size, device, predictor=predictor)
        members[name] = {
            "checkpoint": str(checkpoint),
            "imgsz": size,
            "horizontal_flip": predictor is not None,
            "inference_seconds": perf_counter() - started,
            "predictions": {
                stem: [[box.category, *box.xywh, box.confidence] for box in boxes]
                for stem, boxes in predictions.items()
            },
        }
    cache = {
        "holdout_sha256": holdout_hash, "inference_options": INFERENCE, "device": device, "members": members,
    }
    with gzip.open(destination, "wt", encoding="utf-8") as stream:
        json.dump(cache, stream, separators=(",", ":"), allow_nan=False)
    return cache


def load_cache(path, manifest_hash, stems):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        cache = json.load(stream)
    if (cache["holdout_sha256"] != manifest_hash or set(cache["members"]) != set(MEMBERS)
            or any(member["predictions"].keys() != stems for member in cache["members"].values())):
        raise ValueError("Candidate cache does not match the holdout manifest and required members.")
    return cache


def decode_members(cache, names):
    return {
        name: {
            stem: [Box(row[0], tuple(row[1:5]), row[5]) for row in rows]
            for stem, rows in cache["members"][name]["predictions"].items()
        }
        for name in names
    }


def reference_metrics(path, holdout_hash):
    reference = json.loads(path.read_text(encoding="utf-8"))
    if reference["holdout_sha256"] != holdout_hash:
        raise ValueError("The reference score uses a different holdout manifest.")
    return reference["experiment"]


def delta_pp(metrics, reference):
    return {key: 100 * (value - reference[key]) for key, value in metrics.items()}


def evaluate(cache, truth, output):
    predictions = decode_members(cache, MEMBERS)
    results = {}
    for name, combination in COMBINATIONS.items():
        fused = {stem: fuse([predictions[member][stem] for member in combination], WBF_IOU) for stem in truth}
        before = {stem: list(filter(valid_box, above_cutoff(boxes))) for stem, boxes in fused.items()}
        after = {stem: submit(boxes, 0) for stem, boxes in fused.items()}
        archive = output / f"{name}.zip"
        write_archive(after, archive)
        score = score_competition(truth, check_archive(archive, truth))
        metrics = comparison_metrics(score)
        reference_name = "four" if name == "four_plus_flip" else "two"
        reference = metrics if name == "two" else results[reference_name]["metrics"]
        results[name] = {
            "members": combination,
            "metrics": metrics,
            "competition_score": score,
            "reference": reference_name,
            "delta_percentage_points": delta_pp(metrics, reference),
            "images_at_submission_cap": sum(len(boxes) == MAX_BOXES for boxes in after.values()),
            "top100_coverage": top100_coverage(truth, before, after),
        }
        print(f"{name}: holdout mAP50-95={metrics['mAP50-95']:.6f}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-list", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--cache", type=Path, help="Replay an existing candidates.json.gz without inference")
    parser.add_argument("--reference", type=Path, help="Comparison JSON from the verified four-member run")
    args = parser.parse_args()

    started = perf_counter()
    manifest_hash = sha256(args.val_list.read_bytes()).hexdigest()
    dataset = args.dataset.resolve(strict=True)
    images = validation_images(args.val_list, dataset)
    truth = {image.stem: read_labels(dataset / "labels" / f"{image.stem}.txt")[0] for image in images}
    reference = reference_metrics(args.reference, manifest_hash) if args.reference else None
    if args.cache:
        cache = load_cache(args.cache, manifest_hash, truth.keys())
    args.output.mkdir()
    if not args.cache:
        cache = collect_cache(images, manifest_hash, args.device, args.output / "candidates.json.gz")
    results = evaluate(cache, truth, args.output)
    if reference:
        for decision in results.values():
            decision["delta_vs_verified_four_pp"] = delta_pp(decision["metrics"], reference)
    write_json(args.output / "comparison.json", {
        "holdout_sha256": manifest_hash,
        "images": len(images),
        "inference_options": cache["inference_options"],
        "candidate_stage": "post-NMS, pre-WBF and pre-submission cap",
        "device": cache["device"],
        "members": {
            name: {key: value for key, value in info.items() if key != "predictions"}
            for name, info in cache["members"].items()
        },
        "wbf_iou": WBF_IOU,
        "wbf_weights": "equal",
        "submission_max_boxes": MAX_BOXES,
        "total_seconds": perf_counter() - started,
        "combinations": results,
    })


if __name__ == "__main__":
    main()
