"""Score E08 against the saved E04 single-label E06 candidates."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
from struct import pack, unpack

from e05_competition_eval import (
    Box, CLASSES, MAX_BOXES, iou, read_labels, score_competition, top_predictions, validation_images, write_json,
)
from e06_inference_eval import (
    INFERENCE, PRE_NMS_CAP, PRIMARY, candidate_path, metric_delta, paired_bootstrap, read_candidates,
)


PROTOCOL = {**INFERENCE, "pre_nms_max_nms": PRE_NMS_CAP, "submission_max_boxes": MAX_BOXES}
BASELINE = {"mAP50-95": 0.298491, "mAP50": 0.530200, "AP75": 0.276089}
E04_SHA256 = "51e9d68b69c5cc8c64d7faf2ce3ad93eb1979b12ad25bfdcf083ce8400173fc0"
VAL_SHA256 = "eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa"
CUTOFF = unpack("f", pack("f", float(PRIMARY)))[0]


def submitted(boxes):
    return top_predictions(box for box in boxes if box.confidence > CUTOFF)


def collect(checkpoint, images, device, imgsz, output):
    from ultralytics import YOLO

    model = YOLO(str(checkpoint))
    if (model.task != "detect" or model.names != dict(enumerate(CLASSES))
            or model.model.yaml.get("channels") != 7 or getattr(model.model, "end2end", False)):
        raise ValueError(f"Expected a seven-channel standard detection checkpoint: {checkpoint}")

    labels = output / "labels"
    labels.mkdir()
    predictions, shapes = {}, {}
    expected = [path.stem for path in images]
    results = model.predict(
        source=[str(path) for path in images], stream=True, device=device, save=False, verbose=False,
        **{**INFERENCE, "imgsz": imgsz},
    )
    try:
        for index, result in enumerate(results, 1):
            image = Path(result.path).stem
            if index > len(expected) or image != expected[index - 1]:
                raise ValueError("E08 prediction order differs from the fixed holdout")
            boxes = submitted(
                Box(int(category), tuple(coords), confidence)
                for category, coords, confidence in zip(
                    result.boxes.cls.tolist(), result.boxes.xywhn.tolist(), result.boxes.conf.tolist(),
                )
                if 0 <= category < len(CLASSES) and category == int(category)
            )
            predictions[image] = boxes
            shapes[image] = result.orig_shape
            (labels / f"{image}.txt").write_text(
                "".join(" ".join(map(str, (b.category, *b.xywh, b.confidence))) + "\n" for b in boxes),
                encoding="utf-8",
            )
            if index % 50 == 0:
                print(f"E08 single: {index}/{len(images)}", flush=True)
    finally:
        results.close()
    if len(predictions) != len(expected):
        raise ValueError("E08 prediction coverage differs from the fixed holdout")
    return predictions, shapes


def size_bin(box, shape):
    height, width = shape
    area = box.xywh[2] * width * box.xywh[3] * height
    return "small" if area < 32**2 else "medium" if area < 96**2 else "large"


def size_errors(ground_truth, predictions, shapes):
    """Repeat the diagnosis's GT coverage categories and approximate area-filtered AP."""
    counts = {size: Counter() for size in ("small", "medium", "large")}
    hit_ious = {size: [] for size in counts}
    targets = {size: {image: [] for image in ground_truth} for size in counts}
    outputs = {size: {image: [] for image in ground_truth} for size in counts}
    for image, boxes in ground_truth.items():
        preds = [(box.category, box.xyxy) for box in predictions[image]]
        shape = shapes[image]
        for pred in predictions[image]:
            outputs[size_bin(pred, shape)][image].append(pred)
        for box in boxes:
            size = size_bin(box, shape)
            targets[size][image].append(box)
            coords = box.xyxy
            overlaps = [(category, iou(coords, other)) for category, other in preds]
            best_any = max((value for _, value in overlaps), default=0.0)
            best_same = max((value for category, value in overlaps if category == box.category), default=0.0)
            if best_same >= 0.5:
                counts[size]["hit"] += 1
                counts[size]["hit75"] += best_same >= 0.75
                hit_ious[size].append(best_same)
            elif best_any < 0.1:
                counts[size]["miss"] += 1
            elif best_any >= 0.5:
                counts[size]["wrong_class"] += 1
            else:
                counts[size]["localization"] += 1

    report = {}
    for size, count in counts.items():
        total = sum(len(boxes) for boxes in targets[size].values())
        report[size] = {
            "gt_count": total,
            **{key: count[key] / total if total else 0.0
               for key in ("miss", "wrong_class", "localization", "hit", "hit75")},
            "median_hit_iou": median(hit_ious[size]) if hit_ious[size] else None,
            "approximate_ap": score_competition(targets[size], outputs[size]),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e08", type=Path, required=True, help="E08 best.pt from the completed formal run")
    parser.add_argument("--e06-results", type=Path, required=True)
    parser.add_argument("--val-list", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=1280, choices=(1280,))
    parser.add_argument("--device", default="0")
    parser.add_argument("--bootstrap-repeats", type=int, default=1000)
    args = parser.parse_args()
    if args.bootstrap_repeats < 2 or args.e08.name != "best.pt":
        parser.error("Provide E08 best.pt and at least two paired bootstrap resamples")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    checkpoint = args.e08.resolve(strict=True)
    checkpoint_hash = sha256(checkpoint.read_bytes()).hexdigest()
    if checkpoint_hash == E04_SHA256:
        raise ValueError("E08 checkpoint matches E04")
    metadata = json.loads((args.e06_results / "inference.json").read_text(encoding="utf-8"))
    manifest_hash = sha256(args.val_list.read_bytes()).hexdigest()
    if (metadata["inference"] != PROTOCOL or metadata["models"]["e04"]["sha256"] != E04_SHA256
            or not metadata["modes"]["e04"]["single"]["executed"]
            or metadata["validation"]["manifest_sha256"] != manifest_hash or manifest_hash != VAL_SHA256):
        raise ValueError("E04 candidate metadata differs from the E06 protocol or holdout")
    images = validation_images(args.val_list, args.dataset.resolve(strict=True))
    output.mkdir()
    settings = output / "ultralytics-settings"
    settings.mkdir()
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_CONFIG_DIR"] = str(settings)
    from ultralytics.data.utils import img2label_paths

    ground_truth = {}
    gt_hash = sha256()
    for image, label in zip(images, img2label_paths([str(path) for path in images])):
        boxes, _ = read_labels(Path(label))
        ground_truth[image.stem] = boxes
        gt_hash.update(repr((image.stem, boxes)).encode("utf-8"))
    if gt_hash.hexdigest() != metadata["validation"]["gt_boxes_sha256"]:
        raise ValueError("E08 validation labels differ from the E06 holdout")

    baseline_dir = candidate_path(args.e06_results, "e04", "single")
    before = {image: submitted(read_candidates(baseline_dir / f"{image}.txt")) for image in ground_truth}
    baseline = score_competition(ground_truth, before)
    if any(round(baseline[key], 6) != value for key, value in BASELINE.items()):
        raise ValueError("E04 saved candidates do not reproduce the E06 baseline")
    write_json(output / "inference.json", {
        "mode": "single", "inference": {**PROTOCOL, "imgsz": args.imgsz}, "device": args.device,
        "e08": {"checkpoint": str(checkpoint), "sha256": checkpoint_hash},
        "e04": {"candidates": str(baseline_dir), "sha256": E04_SHA256, "imgsz": PROTOCOL["imgsz"]},
        "validation": metadata["validation"],
    })
    after, shapes = collect(checkpoint, images, args.device, args.imgsz, output)
    score = score_competition(ground_truth, after)
    delta = metric_delta(score, baseline)
    bootstrap = paired_bootstrap(ground_truth, before, after, args.bootstrap_repeats)
    bootstrap["direction"] = "e08-e04"
    scales = {model: size_errors(ground_truth, boxes, shapes) for model, boxes in (("e04", before), ("e08", after))}
    scale_delta = {}
    for size, previous in scales["e04"].items():
        current = scales["e08"][size]
        scale_delta[size] = {
            key: current[key] - previous[key] for key in ("miss", "wrong_class", "localization", "hit", "hit75")
        }
        scale_delta[size]["approximate_ap"] = metric_delta(current["approximate_ap"], previous["approximate_ap"])
        if previous["median_hit_iou"] is not None and current["median_hit_iou"] is not None:
            scale_delta[size]["median_hit_iou"] = current["median_hit_iou"] - previous["median_hit_iou"]
    medium_ap_delta = scale_delta["medium"]["approximate_ap"]["mAP50-95"]
    write_json(output / "comparison.json", {
        "scores": {"e04": baseline, "e08": score},
        "delta": delta,
        "per_class_delta": {
            label: {metric: score["per_class"][label][metric] - baseline["per_class"][label][metric]
                    for metric in ("AP50", "AP75", "AP50-95")}
            for label in CLASSES
        },
        "bootstrap": bootstrap, "size_errors": scales, "size_delta": scale_delta,
        "criteria": {
            "gained_at_least_1pp": delta["mAP50-95"] >= 0.01,
            "bootstrap_lower_bound_positive": bootstrap["percentile_95"][0] > 0,
            "ap75_at_least_baseline": delta["AP75"] >= 0,
            "medium_ap_improved": medium_ap_delta > 0,
        },
    })


if __name__ == "__main__":
    main()
