"""Collect and compare low-confidence RGBDT candidates on the E05 holdout."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path, PureWindowsPath
from random import Random
from statistics import mean, quantiles
from struct import pack, unpack

from e05_competition_eval import (
    Box, CLASSES, GT_COORD_MAX, MAX_BOXES, PREDICT_OPTIONS, read_labels,
    score_competition, top_predictions, valid_box, validation_images, write_json,
)


MODELS = {"e03": {"epochs": 150, "nbs": 64}, "e04": {"epochs": 100, "nbs": 16}}
MODES = ("single", "multi")
THRESHOLDS = ("0.001", "0.01", "0.05", "0.10", "0.25")
PRIMARY = THRESHOLDS[0]
METRICS = ("mAP50-95", "mAP50", "AP75")
COLLECTION_CAP = 1000
PRE_NMS_CAP = 30000  # Default of the repository NMS, shared by both predictors.
BOOTSTRAP_SEED = 0
INFERENCE = {**PREDICT_OPTIONS, "conf": float(PRIMARY), "max_det": COLLECTION_CAP}


class MultiLabelUnsupported(ValueError):
    """The checkpoint does not expose the raw scores required by multi-label NMS."""


def multi_label_nms(preds, backend, options, suppress):
    """Use the same NMS as DetectionPredictor with class expansion enabled."""
    raw = preds[0] if isinstance(preds, (tuple, list)) else preds
    if (getattr(backend, "end2end", False) or raw.ndim != 3
            or raw.shape[1] != 4 + len(CLASSES) or raw.shape[-1] == 6):
        raise MultiLabelUnsupported(f"Expected standard (batch, 16, anchors) scores, got {tuple(raw.shape)}")
    return suppress(
        preds, options.conf, options.iou, options.classes, options.agnostic_nms,
        multi_label=True, max_det=options.max_det, nc=len(CLASSES),
    )


def multi_label_predictor():
    from ultralytics.models.yolo.detect.predict import DetectionPredictor
    from ultralytics.utils.nms import non_max_suppression

    class MultiLabelPredictor(DetectionPredictor):
        def postprocess(self, preds, img, orig_imgs, **kwargs):
            # Load3ModalImages supplies a list of original images, as in E05.
            boxes = multi_label_nms(preds, self.model, self.args, non_max_suppression)
            return self.construct_results(boxes, img, orig_imgs, **kwargs)

    return MultiLabelPredictor


def collect_candidates(checkpoint, images, device, mode, output):
    from ultralytics import YOLO

    model = YOLO(str(checkpoint))
    if model.task != "detect" or model.names != dict(enumerate(CLASSES)) or model.model.yaml.get("channels") != 7:
        raise ValueError(f"Expected a seven-channel detection checkpoint with the contest classes: {checkpoint}")
    if mode == "multi" and getattr(model.model, "end2end", False):
        raise MultiLabelUnsupported(f"End-to-end detection bypasses multi-label NMS: {checkpoint}")
    predictor = multi_label_predictor() if mode == "multi" else None
    output.mkdir(parents=True)
    results = model.predict(
        source=[str(path) for path in images], stream=True, device=device, predictor=predictor,
        save=False, verbose=False, **INFERENCE,
    )
    seen = []
    dropped_classes = 0
    try:
        for index, result in enumerate(results, 1):
            image = Path(result.path).stem
            seen.append(image)
            rows = []
            for category, coords, confidence in zip(
                result.boxes.cls.tolist(), result.boxes.xywhn.tolist(), result.boxes.conf.tolist()
            ):
                # E05 excludes non-integer classes before constructing a Box.
                if not isfinite(category) or category != int(category):
                    dropped_classes += 1
                    continue
                rows.append(" ".join(map(str, (int(category), *coords, confidence))) + "\n")
            (output / f"{image}.txt").write_text("".join(rows), encoding="utf-8")
            if index % 50 == 0:
                print(f"{checkpoint.parents[1].name}/{mode}: {index}/{len(images)}", flush=True)
    finally:
        results.close()
    if seen != [path.stem for path in images]:
        raise RuntimeError(f"Prediction order or coverage differs from the E05 holdout: {checkpoint}/{mode}")
    return dropped_classes


def candidate_path(root, model, mode):
    return root / model / mode / "candidates"


def read_candidates(path):
    boxes = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            category, x, y, w, h, confidence = line.split()
            boxes.append(Box(int(category), tuple(map(float, (x, y, w, h))), float(confidence)))
        except ValueError as error:
            raise ValueError(f"Malformed candidate at {path}:{number}: {error}") from error
    return boxes


def scan_thresholds(ground_truth, candidates):
    """Score the same on-disk candidates at every threshold, with stable ties."""
    raw_counts = {}
    invalid_count = 0
    predictions = {threshold: {} for threshold in THRESHOLDS}
    above_cap = {threshold: 0 for threshold in THRESHOLDS}
    # PyTorch compares FP32 scores with a scalar rounded to FP32, using strict >.
    cutoffs = {key: unpack("f", pack("f", float(key)))[0] for key in THRESHOLDS}
    for image in ground_truth:
        boxes = read_candidates(candidates / f"{image}.txt")
        raw_counts[image] = len(boxes)
        valid = [box for box in boxes if valid_box(box)]
        invalid_count += len(boxes) - len(valid)
        for threshold, cutoff in cutoffs.items():
            eligible = [box for box in valid if box.confidence > cutoff]
            above_cap[threshold] += len(eligible) > MAX_BOXES
            predictions[threshold][image] = top_predictions(eligible)

    scores = {}
    for threshold, submitted in predictions.items():
        counts = {image: len(boxes) for image, boxes in submitted.items()}
        scores[threshold] = {
            "competition": score_competition(ground_truth, submitted),
            "box_counts": {
                "total": sum(counts.values()),
                "empty": sum(count == 0 for count in counts.values()),
                "at_cap": sum(count == MAX_BOXES for count in counts.values()),
                "truncated": above_cap[threshold],
                "per_image": counts,
            },
        }
    check_monotonicity(scores)
    return {
        "candidate_counts": {
            "total": sum(raw_counts.values()),
            "at_collection_cap": sum(count == COLLECTION_CAP for count in raw_counts.values()),
            "invalid": invalid_count,
            "per_image": raw_counts,
        },
        "thresholds": scores,
    }, predictions[PRIMARY]


def check_monotonicity(scores):
    for low, high in zip(THRESHOLDS, THRESHOLDS[1:]):
        for category in CLASSES:
            low_ap = scores[low]["competition"]["per_class"][category]["by_iou"]
            high_ap = scores[high]["competition"]["per_class"][category]["by_iou"]
            for iou, lower_threshold_ap in low_ap.items():
                if lower_threshold_ap < high_ap[iou]:
                    raise RuntimeError(
                        f"Fixed-candidate AP decreased for {category} at IoU {iou}: "
                        f"conf {high} AP {high_ap[iou]} -> conf {low} AP {lower_threshold_ap}"
                    )


def score_resample(sequence, ground_truth, predictions):
    # Distinct image IDs give each copy independent matching state in E05.
    sampled_gt = dict(enumerate(ground_truth[image] for image in sequence))
    sampled_predictions = dict(enumerate(predictions[image] for image in sequence))
    return score_competition(sampled_gt, sampled_predictions)["mAP50-95"]


def paired_bootstrap(ground_truth, e03, e04, repeats, seed=BOOTSTRAP_SEED):
    rng = Random(seed)
    images = list(ground_truth)
    deltas = []
    for index in range(1, repeats + 1):
        # Keep the holdout ordering for confidence ties. Multiplicity is untouched.
        sequence = [images[i] for i in sorted(rng.choices(range(len(images)), k=len(images)))]
        deltas.append(score_resample(sequence, ground_truth, e04) - score_resample(sequence, ground_truth, e03))
        if index % 50 == 0:
            print(f"paired bootstrap (single/{PRIMARY}): {index}/{repeats}", flush=True)
    percentiles = quantiles(deltas, n=1000, method="inclusive")
    return {
        "mode": "single", "threshold": PRIMARY, "metric": "mAP50-95", "direction": "e04-e03",
        "repeats": repeats, "seed": seed, "mean": mean(deltas), "percentile_95": [percentiles[24], percentiles[974]],
        "positive_fraction": sum(delta > 0 for delta in deltas) / repeats, "deltas": deltas,
        "absent_class": "AP=0, included in the 12-class mean",
    }


def metric_delta(after, before):
    return {metric: after[metric] - before[metric] for metric in METRICS}


def compare(results, baseline):
    paired = {}
    for mode in MODES:
        if all(mode in results[model] for model in MODELS):
            paired[mode] = {
                key: metric_delta(results["e04"][mode]["thresholds"][key]["competition"],
                                  results["e03"][mode]["thresholds"][key]["competition"])
                for key in THRESHOLDS
            }
    single = {
        model: {key: row["competition"] for key, row in results[model]["single"]["thresholds"].items()}
        for model in MODELS
    }
    gains = {
        model: {
            "single_low_minus_e05": metric_delta(single[model][PRIMARY], baseline[model]),
            "single_low_minus_single_025": metric_delta(single[model][PRIMARY], single[model]["0.25"]),
            "single_025_minus_e05": metric_delta(single[model]["0.25"], baseline[model]),
            "multi_minus_single": {
                key: metric_delta(row["competition"], single[model][key])
                for key, row in results[model].get("multi", {}).get("thresholds", {}).items()
            },
        }
        for model in MODELS
    }
    best = {}
    for model, modes in results.items():
        best[model] = {}
        for mode, row in modes.items():
            scores = {key: item["competition"]["mAP50-95"] for key, item in row["thresholds"].items()}
            best[model][mode] = [key for key, score in scores.items() if score == max(scores.values())]

    mode_means = {
        mode: mean(results[model][mode]["thresholds"][PRIMARY]["competition"]["mAP50-95"] for model in MODELS)
        for mode in paired
    }
    # Use one configuration for both models. Favor single-label on a mode tie.
    mode = max(mode_means, key=mode_means.get)
    difference = paired[mode][PRIMARY]["mAP50-95"]
    return {
        "paired_e04_minus_e03": paired,
        "gains": gains,
        "best_thresholds": best,
        "validation_choice": {
            "mode": mode, "threshold": PRIMARY, "mean_mAP50-95_by_mode": mode_means,
            "model": "e04" if difference > 0 else "e03" if difference < 0 else None,
            "e04_minus_e03": difference,
        },
    }


def read_e05_baseline(path, weights, images, retained_above_one):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if (data["validation_images"] != len(images)
            or data["gt_ingestion"]["retained_above_one"] != retained_above_one
            or any(data["inference"][key] != value for key, value in PREDICT_OPTIONS.items())):
        raise ValueError(f"Incompatible E05 validation or inference settings: {path}")
    baseline = {}
    for model, checkpoint in weights.items():
        record = data["results"][model]
        if (PureWindowsPath(record["checkpoint"]).parts[-3:] != checkpoint.parts[-3:]
                or list(record["box_counts"]["per_image"]) != [image.stem for image in images]):
            raise ValueError(f"E05 checkpoint identity or validation image order differs for {model}: {path}")
        baseline[model] = {metric: record["competition"][metric] for metric in METRICS}
    return baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for model in MODELS:
        parser.add_argument(f"--{model}", type=Path, required=True, help="Path to the E05 best.pt")
    parser.add_argument("--val-list", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True, help="Train2000 directory")
    parser.add_argument("--e05-comparison", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New results directory, with an existing parent")
    parser.add_argument("--device", default="0")
    parser.add_argument("--bootstrap-repeats", type=int, default=1000, help="At least two paired resamples")
    parser.add_argument("--reuse-candidates", type=Path, help="Existing E06 results directory to score without inference")
    args = parser.parse_args()
    if args.bootstrap_repeats < 2:
        parser.error("--bootstrap-repeats must be at least 2")
    weights = {model: getattr(args, model).resolve(strict=True) for model in MODELS}
    if len(set(weights.values())) != len(MODELS) or any(
        path.name != "best.pt" or not path.is_file() or not path.stat().st_size for path in weights.values()
    ):
        parser.error("Provide distinct, nonempty best.pt files for E03 and E04")

    dataset = args.dataset.resolve(strict=True)
    manifest = args.val_list.resolve(strict=True)
    images = validation_images(manifest, dataset)
    output = args.output.resolve()
    output.mkdir()
    write_json(output / "process.json", {"pid": os.getpid(), "started_utc": datetime.now(timezone.utc).isoformat()})
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_CONFIG_DIR"] = str(output / "ultralytics-settings")
    from ultralytics.data.utils import img2label_paths

    ground_truth = {}
    retained_above_one = 0
    gt_hash = sha256()
    for image, label in zip(images, img2label_paths([str(path) for path in images])):
        boxes, above_one = read_labels(Path(label))
        ground_truth[image.stem] = boxes
        retained_above_one += above_one
        gt_hash.update(repr((image.stem, boxes)).encode("utf-8"))
    baseline_path = args.e05_comparison.resolve(strict=True)
    baseline = read_e05_baseline(baseline_path, weights, images, retained_above_one)
    validation = {
        "validation_list": str(manifest), "dataset": str(dataset), "n_images": len(images),
        "manifest_sha256": sha256(manifest.read_bytes()).hexdigest(), "gt_boxes_sha256": gt_hash.hexdigest(),
        "gt_ingestion": {"max_normalized_coordinate": GT_COORD_MAX, "retained_above_one": retained_above_one},
    }
    models = {
        model: {**MODELS[model], "checkpoint": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}
        for model, path in weights.items()
    }
    inference = {**INFERENCE, "pre_nms_max_nms": PRE_NMS_CAP, "submission_max_boxes": MAX_BOXES}
    if args.reuse_candidates:
        source = args.reuse_candidates.resolve(strict=True)
        collected = json.loads((source / "inference.json").read_text(encoding="utf-8"))
        for key, expected in (("models", models), ("validation", validation), ("inference", inference)):
            if collected[key] != expected:
                raise ValueError(f"Saved E06 candidate input mismatch ({key}): {source}")
    else:
        source = output
        status = {model: {} for model in MODELS}
        for mode in MODES:
            for model, checkpoint in weights.items():
                print(f"Collecting {model}/{mode}: {checkpoint}", flush=True)
                try:
                    dropped = collect_candidates(checkpoint, images, args.device, mode, candidate_path(source, model, mode))
                except MultiLabelUnsupported as error:
                    if mode != "multi":
                        raise
                    print(f"{model}/{mode} unsupported: {error}", flush=True)
                    status[model][mode] = {"executed": False, "reason": str(error)}
                else:
                    status[model][mode] = {"executed": True, "dropped_noninteger_classes": dropped}
        collected = {
            "models": models, "validation": validation, "inference": inference,
            "device": args.device, "modes": status,
        }
        write_json(source / "inference.json", collected)

    results = {model: {} for model in MODELS}
    primary = {}
    anomalies = []
    for model, modes in collected["modes"].items():
        for mode, status in modes.items():
            if not status["executed"]:
                anomalies.append(f"{model}/{mode}: {status['reason']}")
                continue
            print(f"Scoring {model}/{mode} from saved candidates", flush=True)
            summary, predictions = scan_thresholds(ground_truth, candidate_path(source, model, mode))
            results[model][mode] = summary
            counts = summary["candidate_counts"]
            if counts["at_collection_cap"]:
                anomalies.append(f"{model}/{mode}: {counts['at_collection_cap']} images reached the candidate cap")
            if counts["invalid"] or status["dropped_noninteger_classes"]:
                anomalies.append(f"{model}/{mode}: {counts['invalid']} invalid saved boxes and "
                                 f"{status['dropped_noninteger_classes']} non-integer classes excluded")
            if mode == "single":
                primary[model] = predictions

    comparison = {
        **collected, "candidate_source": str(source), "reused_candidates": bool(args.reuse_candidates),
        "e05_reference": {"path": str(baseline_path), "scores": baseline},
        "results": results, **compare(results, baseline), "anomalies": anomalies,
    }
    print(f"Starting {args.bootstrap_repeats} paired bootstrap resamples", flush=True)
    comparison["bootstrap"] = paired_bootstrap(ground_truth, primary["e03"], primary["e04"], args.bootstrap_repeats)
    write_json(output / "comparison.json", comparison)
    print(f"Results: {output / 'comparison.json'}", flush=True)


if __name__ == "__main__":
    main()
