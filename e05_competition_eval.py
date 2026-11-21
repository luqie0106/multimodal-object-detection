"""Compare three RGBDT checkpoints on the fixed holdout under the contest rules."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import combinations
import json
from math import isfinite
import os
from pathlib import Path, PureWindowsPath
from statistics import mean


CLASSES = (
    "person", "boat", "animal", "seat", "sign", "bicycle", "car", "ball",
    "light", "garbage can", "uav", "tricycle",
)
IOU_THRESHOLDS = tuple(i / 100 for i in range(50, 100, 5))
MAX_BOXES = 100
EXPERIMENTS = ("e02", "e03", "e04")
HOLDOUT_SIZE = 600
GT_COORD_MAX = 1.01  # Ultralytics verify_image_label allows 1% above the normalized range.
PREDICT_OPTIONS = {
    "imgsz": 1024, "batch": 1, "rect": True, "half": False, "conf": 0.25, "iou": 0.7,
    "max_det": MAX_BOXES, "agnostic_nms": False, "augment": False,
}


@dataclass(frozen=True)
class Box:
    category: int
    xywh: tuple[float, float, float, float]
    confidence: float = 1.0

    @property
    def xyxy(self):
        x, y, w, h = self.xywh
        return x - w / 2, y - h / 2, x + w / 2, y + h / 2


def valid_box(box, *, max_coordinate=1.0):
    return (0 <= box.category < len(CLASSES) and all(0 <= v <= max_coordinate for v in box.xywh)
            and box.xywh[2] > 0 and box.xywh[3] > 0 and 0 <= box.confidence <= 1)


def top_predictions(boxes):
    return sorted(filter(valid_box, boxes), key=lambda box: -box.confidence)[:MAX_BOXES]


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    overlap = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - overlap
    return overlap / union if union > 0 else 0.0


def ap101(matches, gt_count):
    """Use the PDF's strict recall > sampling point and a zero for an empty envelope."""
    if not gt_count:
        return 0.0
    recall_numerators, envelope = [], []
    for rank, matched in enumerate(matches, 1):
        if matched:
            tp = len(envelope) + 1
            recall_numerators.append(100 * tp)
            envelope.append(tp / rank)
    envelope.append(0.0)
    for index in range(len(envelope) - 2, -1, -1):
        envelope[index] = max(envelope[index], envelope[index + 1])
    return mean(envelope[bisect_right(recall_numerators, point * gt_count)] for point in range(101))


def score_competition(ground_truth, predictions):
    """Score normalized boxes keyed by image ID, using all twelve classes."""
    targets = defaultdict(list)
    counts = Counter()
    ranked = defaultdict(list)
    for image, boxes in ground_truth.items():
        for box in boxes:
            targets[image, box.category].append(box.xyxy)
            counts[box.category] += 1
    for image, boxes in predictions.items():
        for box in top_predictions(boxes):
            ranked[box.category].append((image, box.confidence, box.xyxy))

    ap = {}
    for category in range(len(CLASSES)):
        overlaps = []
        for image, _, coords in sorted(ranked[category], key=lambda row: -row[1]):
            candidates = [(index, iou(coords, gt)) for index, gt in enumerate(targets[image, category])]
            candidates.sort(key=lambda pair: -pair[1])
            overlaps.append((image, candidates))
        scores = []
        for threshold in IOU_THRESHOLDS:
            used = set()
            matches = []
            for image, candidates in overlaps:
                match = next(((image, index) for index, overlap in candidates
                              if overlap >= threshold and (image, index) not in used), None)
                matches.append(match is not None)
                if match is not None:
                    used.add(match)
            scores.append(ap101(matches, counts[category]))
        ap[category] = scores
    return summarize_ap(ap)


def summarize_ap(ap):
    by_threshold = [mean(values) for values in zip(*ap.values())] if ap else [0.0] * len(IOU_THRESHOLDS)
    return {
        "mAP50": by_threshold[0],
        "mAP50-95": mean(by_threshold),
        "AP75": by_threshold[IOU_THRESHOLDS.index(0.75)],
        "by_iou": dict(zip((f"{t:.2f}" for t in IOU_THRESHOLDS), by_threshold)),
        "per_class": {
            CLASSES[c]: {"AP50": values[0], "AP50-95": mean(values),
                         "AP75": values[IOU_THRESHOLDS.index(0.75)],
                         "by_iou": dict(zip((f"{t:.2f}" for t in IOU_THRESHOLDS), values))}
            for c, values in ap.items()
        },
    }


def validation_images(manifest, dataset):
    """Rebase the E02 split snapshot from its original Windows dataset root."""
    root_parts = ("datasets", "train2000", "visible")
    images = []
    for line in manifest.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        parts = PureWindowsPath(line.strip()).parts
        lower = tuple(part.casefold() for part in parts)
        prefix = next((i + len(root_parts) for i in range(len(parts))
                       if lower[i:i + len(root_parts)] == root_parts), None)
        if prefix is None or prefix == len(parts) or ".." in parts[prefix:]:
            raise ValueError(f"Expected a Train2000/visible image in {manifest}: {line}")
        images.append(dataset.joinpath("visible", *parts[prefix:]))
    if len(images) != HOLDOUT_SIZE or len({p.stem.casefold() for p in images}) != HOLDOUT_SIZE:
        raise ValueError(f"Expected {HOLDOUT_SIZE} distinct validation image stems in {manifest}")
    return images


def read_labels(path):
    boxes = []
    above_one = 0
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            category, x, y, w, h = line.split()
            box = Box(int(category), (float(x), float(y), float(w), float(h)))
            if not valid_box(box, max_coordinate=GT_COORD_MAX):
                raise ValueError("out-of-range class or box")
        except ValueError as error:
            raise ValueError(f"Invalid GT at {path}:{number}: {error}") from error
        boxes.append(box)
        above_one += any(value > 1.0 for value in box.xywh)
    return boxes, above_one


def score_native(ground_truth, predictions, image_shapes, output):
    """Reuse validator matching and DetMetrics in original image pixel coordinates."""
    import numpy as np
    import torch
    from ultralytics.models.yolo.detect.val import DetectionValidator
    from ultralytics.utils.metrics import DetMetrics

    validator = DetectionValidator(save_dir=output, args={"plots": False, "conf": PREDICT_OPTIONS["conf"]})
    names = dict(enumerate(CLASSES))
    metrics = DetMetrics(names=names)
    for image, labels in ground_truth.items():
        boxes = predictions[image]
        height, width = image_shapes[image]
        scale = torch.tensor([width, height, width, height])
        target = {"cls": torch.tensor([b.category for b in labels]),
                  "bboxes": torch.tensor([b.xyxy for b in labels]).reshape(-1, 4) * scale}
        pred = {"cls": torch.tensor([b.category for b in boxes]),
                "bboxes": torch.tensor([b.xyxy for b in boxes]).reshape(-1, 4) * scale}
        metrics.update_stats({
            **validator._process_batch(pred, target),
            "target_cls": target["cls"].numpy(),
            "target_img": np.unique(target["cls"].numpy()),
            "conf": np.array([b.confidence for b in boxes]),
            "pred_cls": pred["cls"].numpy(),
        })
    metrics.process()
    return summarize_ap(dict(zip(metrics.box.ap_class_index, metrics.box.all_ap.tolist())))


def predict(weights, images, device, output):
    from ultralytics import YOLO

    model = YOLO(str(weights))
    if model.task != "detect" or model.names != dict(enumerate(CLASSES)) or model.model.yaml.get("channels") != 7:
        raise ValueError(f"Expected a seven-channel detection checkpoint with the contest classes: {weights}")
    output.mkdir()
    labels_dir = output / "labels"
    labels_dir.mkdir()
    predictions = {}
    image_shapes = {}
    results = model.predict(
        source=[str(path) for path in images], stream=True, device=device, save=False,
        verbose=False, **PREDICT_OPTIONS,
    )
    for index, result in enumerate(results, 1):
        image = Path(result.path).stem
        raw = [Box(int(c), tuple(coords), confidence) for c, coords, confidence in zip(
            result.boxes.cls.tolist(), result.boxes.xywhn.tolist(), result.boxes.conf.tolist()
        ) if isfinite(c) and c == int(c)]
        rows = top_predictions(raw)
        predictions[image] = rows
        image_shapes[image] = result.orig_shape
        (labels_dir / f"{image}.txt").write_text(
            "".join(" ".join(map(str, (box.category, *box.xywh, box.confidence))) + "\n" for box in rows),
            encoding="utf-8",
        )
        if index % 50 == 0:
            print(f"{weights.parents[1].name}: {index}/{len(images)}", flush=True)
    if set(predictions) != {path.stem for path in images}:
        raise RuntimeError(f"Prediction stream did not cover the fixed holdout: {weights}")
    return predictions, image_shapes


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in EXPERIMENTS:
        parser.add_argument(f"--{name}", type=Path, required=True, help="Path to this run's best.pt")
    parser.add_argument("--val-list", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True, help="Train2000 directory")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    weights = {name: getattr(args, name).resolve(strict=True) for name in EXPERIMENTS}
    if len(set(weights.values())) != len(EXPERIMENTS) or any(
        path.name != "best.pt" or not path.is_file() or not path.stat().st_size for path in weights.values()
    ):
        parser.error("Provide three distinct, nonempty best.pt files")
    images = validation_images(args.val_list, args.dataset.resolve(strict=True))
    args.output.mkdir(parents=False, exist_ok=False)
    write_json(args.output / "process.json", {
        "pid": os.getpid(), "started_utc": datetime.now(timezone.utc).isoformat(),
    })
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_CONFIG_DIR"] = str(args.output.resolve() / "ultralytics-settings")
    from ultralytics.data.utils import img2label_paths

    ground_truth = {}
    retained_gt_above_one = 0
    for image, label in zip(images, img2label_paths([str(path) for path in images])):
        boxes, above_one = read_labels(Path(label))
        ground_truth[image.stem] = boxes
        retained_gt_above_one += above_one
    gt_ingestion = {"max_normalized_coordinate": GT_COORD_MAX, "retained_above_one": retained_gt_above_one}
    print(f"GT ingestion (coordinates preserved): {json.dumps(gt_ingestion)}", flush=True)
    results = {}
    for name, checkpoint in weights.items():
        print(f"{name}: {checkpoint}", flush=True)
        output = args.output / name
        predictions, image_shapes = predict(checkpoint, images, args.device, output)
        counts = {image: len(boxes) for image, boxes in predictions.items()}
        results[name] = {
            "checkpoint": str(checkpoint),
            "competition": score_competition(ground_truth, predictions),
            "native_diagnostic": score_native(ground_truth, predictions, image_shapes, output),
            "box_counts": {"mean": mean(counts.values()), "min": min(counts.values()),
                           "max": max(counts.values()), "empty": sum(n == 0 for n in counts.values()),
                           "at_cap": sum(n == MAX_BOXES for n in counts.values()), "per_image": counts},
        }
        write_json(output / "metrics.json", results[name])
    deltas = {
        f"{b}-{a}": {
            mode: {metric: results[b][mode][metric] - results[a][mode][metric]
                   for metric in ("mAP50", "mAP50-95", "AP75")}
            for mode in ("competition", "native_diagnostic")
        }
        for a, b in combinations(EXPERIMENTS, 2)
    }
    write_json(args.output / "comparison.json", {
        "validation_list": str(args.val_list.resolve()),
        "dataset": str(args.dataset.resolve()),
        "validation_images": len(images),
        "gt_ingestion": gt_ingestion,
        "inference": {"device": args.device, **PREDICT_OPTIONS},
        "results": results,
        "pairwise_deltas": deltas,
    })
    print(f"Results: {args.output / 'comparison.json'}", flush=True)


if __name__ == "__main__":
    main()
