"""Build a contest results.zip from one or more checkpoints, fused with WBF when several are given."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

from e05_competition_eval import Box, CLASSES, MAX_BOXES, read_labels, score_competition, valid_box, validation_images, write_json
from e06_inference_eval import INFERENCE
from postproc_eval import fuse, submit


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def horizontal_flip_predictor():
    from ultralytics.models.yolo.detect import DetectionPredictor

    class HorizontalFlipPredictor(DetectionPredictor):
        def pre_transform(self, images):
            return super().pre_transform([image[:, ::-1].copy() for image in images])

        def construct_result(self, pred, img, orig_img, img_path):
            result = super().construct_result(pred, img, orig_img, img_path)
            boxes = result.boxes.xyxy
            boxes[:, [0, 2]] = orig_img.shape[1] - boxes[:, [2, 0]]
            return result

    return HorizontalFlipPredictor


def collect(checkpoint, images, imgsz, device, *, predictor=None, stop_file=None):
    """Predict image by image so every result keeps its own path (the 3-channel list loader would not)."""
    from ultralytics import YOLO

    model = YOLO(str(checkpoint))
    if model.names != dict(enumerate(CLASSES)):
        raise ValueError(f"Checkpoint classes differ from the contest classes: {checkpoint}")
    seven = model.model.yaml.get("channels", 3) > 3  # any paired-image model (6-channel RGB+IR, 7-channel RGBDT)
    predictions = {}
    for index, image in enumerate(images, 1):
        if stop_file is not None and stop_file.is_file():
            print("Scoring stopped at an image boundary.", flush=True)
            raise SystemExit(75)
        result = model.predict(
            [str(image)] if seven else str(image), predictor=predictor, device=device, save=False, verbose=False,
            **{**INFERENCE, "imgsz": imgsz},
        )[0]
        if Path(result.path).stem != image.stem:
            raise ValueError(f"Prediction path {result.path} does not match {image}")
        predictions[image.stem] = [
            Box(int(c), tuple(xywhn), conf)
            for c, xywhn, conf in zip(result.boxes.cls.tolist(), result.boxes.xywhn.tolist(), result.boxes.conf.tolist())
        ]
        if index % 100 == 0:
            print(f"{Path(checkpoint).parents[1].name}: {index}/{len(images)}", flush=True)
    return predictions


def write_archive(predictions, archive):
    """Write one TXT per image (empty when nothing is detected) into a flat results.zip."""
    with ZipFile(archive, "w", ZIP_DEFLATED) as zf:
        for stem, boxes in sorted(predictions.items()):
            rows = "".join(
                f"{box.category} " + " ".join(f"{v:.8f}" for v in (*box.xywh, box.confidence)) + "\n" for box in boxes
            )
            zf.writestr(f"{stem}.txt", rows)


def check_archive(archive, stems):
    """Re-read the archive as the grader would; raise on any rule violation and return the parsed boxes."""
    parsed = {}
    with ZipFile(archive) as zf:
        names = zf.namelist()
        if sorted(names) != sorted(f"{stem}.txt" for stem in stems):
            raise ValueError("Archive files differ from the expected image set (names must be flat <stem>.txt)")
        for name in names:
            rows = []
            for number, line in enumerate(zf.read(name).decode("utf-8").splitlines(), 1):
                fields = line.split()
                if len(fields) != 6:
                    raise ValueError(f"{name}:{number} expected 6 fields, found {len(fields)}")
                box = Box(int(fields[0]), tuple(map(float, fields[1:5])), float(fields[5]))
                if not valid_box(box):
                    raise ValueError(f"{name}:{number} is an invalid prediction: {line}")
                rows.append(box)
            if len(rows) > MAX_BOXES:
                raise ValueError(f"{name} has {len(rows)} boxes, the limit is {MAX_BOXES}")
            parsed[Path(name).stem] = rows
    return parsed


def comparison_metrics(score):
    return {
        "mAP50-95": score["mAP50-95"],
        "AP50": score["mAP50"],
        **{f"AP{iou}": score["by_iou"][f"0.{iou}"] for iou in (75, 90, 95)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", required=True, metavar="CHECKPOINT:IMGSZ[:hflip]")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--test-dir", type=Path, help="Test1000/visible")
    source.add_argument("--val-list", type=Path, help="Holdout list; also scores the archive")
    parser.add_argument("--dataset", type=Path, help="Train2000, required with --val-list")
    parser.add_argument("--baseline-results", type=Path, help="Compare against a holdout directory with results.zip and score.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wbf-iou", type=float, default=0.55)
    parser.add_argument("--cap", type=int, default=0, help="Guaranteed boxes per class before the 100-box fill")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    if args.val_list and not args.dataset:
        parser.error("--val-list requires --dataset")
    if args.baseline_results and not args.val_list:
        parser.error("--baseline-results requires --val-list")
    models = []
    for spec in args.model:
        flip = spec.endswith(":hflip")
        model_spec = spec.removesuffix(":hflip")
        path, _, imgsz = model_spec.rpartition(":")
        models.append((Path(path).resolve(strict=True), int(imgsz), flip))

    if args.test_dir:
        images = sorted(path for path in args.test_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    else:
        images = validation_images(args.val_list, args.dataset.resolve(strict=True))
    stems = [image.stem for image in images]
    if len(set(stems)) != len(stems):
        raise ValueError("Duplicate image stems would overwrite prediction files")
    started = perf_counter()
    if args.val_list:
        truth = {stem: read_labels(args.dataset / "labels" / f"{stem}.txt")[0] for stem in stems}
    if args.baseline_results:
        baseline_predictions = check_archive(args.baseline_results / "results.zip", stems)
        baseline_score = score_competition(truth, baseline_predictions)
        recorded_score = json.loads((args.baseline_results / "score.json").read_text(encoding="utf-8"))
        if baseline_score != recorded_score:
            raise ValueError(f"Baseline archive does not reproduce the recorded score: {args.baseline_results}")

    args.output.mkdir()
    per_model, members = [], []
    for path, imgsz, flip in models:
        member_started = perf_counter()
        predictor = horizontal_flip_predictor() if flip else None
        per_model.append(collect(path, images, imgsz, args.device, predictor=predictor))
        member = {"checkpoint": str(path), "imgsz": imgsz, "inference_seconds": perf_counter() - member_started}
        if flip:
            member["horizontal_flip"] = True
        members.append(member)
    final = {}
    for stem in stems:
        boxes = per_model[0][stem] if len(per_model) == 1 else fuse([model[stem] for model in per_model], args.wbf_iou)
        final[stem] = submit(boxes, args.cap)
    archive = args.output / "results.zip"
    write_archive(final, archive)
    parsed = check_archive(archive, stems)
    print(f"{archive}: {len(parsed)} files, {sum(map(len, parsed.values()))} boxes", flush=True)
    if args.val_list:
        score = score_competition(truth, parsed)
        write_json(args.output / "score.json", score)
        print(f"holdout mAP50-95={score['mAP50-95']:.6f} mAP50={score['mAP50']:.6f}", flush=True)
    if args.baseline_results:
        metrics = comparison_metrics(score)
        reference = comparison_metrics(baseline_score)
        delta = {key: 100 * (value - reference[key]) for key, value in metrics.items()}
        write_json(args.output / "comparison.json", {
            "baseline_results": str(args.baseline_results),
            "holdout_sha256": sha256(args.val_list.read_bytes()).hexdigest(),
            "images": len(stems),
            "baseline": reference,
            "experiment": metrics,
            "delta_percentage_points": delta,
            "per_class_delta_AP50-95_percentage_points": {
                name: 100 * (values["AP50-95"] - baseline_score["per_class"][name]["AP50-95"])
                for name, values in score["per_class"].items()
            },
            "baseline_images_at_submission_cap": sum(len(boxes) == MAX_BOXES for boxes in baseline_predictions.values()),
            "experiment_images_at_submission_cap": sum(len(boxes) == MAX_BOXES for boxes in parsed.values()),
            "inference_options": {key: value for key, value in INFERENCE.items() if key != "imgsz"},
            "device": args.device,
            "members": members,
            "wbf": {"iou": args.wbf_iou, "weights": [1] * len(models), "skip_box_thr": INFERENCE["conf"]}
            if len(models) > 1 else None,
            "class_quota": args.cap,
            "submission_max_boxes": MAX_BOXES,
            "inference_seconds": sum(member["inference_seconds"] for member in members),
            "total_seconds": perf_counter() - started,
        })
        print(f"baseline delta mAP50-95={delta['mAP50-95']:+.4f} pp", flush=True)


if __name__ == "__main__":
    main()
