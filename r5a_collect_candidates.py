"""Collect frozen R5-A evaluation candidates, including same-forward pre-NMS boxes."""

import argparse
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

from e05_competition_eval import Box, CLASSES
from e06_inference_eval import INFERENCE
from r3_long_eval import digest
from train_bt import rebase


INFERENCE_OPTIONS = {**INFERENCE, "imgsz": 1024, "conf": 0.001, "iou": 0.70, "max_det": 1000}
EXPERIMENTS = Path("mmd_r5a_experiments.json")
SPLIT = Path("runs/val/mmd-r5a-split.json")
DATASET = Path("datasets/Train2000")


def evaluation_images(split_path, dataset):
    split = json.loads(split_path.read_text(encoding="utf-8"))
    if split["status"] != "healthy":
        raise ValueError(f"R5-A split is {split['status']}")
    return [Path(rebase(path, dataset)) for path in split["splits"]["evaluate"]]


def read_predictions(result):
    return [[int(category), *map(float, xywh), float(confidence)] for category, xywh, confidence in zip(
        result.boxes.cls.tolist(), result.boxes.xywhn.tolist(), result.boxes.conf.tolist())]


def raw_predictions(preds, img, orig_imgs):
    from ultralytics.utils import ops

    raw = preds[0] if isinstance(preds, (tuple, list)) else preds
    if raw.ndim != 3 or raw.shape[1] != 4 + len(CLASSES):
        raise ValueError(f"Unexpected raw detection shape: {tuple(raw.shape)}")
    raw = raw.transpose(1, 2)
    found, counts = [], []
    for index, original in enumerate(orig_imgs):
        rows = raw[index]
        confidence, category = rows[:, 4:].max(dim=1)
        selected = confidence > INFERENCE_OPTIONS["conf"]
        counts.append(int(selected.sum()))
        boxes = rows[selected, :4].clone()
        confidence = confidence[selected]
        category = category[selected]
        if boxes.shape[0] > 1000:
            keep = confidence.argsort(descending=True)[:1000]
            boxes, confidence, category = boxes[keep], confidence[keep], category[keep]
        boxes = ops.xywh2xyxy(boxes)
        boxes = ops.scale_boxes(img.shape[2:], boxes, original.shape)
        boxes = ops.xyxy2xywh(boxes)
        boxes[:, [0, 2]] /= original.shape[1]
        boxes[:, [1, 3]] /= original.shape[0]
        found.append([[int(c), *map(float, b), float(s)] for b, s, c in zip(
            boxes.cpu().tolist(), confidence.cpu().tolist(), category.cpu().tolist())])
    return found, counts


def raw_predictor():
    from ultralytics.models.yolo.detect import DetectionPredictor
    from ultralytics.utils import ops

    class CandidatePredictor(DetectionPredictor):
        raw_by_image = None
        raw_counts_by_image = None

        def postprocess(self, preds, img, orig_imgs, **kwargs):
            raw_images = orig_imgs
            if not isinstance(raw_images, list):
                raw_images = ops.convert_torch2numpy_batch(raw_images)[..., ::-1]
            self.raw_by_image, self.raw_counts_by_image = raw_predictions(preds, img, raw_images)
            return super().postprocess(preds, img, orig_imgs, **kwargs)

    return CandidatePredictor


def reuse_candidates(output, experiment, spec, complete, complete_path, checkpoint_hash, split_hash, images):
    if not output.exists():
        return False
    with gzip.open(output, "rt", encoding="utf-8") as stream:
        bundle = json.load(stream)
    metadata = bundle["metadata"]
    expected = {
        "protocol": "r5a-candidates-v1", "experiment": experiment, "modality": spec["modality"],
        "p2": spec["p2"], "seed": spec["seed"], "split_sha256": split_hash,
        "manifest_sha256": complete["manifest_sha256"], "config_sha256": complete["config_sha256"],
        "training_complete_sha256": digest(complete_path), "checkpoint_sha256": checkpoint_hash,
        "completed_epochs": 60, "image_count": len(images), "pre_nms_saved_cap_per_image": 1000,
        "image_list_sha256": sha256("".join(f"{x.as_posix()}\n" for x in images).encode()).hexdigest(),
        "inference_options": INFERENCE_OPTIONS,
    }
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Existing candidate cache does not match the frozen run: {output}")
    if set(bundle["candidates"]) != {image.stem for image in images}:
        raise ValueError(f"Existing candidate cache image IDs differ from E: {output}")
    print(f"{experiment}: verified completed candidate cache and reused it", flush=True)
    return True


def collect(experiment, run, split_path, dataset, output, device):
    experiments = json.loads(EXPERIMENTS.read_text(encoding="utf-8"))["experiments"]
    spec = experiments[experiment]
    complete_path = run / "r5a_complete.json"
    complete = json.loads(complete_path.read_text(encoding="utf-8"))
    checkpoint = run / "weights" / "best.pt"
    split_hash = digest(split_path)
    config_hash = digest(EXPERIMENTS)
    if (complete["experiment"] != experiment or complete["manifest_sha256"] != split_hash
            or complete["config_sha256"] != config_hash or complete["completed_epochs"] != 60):
        raise ValueError(f"Training provenance does not match {experiment}")
    checkpoint_hash = digest(checkpoint)
    if checkpoint_hash != complete["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint hash differs from completed training record: {checkpoint}")
    split = json.loads(split_path.read_text(encoding="utf-8"))
    if split["status"] != "healthy":
        raise ValueError(f"R5-A split is {split['status']}")
    images = evaluation_images(split_path, dataset)
    if reuse_candidates(output, experiment, spec, complete, complete_path, checkpoint_hash, split_hash, images):
        return
    for image in images:
        if not image.is_file():
            raise FileNotFoundError(image)
        for modality in ("rgbir", "rgbdepth", "rgbdt"):
            if spec["modality"] == modality:
                for folder in ({"rgbir": ("infrared",), "rgbdepth": ("depth",),
                                "rgbdt": ("infrared", "depth")}[modality]):
                    paired = image.parents[1] / folder / image.name
                    if not paired.is_file():
                        raise FileNotFoundError(paired)

    import torch
    from ultralytics import YOLO

    model = YOLO(str(checkpoint))
    if model.task != "detect" or model.names != dict(enumerate(CLASSES)):
        raise ValueError(f"Unexpected detector task or class order: {checkpoint}")
    expected_channels = {"rgb": 3, "rgbir": 6, "rgbdepth": 4, "rgbdt": 7}[spec["modality"]]
    if int(model.model.yaml.get("channels", 3)) != expected_channels:
        raise ValueError(f"Expected {expected_channels} input channels for {spec['modality']}")

    predictor = raw_predictor()
    candidates = {}
    started = perf_counter()
    for index, image in enumerate(images, 1):
        result = model.predict(
            [str(image)] if expected_channels > 3 else str(image), predictor=predictor, device=device,
            save=False, verbose=False, **INFERENCE_OPTIONS,
        )[0]
        if Path(result.path).stem != image.stem or model.predictor.raw_by_image is None:
            raise ValueError(f"Prediction result does not match input image: {image}")
        candidates[image.stem] = {
            "pre_nms": model.predictor.raw_by_image[0],
            "pre_nms_count": model.predictor.raw_counts_by_image[0],
            "post_nms": read_predictions(result), "post_nms_count": len(result.boxes),
        }
        if index % 100 == 0:
            print(f"{experiment}: {index}/{len(images)}", flush=True)

    record = {
        "protocol": "r5a-candidates-v1", "experiment": experiment, "modality": spec["modality"],
        "p2": spec["p2"], "seed": spec["seed"], "split_sha256": split_hash,
        "manifest_sha256": complete["manifest_sha256"], "config_sha256": complete["config_sha256"],
        "training_complete_sha256": digest(complete_path),
        "checkpoint_sha256": checkpoint_hash, "completed_epochs": complete["completed_epochs"],
        "image_count": len(images), "pre_nms_saved_cap_per_image": 1000,
        "image_list_sha256": sha256("".join(f"{x.as_posix()}\n" for x in images).encode()).hexdigest(),
        "inference_options": INFERENCE_OPTIONS, "seconds": perf_counter() - started,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".tmp", dir=output.parent)
    os.close(descriptor)
    try:
        with gzip.open(temporary_name, "wt", encoding="utf-8") as stream:
            json.dump({"metadata": record, "candidates": candidates}, stream, allow_nan=False, separators=(",", ":"))
        Path(temporary_name).replace(output)
    finally:
        Path(temporary_name).unlink(missing_ok=True)
    print(f"{experiment}: wrote {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=("A0", "A1", "A2", "A3", "A4", "A5"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=SPLIT)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    collect(args.experiment, args.run, args.split, args.dataset, args.output, args.device)


if __name__ == "__main__":
    main()
