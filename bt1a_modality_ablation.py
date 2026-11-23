"""Measure BT1-A's sensitivity to zeroing infrared and depth on the fixed holdout."""

import argparse
from functools import partial
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from e05_competition_eval import MAX_BOXES, read_labels, score_competition, validation_images, write_json
from e06_inference_eval import INFERENCE
from make_results_zip import check_archive, collect, comparison_metrics, write_archive
from postproc_eval import submit
from ultralytics.models.yolo.detect import DetectionPredictor


# The seven-channel loader preserves visible BGR, infrared BGR, then depth.
VARIANTS = {
    "full": (),
    "zero_ir": (3, 4, 5),
    "zero_depth": (6,),
    "zero_ir_depth": (3, 4, 5, 6),
}


class MaskedPredictor(DetectionPredictor):
    def __init__(self, *, zero_channels, **kwargs):
        super().__init__(**kwargs)
        self.zero_channels = list(zero_channels)

    def preprocess(self, images):
        tensor = super().preprocess(images)
        if tensor.shape[1] != 7:
            raise ValueError("Modality ablation requires a seven-channel checkpoint.")
        if self.zero_channels:
            tensor[:, self.zero_channels] = 0
        return tensor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--val-list", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    started = perf_counter()
    checkpoint = args.model.resolve(strict=True)
    dataset = args.dataset.resolve(strict=True)
    images = validation_images(args.val_list, dataset)
    truth = {image.stem: read_labels(dataset / "labels" / f"{image.stem}.txt")[0] for image in images}
    args.output.mkdir()
    results = {}
    for name, channels in VARIANTS.items():
        print(f"Running {name}", flush=True)
        predictor = partial(MaskedPredictor, zero_channels=channels)
        inference_started = perf_counter()
        predictions = collect(checkpoint, images, INFERENCE["imgsz"], args.device, predictor=predictor)
        inference_seconds = perf_counter() - inference_started
        archive = args.output / f"{name}.zip"
        write_archive({stem: submit(boxes, 0) for stem, boxes in predictions.items()}, archive)
        score = score_competition(truth, check_archive(archive, truth))
        metrics = comparison_metrics(score)
        baseline = results["full"] if name != "full" else None
        results[name] = {
            "zero_channels": channels,
            "inference_seconds": inference_seconds,
            "metrics": metrics,
            "competition_score": score,
            "delta_vs_full_percentage_points": {
                key: 100 * (value - baseline["metrics"][key]) for key, value in metrics.items()
            } if baseline else {},
        }
        print(f"{name}: holdout mAP50-95={metrics['mAP50-95']:.6f}", flush=True)

    write_json(args.output / "comparison.json", {
        "checkpoint": str(checkpoint),
        "holdout_sha256": sha256(args.val_list.read_bytes()).hexdigest(),
        "images": len(images),
        "device": args.device,
        "inference_options": INFERENCE,
        "mask_stage": "normalized BCHW model input after letterbox, including padding",
        "submission_max_boxes": MAX_BOXES,
        "total_seconds": perf_counter() - started,
        "variants": results,
    })


if __name__ == "__main__":
    main()
