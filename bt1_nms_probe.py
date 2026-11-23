"""Compare raw BT1-B candidates with two fixed NMS thresholds on the E05 holdout."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from e05_competition_eval import Box, CLASSES, MAX_BOXES, read_labels, score_competition, valid_box, validation_images, write_json
from e06_inference_eval import INFERENCE, PRE_NMS_CAP
from make_results_zip import check_archive, comparison_metrics, write_archive
from postproc_eval import above_cutoff, submit
from bt1ab_candidate_eval import (
    FOUR, WBF_IOU, decode_members, delta_pp, fuse, load_cache, reference_metrics, top100_coverage,
)


MODEL = Path("runs/rgbdt/bt1-rgb-yolo11s-1024-b4-60ep/weights/best.pt")
NMS_IOUS = (0.70, 0.80)
def nms_probe_predictor():
    """Return a predictor that captures raw and fixed-threshold NMS results per image."""
    from ultralytics.models.yolo.detect.predict import DetectionPredictor
    from ultralytics.utils import ops
    from ultralytics.utils.nms import non_max_suppression

    class NmsProbePredictor(DetectionPredictor):
        def postprocess(self, preds, img, orig_imgs, **kwargs):
            if getattr(self.model, "end2end", False):
                raise ValueError("NMS probe requires a checkpoint that uses standard NMS.")
            raw_preds = preds[0] if isinstance(preds, (tuple, list)) else preds
            if raw_preds.ndim != 3 or raw_preds.shape[1] != 4 + len(CLASSES):
                raise ValueError(f"Expected raw best-class detection scores, got {tuple(raw_preds.shape)}")
            if not isinstance(orig_imgs, list):
                from ultralytics.utils import ops as predictor_ops
                orig_imgs = predictor_ops.convert_torch2numpy_batch(orig_imgs)[..., ::-1]
            raw_candidates = []
            for index, original in enumerate(orig_imgs):
                decoded = raw_preds[index].transpose(0, 1)
                boxes = ops.xywh2xyxy(decoded[:, :4]).clone()
                confidence, category = decoded[:, 4:].max(1)
                keep = confidence > self.args.conf
                boxes, confidence, category = boxes[keep], confidence[keep], category[keep]
                if confidence.numel() > PRE_NMS_CAP:
                    keep = confidence.argsort(descending=True)[:PRE_NMS_CAP]
                    boxes, confidence, category = boxes[keep], confidence[keep], category[keep]
                boxes = ops.scale_boxes(img.shape[2:], boxes, original.shape)
                height, width = original.shape[:2]
                xywh = ops.xyxy2xywh(boxes)
                xywh[:, [0, 2]] /= width
                xywh[:, [1, 3]] /= height
                raw_candidates.append([
                    Box(int(c), tuple(map(float, xywh_row)), float(conf))
                    for c, xywh_row, conf in zip(category.tolist(), xywh.tolist(), confidence.tolist())
                ])
            variants = {"pre_nms": raw_candidates}
            for threshold in NMS_IOUS:
                variants[f"nms_{threshold:.2f}"] = non_max_suppression(
                    preds.clone() if hasattr(preds, "clone") else tuple(
                        item.clone() if hasattr(item, "clone") else item for item in preds
                    ), self.args.conf, threshold, self.args.classes, self.args.agnostic_nms,
                    max_det=1000, max_nms=PRE_NMS_CAP, nc=len(self.model.names),
                )
            self.candidates = getattr(self, "candidates", {})
            normal_results = None
            for name, detections in variants.items():
                if name == "pre_nms":
                    stems = self.batch[0]
                    for stem, boxes in zip(stems, detections):
                        self.candidates.setdefault(name, {})[Path(stem).stem] = boxes
                else:
                    results = self.construct_results(detections, img, orig_imgs)
                    if name == "nms_0.70":
                        normal_results = results
                    for result in results:
                        self.candidates.setdefault(name, {})[Path(result.path).stem] = [
                            Box(int(category), tuple(xywh), float(confidence))
                            for category, xywh, confidence in zip(
                                result.boxes.cls.tolist(), result.boxes.xywhn.tolist(), result.boxes.conf.tolist()
                            )
                        ]
            return normal_results

    return NmsProbePredictor


def collect_candidates(checkpoint, images, device):
    from ultralytics import YOLO

    model = YOLO(str(checkpoint))
    from e05_competition_eval import CLASSES

    if (model.task != "detect" or model.names != dict(enumerate(CLASSES))
            or model.model.yaml.get("channels") != 3):
        raise ValueError(f"Expected a three-channel BT1-B detection checkpoint: {checkpoint}")
    predictor_type = nms_probe_predictor()
    all_candidates = {"pre_nms": {}, "nms_0.70": {}, "nms_0.80": {}}
    for index, image in enumerate(images, 1):
        model.predict(
            source=str(image), stream=False, device=device, predictor=predictor_type,
            save=False, verbose=False, **{**INFERENCE, "imgsz": 1024, "max_det": 1000},
        )
        for name, boxes in model.predictor.candidates.items():
            all_candidates[name].update(boxes)
        model.predictor.candidates.clear()
        if index % 100 == 0:
            print(f"{Path(checkpoint).parents[1].name}: {index}/{len(images)}", flush=True)
    expected = {path.stem for path in images}
    if any(set(per_image) != expected for per_image in all_candidates.values()):
        raise RuntimeError("NMS probe did not capture every candidate stage for every holdout image.")
    return all_candidates


def evaluate_fusion(candidates, cache_path, holdout_hash, truth, output, reference):
    cache = load_cache(cache_path, holdout_hash, truth.keys())
    members = decode_members(cache, FOUR)
    results = {}
    for stage in ("nms_0.70", "nms_0.80"):
        replaced = candidates[stage]
        fused = {
            stem: fuse([
                replaced[stem] if name == "b1024" else members[name][stem] for name in FOUR
            ], WBF_IOU)
            for stem in truth
        }
        before = {stem: list(filter(valid_box, above_cutoff(boxes))) for stem, boxes in fused.items()}
        after = {stem: submit(boxes, 0) for stem, boxes in fused.items()}
        archive = output / f"fusion_{stage}.zip"
        write_archive(after, archive)
        score = score_competition(truth, check_archive(archive, truth))
        metrics = comparison_metrics(score)
        results[stage] = {
            "replaced_member": "b1024", "members": FOUR, "metrics": metrics,
            "competition_score": score,
            "top100_coverage": top100_coverage(truth, before, after),
        }
    baseline = results["nms_0.70"]["metrics"]
    for result in results.values():
        result["delta_vs_fusion_nms_0.70_percentage_points"] = delta_pp(result["metrics"], baseline)
        if reference:
            result["delta_vs_verified_four_percentage_points"] = delta_pp(result["metrics"], reference)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-list", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--reference", type=Path, help="Comparison JSON from the verified four-member run")
    parser.add_argument("--fusion-cache", type=Path,
                        help="BT1-A/B candidate cache for replaying four-member WBF with the measured B1024 variants")
    args = parser.parse_args()

    started = perf_counter()
    manifest = args.val_list.resolve(strict=True)
    dataset = args.dataset.resolve(strict=True)
    checkpoint = args.model.resolve(strict=True)
    images = validation_images(manifest, dataset)
    truth = {image.stem: read_labels(dataset / "labels" / f"{image.stem}.txt")[0] for image in images}
    manifest_hash = sha256(manifest.read_bytes()).hexdigest()
    reference = reference_metrics(args.reference, manifest_hash) if args.reference else None
    args.output.mkdir(parents=True)
    candidates = collect_candidates(checkpoint, images, args.device)
    with gzip.open(args.output / "nms_candidates.json.gz", "wt", encoding="utf-8") as stream:
        json.dump({stage: {stem: [[box.category, *box.xywh, box.confidence] for box in boxes]
                          for stem, boxes in per_image.items()}
                   for stage, per_image in candidates.items()}, stream, separators=(",", ":"), allow_nan=False)
    results = {}
    for stage, boxes in candidates.items():
        submitted = {stem: submit(per_image, 0) for stem, per_image in boxes.items()}
        archive = args.output / f"{stage}.zip"
        write_archive(submitted, archive)
        score = score_competition(truth, check_archive(archive, truth))
        results[stage] = {
            "candidate_boxes": sum(map(len, boxes.values())),
            "metrics": comparison_metrics(score),
            "competition_score": score,
            "top100_coverage": top100_coverage(
                truth,
                {stem: list(filter(valid_box, above_cutoff(per_image))) for stem, per_image in boxes.items()},
                submitted,
            ),
        }
        if stage != "pre_nms":
            results[stage]["coverage_vs_pre_nms"] = top100_coverage(
                truth,
                {stem: list(filter(valid_box, above_cutoff(per_image)))
                 for stem, per_image in candidates["pre_nms"].items()},
                {stem: list(filter(valid_box, above_cutoff(per_image))) for stem, per_image in boxes.items()},
            )
        print(f"{stage}: mAP50-95={results[stage]['metrics']['mAP50-95']:.6f}", flush=True)

    baseline = results["nms_0.70"]["metrics"]
    for stage, result in results.items():
        result["delta_vs_nms_0.70_percentage_points"] = delta_pp(result["metrics"], baseline)
        if reference:
            result["delta_vs_verified_four_percentage_points"] = delta_pp(result["metrics"], reference)
    fusion_results = None
    if args.fusion_cache:
        fusion_results = evaluate_fusion(
            candidates, args.fusion_cache, manifest_hash, truth, args.output, reference,
        )

    write_json(args.output / "comparison.json", {
        "checkpoint": str(checkpoint), "holdout_sha256": manifest_hash,
        "images": len(images), "device": args.device,
        "inference_options": {**INFERENCE, "imgsz": 1024, "max_det": 1000,
                              "pre_nms_max_nms": PRE_NMS_CAP, "nms_iou_thresholds": NMS_IOUS},
        "candidate_stages": "best-class confidence-filtered pre-NMS candidates and fixed-NMS outputs",
        "submission_max_boxes": MAX_BOXES, "total_seconds": perf_counter() - started,
        "stages": results, "fusion": fusion_results,
    })


if __name__ == "__main__":
    main()
