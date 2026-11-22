"""Offline post-processing on saved E06 candidates: class-aware top-100 and WBF of E03 with E04."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean
from struct import pack, unpack

from e05_competition_eval import (
    Box, CLASSES, MAX_BOXES, read_labels, score_competition, top_predictions, valid_box, validation_images, write_json,
)
from e06_inference_eval import PRIMARY, candidate_path, paired_bootstrap, read_candidates


CUTOFF = unpack("f", pack("f", float(PRIMARY)))[0]
E04_MAP = 0.298491
RARE = ("ball", "tricycle", "boat", "garbage can", "sign")
REGISTERED = ("e04/cap3", "wbf0.55/cap0", "wbf0.55/cap3")  # bootstrapped; fixed before any result was seen


def above_cutoff(boxes):
    return [box for box in boxes if box.confidence > CUTOFF]


def class_aware_top(boxes, k):
    """Keep the best k boxes of every class, then fill the 100-box limit by score."""
    if k == 0:
        return top_predictions(boxes)
    if k * len(CLASSES) > MAX_BOXES:
        raise ValueError(f"k={k} guarantees more than {MAX_BOXES} boxes")
    seen = Counter()
    kept, rest = [], []
    for box in sorted(filter(valid_box, boxes), key=lambda box: -box.confidence):
        if seen[box.category] < k:
            seen[box.category] += 1
            kept.append(box)
        else:
            rest.append(box)
    kept += rest[:MAX_BOXES - len(kept)]
    return sorted(kept, key=lambda box: -box.confidence)


def fuse(per_model, iou_thr, weights=None):
    from ensemble_boxes import weighted_boxes_fusion

    boxes, scores, labels = ([[f(box) for box in model] for model in per_model] for f in (
        lambda box: [min(max(v, 0.0), 1.0) for v in box.xyxy], lambda box: box.confidence, lambda box: box.category,
    ))
    fused, confidence, category = weighted_boxes_fusion(
        boxes, scores, labels, weights=weights, iou_thr=iou_thr, skip_box_thr=float(PRIMARY),
    )
    return [
        Box(int(c), ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1), min(float(s), 1.0))
        for (x1, y1, x2, y2), s, c in zip(fused, confidence, category)
    ]


def submit(boxes, k):
    return class_aware_top(above_cutoff(boxes), k)


def summarize(score):
    return {
        "mAP50-95": score["mAP50-95"], "mAP50": score["mAP50"], "AP75": score["AP75"],
        "rare_AP50-95": mean(score["per_class"][name]["AP50-95"] for name in RARE),
        "per_class_AP50-95": {name: values["AP50-95"] for name, values in score["per_class"].items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e06-results", type=Path, required=True)
    parser.add_argument("--val-list", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wbf-ious", type=float, nargs="+", default=[0.55, 0.65, 0.75])
    parser.add_argument("--caps", type=int, nargs="+", default=[0, 3, 5])
    parser.add_argument("--bootstrap-repeats", type=int, default=200)
    parser.add_argument("--bootstrap", nargs="*", default=list(REGISTERED), help="Variants to bootstrap; fix them before running")
    args = parser.parse_args()
    args.output.mkdir()

    dataset = args.dataset.resolve(strict=True)
    stems = [image.stem for image in validation_images(args.val_list, dataset)]
    truth = {stem: read_labels(dataset / "labels" / f"{stem}.txt")[0] for stem in stems}
    candidates = {
        model: {stem: read_candidates(candidate_path(args.e06_results, model, "single") / f"{stem}.txt") for stem in stems}
        for model in ("e03", "e04")
    }

    predictions = {model: {stem: submit(boxes[stem], 0) for stem in stems} for model, boxes in candidates.items()}
    scores = {model: summarize(score_competition(truth, predictions[model])) for model in predictions}
    if round(scores["e04"]["mAP50-95"], 6) != E04_MAP:
        raise ValueError("E04 saved candidates do not reproduce the E06 baseline")

    variants = {}
    for k in args.caps:
        if k:
            variants[f"e04/cap{k}"] = {stem: submit(candidates["e04"][stem], k) for stem in stems}
    for iou in args.wbf_ious:
        fused = {stem: fuse([candidates["e03"][stem], candidates["e04"][stem]], iou) for stem in stems}
        for k in args.caps:
            variants[f"wbf{iou}/cap{k}"] = {stem: submit(fused[stem], k) for stem in stems}
    for name, variant in variants.items():
        scores[name] = summarize(score_competition(truth, variant))
        print(f"{name}: mAP50-95={scores[name]['mAP50-95']:.6f}", flush=True)

    bootstrap = {}
    if unknown := [name for name in args.bootstrap if name not in variants]:
        raise ValueError(f"Cannot bootstrap unknown variants {unknown}; available: {sorted(variants)}")
    if args.bootstrap_repeats:
        for name in args.bootstrap:
            result = paired_bootstrap(truth, predictions["e04"], variants[name], args.bootstrap_repeats)
            bootstrap[name] = {key: result[key] for key in ("repeats", "mean", "percentile_95", "positive_fraction")}
    delta = {
        name: {key: score[key] - scores["e04"][key] for key in ("mAP50-95", "mAP50", "AP75", "rare_AP50-95")}
        for name, score in scores.items()
    }
    write_json(args.output / "postproc.json", {"scores": scores, "delta_vs_e04": delta, "bootstrap_vs_e04": bootstrap})


if __name__ == "__main__":
    main()
