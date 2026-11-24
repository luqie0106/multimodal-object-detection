"""Replay fixed BT1 caches, diagnose candidate losses, and score one RGB replacement."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter

from bt1ab_candidate_eval import WBF_IOU, decode_members, load_cache, maximum_matched_count
from bt1ab_followup_eval import FIVE, measure_case
from e05_competition_eval import Box, iou, read_labels, score_competition, valid_box, validation_images, write_json
from make_results_zip import collect
from postproc_eval import above_cutoff, fuse, submit

VAL = Path(".e02-split/multimodal_val_30.txt")
TRAIN = VAL.with_name("multimodal_train_70.txt")
BASE = Path("runs/val/bt1-followups")
CACHE = Path("runs/val/bt1ab-candidate-eval/candidates.json.gz")
FLIP = BASE / "tta/a1024_flip.json.gz"
NMS = BASE / "nms/nms_candidates.json.gz"
REFERENCE = BASE / "tta/comparison.json"
THRESHOLDS = (0.50, 0.75, 0.90, 0.95)


def read_gzip(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def sequence(stem):
    return re.sub(r"_\d+$", "", stem) if re.search(r"_\d+$", stem) else None


def manifest_groups(images):
    training = [Path(line.strip().replace(chr(92), "/")).stem for line in TRAIN.read_text().splitlines() if line.strip()]
    train_groups = {sequence(stem) for stem in training} - {None}
    validation = [image.stem for image in images]
    return {
        "train_images": len(training),
        "val_images": len(validation),
        "same_stem": sorted(set(training) & set(validation)),
        "val_named_sequence_images": sum(sequence(stem) is not None for stem in validation),
        "val_named_sequence_images_in_train_sequences": sum(sequence(stem) in train_groups for stem in validation),
        "shared_sequence_prefixes": sorted(train_groups & {sequence(stem) for stem in validation}),
        "definition": "Filename prefix before final underscore-delimited numeric frame; numeric-only names unclassified.",
    }


def load_members(holdout_hash, stems):
    members = decode_members(load_cache(CACHE, holdout_hash, stems), FIVE)
    flip = read_gzip(FLIP)
    if flip["holdout_sha256"] != holdout_hash or flip["predictions"].keys() != stems:
        raise ValueError("A flip cache does not match the holdout.")
    members["a1024_flip"] = unpack(flip["predictions"])
    return members


def unpack(rows):
    return {stem: [Box(row[0], tuple(row[1:5]), row[5]) for row in boxes] for stem, boxes in rows.items()}


def fused_boxes(members, stems):
    return {stem: fuse([boxes[stem] for boxes in members.values()], WBF_IOU) for stem in stems}


def coverage(truth, boxes, dimensions):
    counts = defaultdict(Counter)
    for stem, targets in truth.items():
        width, height = dimensions[stem]
        predictions = boxes[stem]
        overlaps = [[(idx, iou(gt.xyxy, pred.xyxy), pred.category == gt.category)
                     for idx, pred in enumerate(predictions)] for gt in targets]
        groups = defaultdict(list)
        for idx, gt in enumerate(targets):
            size = (gt.xywh[2] * gt.xywh[3] * width * height) ** 0.5
            band = "small" if size < 32 else "medium" if size < 96 else "large"
            for group in ("all", f"class/{gt.category}", f"shape/{width}x{height}", f"size/{band}"):
                groups[group].append(overlaps[idx])
        for group, rows in groups.items():
            counts[group]["gt"] += len(rows)
            for threshold in THRESHOLDS:
                same = [[idx for idx, affinity, match in row if affinity >= threshold and match] for row in rows]
                counts[group][f"{threshold:.2f}"] += maximum_matched_count(same)
                # This count isolates boxes with a qualifying wrong-class overlap and no same-class overlap.
                counts[group][f"wrong_class_only/{threshold:.2f}"] += sum(
                    not neighbors and any(affinity >= threshold and not match for _, affinity, match in row)
                    for row, neighbors in zip(rows, same)
                )
    return counts


def geometry_changes(truth, union, fused):
    changes = Counter()
    for stem, targets in truth.items():
        for gt in targets:
            best = [
                max((iou(gt.xyxy, box.xyxy) for box in stage[stem] if box.category == gt.category), default=0)
                for stage in (union, fused)
            ]
            key = "improved" if best[1] - best[0] > 1e-6 else "degraded" if best[0] - best[1] > 1e-6 else "unchanged"
            changes[key] += 1
    return changes


def image_scores(truth, predictions, dimensions):
    by_shape = defaultdict(list)
    for stem, (width, height) in dimensions.items():
        by_shape[f"{width}x{height}"].append(stem)
    return {
        shape: {"images": len(stems), "class_counts": Counter(gt.category for stem in stems for gt in truth[stem]),
                "score_all_12_classes": score_competition({stem: truth[stem] for stem in stems},
                                                          {stem: predictions[stem] for stem in stems})}
        for shape, stems in by_shape.items()
    }


def read_truth(images):
    import cv2

    truth, dimensions = {}, {}
    for image in images:
        truth[image.stem] = read_labels(image.parents[1] / "labels" / f"{image.stem}.txt")[0]
        frame = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        if frame is None:
            raise ValueError(f"Cannot decode holdout image: {image}")
        dimensions[image.stem] = (frame.shape[1], frame.shape[0])
    return truth, dimensions


def quality_screen(truth, before, members, top):
    """GT oracle and fixed ridge screen on identifiable sequence groups only."""
    import numpy as np

    def target(stem, box):
        return max((iou(box.xyxy, gt.xyxy) for gt in truth[stem] if gt.category == box.category), default=0.0)

    # Freeze the Top-100 candidate set for the oracle so it isolates ranking.
    oracle = {stem: [replace(box, confidence=target(stem, box)) for box in rows] for stem, rows in top.items()}
    result = {"oracle_fixed_top100": score_competition(truth, oracle), "exploratory_only": True}

    groups = sorted({sequence(stem) for stem in truth} - {None})
    if len(groups) < 3:
        return result
    rows, targets, folds, addresses = [], [], [], []
    group_fold = {group: index % 3 for index, group in enumerate(groups)}
    for stem in truth:
        group = sequence(stem)
        if group is None:
            continue
        for box in before[stem]:
            support = [max((iou(box.xyxy, other.xyxy) for other in predictions[stem]
                            if other.category == box.category), default=0.0) for predictions in members.values()]
            rows.append([1.0, box.confidence, box.xywh[2], box.xywh[3], *support])
            targets.append(target(stem, box))
            folds.append(group_fold[group])
            addresses.append((stem, box))
    matrix, targets, folds = np.asarray(rows), np.asarray(targets), np.asarray(folds)
    reranked = {stem: [] for stem in truth if sequence(stem) is not None}
    for fold in range(3):
        x = matrix[folds != fold]
        weights = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ targets[folds != fold])
        for idx, score in zip(np.flatnonzero(folds == fold), np.clip(matrix[folds == fold] @ weights, 0, 1)):
            stem, box = addresses[idx]
            reranked[stem].append(replace(box, confidence=float(score)))
    subset = {stem: truth[stem] for stem in reranked}
    paired_folds = []
    for fold in range(3):
        fold_truth = {stem: boxes for stem, boxes in subset.items() if group_fold[sequence(stem)] == fold}
        control = score_competition(fold_truth, {stem: top[stem] for stem in fold_truth})
        experiment = score_competition(fold_truth, {stem: reranked[stem] for stem in fold_truth})
        paired_folds.append({"images": len(fold_truth), "control": control, "reranked": experiment})
    result.update(screen_images=len(subset), screen_groups=group_fold,
                  paired_folds=paired_folds,
                  screen_reference=score_competition(subset, {stem: top[stem] for stem in subset}),
                  screen_rerank=score_competition(subset, reranked))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/Train2000"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-only", action="store_true", help="Summarize cache and manifests with no image/label access")
    parser.add_argument("--checkpoint", type=Path, help="Score checkpoint and fixed b1024 replacement, both at 1024")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    if args.checkpoint and args.cache_only:
        parser.error("--checkpoint requires images and labels")
    started = perf_counter()
    images = validation_images(VAL, args.dataset)
    stems = {image.stem: None for image in images}
    digest = sha256(VAL.read_bytes()).hexdigest()
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    if reference["holdout_sha256"] != digest:
        raise ValueError("Reference score uses another holdout.")
    metrics = reference["cases"]["six_plus_a_flip"]["metrics"]
    members = load_members(digest, stems.keys())
    args.output.mkdir(parents=True)
    report = {"holdout_sha256": digest, "reference": metrics, "groups": manifest_groups(images),
              "input_sha256": {str(path): sha256(path.read_bytes()).hexdigest()
                               for path in (CACHE, FLIP, REFERENCE) + (() if args.checkpoint else (NMS,))}}
    if args.checkpoint:
        truth, dimensions = read_truth(images)
        # Replay first, so an environment/configuration drift cannot pass as a model improvement.
        control = {stem: submit(rows, 0) for stem, rows in fused_boxes(members, stems).items()}
        baseline = measure_case(args.output, "six_control", control, stems, truth, metrics)
        if baseline["metrics"] != metrics:
            raise ValueError("Six-member replay differs from the historical score.")
        checkpoint = args.checkpoint.resolve(strict=True)
        inference_started = perf_counter()
        new = collect(checkpoint, images, 1024, args.device)
        report.update(checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
                      inference_imgsz=1024, inference_seconds=perf_counter() - inference_started,
                      replaced_slot="b1024", member_order=list(members))
        with gzip.open(args.output / "replacement_candidates.json.gz", "wt", encoding="utf-8") as stream:
            json.dump({stem: [[box.category, *box.xywh, box.confidence] for box in rows]
                       for stem, rows in new.items()}, stream, separators=(",", ":"), allow_nan=False)
        single = {stem: submit(new[stem], 0) for stem in stems}
        members["b1024"] = new
        replay = {stem: submit(rows, 0) for stem, rows in fused_boxes(members, stems).items()}
        report["cases"] = {"six_control": baseline}
        for name, predictions in (("single", single), ("replace_b1024", replay)):
            report["cases"][name] = measure_case(args.output, name, predictions, stems, truth, metrics)
            report["cases"][name]["by_resolution"] = image_scores(truth, predictions, dimensions)
            report["cases"][name]["coverage"] = coverage(truth, predictions, dimensions)
    else:
        nms = {name: unpack(rows) for name, rows in read_gzip(NMS).items()}
        if any(rows.keys() != stems.keys() for rows in nms.values()):
            raise ValueError("NMS cache image IDs do not match the holdout.")
        stages = {"b1024_pre_nms": nms["pre_nms"], "b1024_nms_0.70_probe": nms["nms_0.70"], **members}
        stages["member_union"] = {stem: [box for rows in members.values() for box in rows[stem]] for stem in stems}
        fused = fused_boxes(members, stems)
        before = stages["six_wbf"] = {stem: list(filter(valid_box, above_cutoff(rows))) for stem, rows in fused.items()}
        top = stages["six_top100"] = {stem: submit(rows, 0) for stem, rows in fused.items()}
        report["candidate_counts"] = {name: sum(map(len, boxes.values())) for name, boxes in stages.items()}
        report["input_sha256"][str(TRAIN)] = sha256(TRAIN.read_bytes()).hexdigest()
        if not args.cache_only:
            truth, dimensions = read_truth(images)
            report["coverage"] = {name: coverage(truth, boxes, dimensions) for name, boxes in stages.items()}
            report["wbf_geometry"] = geometry_changes(truth, stages["member_union"], before)
            report["six_by_resolution"] = image_scores(truth, top, dimensions)
            report["quality_screen"] = quality_screen(truth, before, members, top)
            report["cases"] = {}
            for name in ("a1024", "a1152", "b1024", "b1152", "six_top100"):
                predictions = {stem: submit(boxes, 0) for stem, boxes in stages[name].items()}
                case = measure_case(args.output, name, predictions, stems, truth, metrics)
                case["by_resolution"] = image_scores(truth, predictions, dimensions)
                report["cases"][name] = case
    report["elapsed_seconds"] = perf_counter() - started
    write_json(args.output / "comparison.json", report)


if __name__ == "__main__":
    main()
