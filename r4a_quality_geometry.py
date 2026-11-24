"""CPU replay and independent A/B/C screening for R4-A candidate quality."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from io import BytesIO
import json
from math import log, log1p
from pathlib import Path, PureWindowsPath
from random import Random
from zipfile import Path as ZipPath, ZipFile

import numpy as np

from e05_competition_eval import (
    Box, CLASSES, IOU_THRESHOLDS, iou, read_labels, score_competition, valid_box, validation_images, write_json,
)
from e06_inference_eval import INFERENCE, PRIMARY
from make_results_zip import check_archive, comparison_metrics, write_archive
from postproc_eval import CUTOFF, fuse, submit
from r3_evaluate import CACHE, FLIP, VAL, WBF_IOU, coverage, load_members, read_gzip, unpack
from r3_long_eval import digest
from r4a_scene_split import SEED, load_split


HISTORY = Path("runs/val/mmd-r3-r0r1-b2long-150ep-score")
WINNER = "replace_b2long_add_r0_r1"
FOLD_VIEWS = (("a1024", "a", 1024, False), ("b1024", "b", 1024, False),
              ("a1152", "a", 1152, False), ("b1152", "b", 1152, False),
              ("b1024_flip", "b", 1024, True), ("a1024_flip", "a", 1024, True))
INITIALIZATION_SHA256 = "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5"
FOLD_INFERENCE_OPTIONS = {key: value for key, value in INFERENCE.items() if key != "imgsz"}
RIDGE_STRENGTH = .01


@dataclass
class Cluster:
    box: Box
    members: list


def box_from_row(row):
    x1, y1, x2, y2 = row[4:]
    return Box(int(row[0]), ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1), min(float(row[1]), 1.0))


def trace_wbf(passes):
    """Retain memberships in the existing equal-weight, avg-confidence WBF."""
    from ensemble_boxes.ensemble_boxes_wbf import find_matching_box_fast, get_weighted_box, prefilter_boxes

    boxes = [[[min(max(v, 0.), 1.) for v in box.xyxy] for box in rows] for rows in passes]
    scores = [[box.confidence for box in rows] for rows in passes]
    labels = [[box.category for box in rows] for rows in passes]
    by_class = prefilter_boxes(boxes, scores, labels, np.ones(len(passes)), float(PRIMARY))
    all_rows, all_members = [], []
    for rows in by_class.values():
        centroids = np.empty((len(rows), 8))
        members = []
        for row in rows:
            index, _ = find_matching_box_fast(centroids[:len(members)], row, WBF_IOU)
            if index == -1:
                centroids[len(members)] = row
                members.append([row])
            else:
                members[index].append(row)
                centroids[index] = get_weighted_box(members[index], "avg")
        for row, cluster in zip(centroids, members):
            row[1] *= min(len(passes), len(cluster)) / len(passes)
            all_rows.append(row)
        all_members.extend(members)
    if not all_rows:
        return []
    rows = np.asarray(all_rows)
    return [Cluster(box_from_row(rows[i]), all_members[i]) for i in rows[:, 1].argsort()[::-1]]


def top_clusters(passes):
    clusters = trace_wbf(passes)
    by_identity = {id(cluster.box): cluster for cluster in clusters}
    return [by_identity[id(box)] for box in submit([c.box for c in clusters], 0)]


def feature_vector(box, cluster, family_ids):
    x1, y1, x2, y2 = box.xyxy
    _, _, width, height = box.xywh
    agreement = defaultdict(float)
    views = set()
    for row in cluster.members:
        view = int(row[3])
        family = family_ids[view]
        agreement[family] = max(agreement[family], iou(box.xyxy, row[4:]))
        views.add(view)
    strengths = list(agreement.values())
    return np.array([
        log1p(99 * box.confidence), log(width * height), log(width / height),
        min(x1, y1, 1 - x2, 1 - y2) <= 1e-6,
        len(views) / len(family_ids), len(strengths) / len(set(family_ids)),
        np.median(strengths), np.std(strengths), iou(box.xyxy, cluster.box.xyxy),
    ])


def options(cluster):
    """Use the original centroid and up to two distinct, high-confidence member coordinates."""
    choices = [cluster.box]
    for row in cluster.members:  # WBF's prefilter has already ordered members by score.
        box = box_from_row(row)
        if (valid_box(box) and all(float(f"{v:.8f}") > 0 for v in box.xywh[2:])
                and all(iou(box.xyxy, prior.xyxy) < .995 for prior in choices)):
            choices.append(box)
            if len(choices) == 3:
                break
    return choices


def target_iou(box, truth):
    return max((iou(box.xyxy, gt.xyxy) for gt in truth if gt.category == box.category), default=0.)


def target(box, truth):
    overlap = target_iou(box, truth)
    return sum(overlap >= t for t in IOU_THRESHOLDS) / len(IOU_THRESHOLDS)


def fit_ridge(rows):
    """Fit standardized ridge with equal total weight per training scene."""
    features, labels, scenes = zip(*rows)
    x, y = np.asarray(features), np.asarray(labels)
    counts = Counter(scenes)
    weights = np.array([1 / (len(counts) * counts[scene]) for scene in scenes])
    center = weights @ x
    scale = np.sqrt(weights @ ((x - center) ** 2))
    x = (x - center) / np.where(scale > 0, scale, 1)
    design = np.column_stack((np.ones(len(x)), x))
    penalty = np.eye(design.shape[1]) * RIDGE_STRENGTH
    penalty[0, 0] = 0
    beta = np.linalg.solve(design.T @ (weights[:, None] * design) + penalty, design.T @ (weights * y))
    return center, np.where(scale > 0, scale, 1), beta


def predict_quality(model, x):
    center, scale, beta = model
    return float(beta[0] + ((x - center) / scale) @ beta[1:])


def fit_models(clusters, truth, scenes, families):
    rank_rows, geometry_rows = [], []
    for stem, picked in clusters.items():
        for cluster in picked:
            a = feature_vector(cluster.box, cluster, families)
            y = target(cluster.box, truth[stem])
            rank_rows.append((a, y, scenes[stem]))
            for other in options(cluster)[1:]:
                geometry_rows.append((feature_vector(other, cluster, families) - a,
                                      target(other, truth[stem]) - y, scenes[stem]))
    if not rank_rows or not geometry_rows:
        raise ValueError("Quality fold needs scored centroid examples and distinct member alternatives")
    return fit_ridge(rank_rows), fit_ridge(geometry_rows), (len(rank_rows), len(geometry_rows))


def make_predictions(clusters, families, rank, geometry):
    result = {case: {} for case in ("A", "B", "C")}
    for stem, picked in clusters.items():
        base, ranked, selected = [], [], []
        for cluster in picked:
            box = cluster.box
            a = feature_vector(box, cluster, families)
            quality = np.clip(predict_quality(rank, a), 0, 1)
            updated = (box.confidence + CUTOFF + (1 - CUTOFF) * quality) / 2
            best = max(options(cluster), key=lambda choice: (
                predict_quality(geometry, feature_vector(choice, cluster, families) - a) if choice is not box else 0.
            ))
            base.append(box)
            ranked.append(replace(box, confidence=float(updated)))
            selected.append(replace(box, xywh=best.xywh))
        for key, rows in zip(result, (base, ranked, selected)):
            result[key][stem] = rows
    return result


def read_truth_archive(train_zip, images):
    from PIL import Image

    truth, dimensions = {}, {}
    with ZipFile(train_zip) as archive:
        root = ZipPath(archive)
        for stem, name in images.items():
            truth[stem] = read_labels(root / "labels" / f"{stem}.txt")[0]
            with archive.open(f"visible/{name}") as stream, Image.open(stream) as image:
                dimensions[stem] = image.size
    return truth, dimensions


def validated_archive(predictions):
    memory = BytesIO()
    write_archive(predictions, memory)
    return check_archive(memory, predictions.keys())


def score_case(truth, predictions, dimensions):
    score = score_competition(truth, predictions)
    return {"metrics": comparison_metrics(score), "competition_score": score,
            "coverage": coverage(truth, predictions, dimensions)}


def historical_replay(train_zip):
    report = json.loads((HISTORY / "comparison.json").read_text(encoding="utf-8"))
    expected = report["cases"][WINNER]
    if digest(VAL) != report["holdout_sha256"] or report["inference_options"] != FOLD_INFERENCE_OPTIONS:
        raise ValueError("Historical scene list or inference settings do not match")
    if report["wbf"] != {"iou": WBF_IOU, "weights": "equal", "cap": 0, "max_submission_boxes": 100}:
        raise ValueError("Historical WBF settings do not match")
    digests = {key.replace("\\", "/"): value for key, value in report["input_sha256"].items()}
    for path in (CACHE, FLIP):
        if digest(path) != digests[path.as_posix()]:
            raise ValueError(f"Historical input hash differs: {path}")
    stems = {image.stem: image.name for image in validation_images(VAL, Path("."))}
    cached = load_members(report["holdout_sha256"], stems.keys())
    for name in set(expected["members"]) - cached.keys():
        path = HISTORY / f"{name}_candidates.json.gz"
        if digest(path) != report["inference"][name]["candidate_sha256"]:
            raise ValueError(f"Historical input hash differs: {path}")
        cached[name] = unpack(read_gzip(path))
        if cached[name].keys() != stems.keys():
            raise ValueError(f"Historical cache stems differ: {path}")
    truth, dimensions = read_truth_archive(train_zip, stems)
    predictions, geometry_oracle = {}, {}
    counts = Counter()
    for stem in stems:
        passes = [cached[name][stem] for name in expected["members"]]
        picked = top_clusters(passes)
        baseline = submit(fuse(passes, WBF_IOU), 0)
        if [c.box for c in picked] != baseline:
            raise ValueError(f"Cluster trace does not reproduce historical WBF at {stem}")
        predictions[stem] = baseline
        geometry_oracle[stem] = []
        for cluster in picked:
            alternatives = options(cluster)
            best = max(alternatives, key=lambda box: target_iou(box, truth[stem]))
            geometry_oracle[stem].append(replace(cluster.box, xywh=best.xywh))
            counts["clusters"] += 1
            counts["clusters_with_alternative"] += len(alternatives) > 1
            counts["geometry_oracle_changes"] += best is not cluster.box

    archived = validated_archive(predictions)
    a = score_case(truth, archived, dimensions)
    if a["competition_score"] != expected["competition_score"] or a["coverage"] != expected["coverage"]:
        raise ValueError("A did not reproduce the 120 historical AP cells and coverage")
    rank_oracle = {stem: [replace(box, confidence=target_iou(box, truth[stem])) for box in rows]
                   for stem, rows in archived.items()}
    return {"A": a, "diagnostic_only": {
        "geometry_options": counts,
        "rank_by_gt_iou": score_case(truth, validated_archive(rank_oracle), dimensions),
        "geometry_by_gt_iou": score_case(truth, validated_archive(geometry_oracle), dimensions),
    }}
def validate_bundle(bundle, split, split_hash):
    roles = split["roles"]
    if bundle["split_sha256"] != split_hash or bundle["inference_options"] != FOLD_INFERENCE_OPTIONS:
        raise ValueError("Cache provenance does not match the reviewed split and fixed inference settings")
    for family, modality in (("a", "rgbdt"), ("b", "rgb")):
        training = bundle["families"][family]
        if (training["modality"] != modality or training["initialization_sha256"] != INITIALIZATION_SHA256
                or sorted(training["fit"]) != sorted(roles["fit"])
                or sorted(training["select"]) != sorted(roles["select"])):
            raise ValueError(f"Detector {family} does not have eligible fold provenance")
    stems = set(roles["quality"]) | set(roles["evaluate"])
    if len(bundle["members"]) != len(FOLD_VIEWS):
        raise ValueError("Candidate cache requires all six preregistered views")
    for row, (name, family, size, flip) in zip(bundle["members"], FOLD_VIEWS):
        if (row["name"], row["family"], row["imgsz"], row["horizontal_flip"]) != (name, family, size, flip):
            raise ValueError("Candidate views differ from the preregistered order")
        if row["predictions"].keys() != stems:
            raise ValueError(f"Candidate stems differ for {name}")


def paired_scene_bootstrap(truth, predictions, scenes, repetitions):
    groups = defaultdict(list)
    for stem in truth:
        groups[scenes[stem]].append(stem)
    blocks = list(groups.values())
    if len(blocks) < 2 or repetitions < 2:
        raise ValueError("Paired uncertainty needs at least two scene groups and resamples")
    rng = Random(SEED)
    deltas = {case: [] for case in ("B", "C")}
    absent = Counter()
    metrics = ("mAP50-95", "AP75", "AP90")
    for _ in range(repetitions):
        sampled = sorted(stem for block in rng.choices(blocks, k=len(blocks)) for stem in block)
        gt = {i: truth[stem] for i, stem in enumerate(sampled)}
        present = {box.category for boxes in gt.values() for box in boxes}
        absent.update(CLASSES[c] for c in range(len(CLASSES)) if c not in present)
        scores = {case: comparison_metrics(score_competition(gt, {i: rows[stem] for i, stem in enumerate(sampled)}))
                  for case, rows in predictions.items()}
        for case in deltas:
            deltas[case].append([(scores[case][key] - scores["A"][key]) * 100 for key in metrics])
    return {"seed": SEED, "repeats": repetitions, "groups": len(blocks), "max_group_images": max(map(len, blocks)),
            "absent_class_draws": absent,
            "delta_pp_ci95": {case: dict(zip(metrics, np.percentile(rows, [2.5, 97.5], axis=0).T.tolist()))
                              for case, rows in deltas.items()}}


def heldout_diagnostics(clusters, predictions, truth, families, rank, geometry):
    rank_error, geometry_error = [], []
    effects = Counter()
    for stem, picked in clusters.items():
        for cluster, selected in zip(picked, predictions["C"][stem]):
            a = feature_vector(cluster.box, cluster, families)
            y = target(cluster.box, truth[stem])
            rank_error.append(((predict_quality(rank, a) - y) ** 2, (cluster.box.confidence - y) ** 2))
            for option in options(cluster)[1:]:
                observed = target(option, truth[stem]) - y
                estimate = predict_quality(geometry, feature_vector(option, cluster, families) - a)
                geometry_error.append(((estimate - observed) ** 2, observed ** 2))
            if selected.xywh != cluster.box.xywh:
                change = target(selected, truth[stem]) - y
                effects["improved" if change > 0 else "degraded" if change < 0 else "tied"] += 1
    return {"rank_mse_learned_vs_original_conf": np.mean(rank_error, axis=0).tolist() if rank_error else None,
            "geometry_delta_mse_learned_vs_zero": np.mean(geometry_error, axis=0).tolist() if geometry_error else None,
            "changed_centroid_target_effect": effects}


def screen(train_zip, split_path, candidate_path, repetitions):
    split, image_list = load_split(split_path)
    bundle = read_gzip(candidate_path)
    validate_bundle(bundle, split, digest(split_path))
    roles, scenes = split["roles"], split["scene_groups"]
    passes = [unpack(view["predictions"]) for view in bundle["members"]]
    families = [view["family"] for view in bundle["members"]]
    def load_role(role):
        images = {stem: PureWindowsPath(image_list[stem]).name for stem in sorted(roles[role])}
        clusters = {stem: top_clusters([view[stem] for view in passes]) for stem in images}
        return images, clusters

    q_images, fitting = load_role("quality")
    q_truth, _ = read_truth_archive(train_zip, q_images)
    rank, geometry, counts = fit_models(fitting, q_truth, scenes, families)

    eval_images, evaluation = load_role("evaluate")
    predicted = make_predictions(evaluation, families, rank, geometry)
    # Freeze all A/B/C boxes before reading any independent evaluation labels.
    predictions = {key: validated_archive(rows) for key, rows in predicted.items()}
    truth, dimensions = read_truth_archive(train_zip, eval_images)
    cases = {key: score_case(truth, rows, dimensions) for key, rows in predictions.items()}
    for case in ("B", "C"):
        base = cases["A"]
        result = cases[case]
        result["delta_pp"] = {key: (value - base["metrics"][key]) * 100 for key, value in result["metrics"].items()}
        result["class_delta_pp"] = {
            key: (value["AP50-95"] - base["competition_score"]["per_class"][key]["AP50-95"]) * 100
            for key, value in result["competition_score"]["per_class"].items()
        }
        result["coverage_delta_counts"] = {
            key: result["coverage"]["all"][key] - value for key, value in base["coverage"]["all"].items()
        }
    return {"split_sha256": digest(split_path), "candidate_sha256": digest(candidate_path),
            "quality_images": len(q_images), "evaluation_images": len(eval_images),
            "fit_examples": dict(zip(("centroids", "alternatives"), counts)), "cases": cases,
            "learnability": heldout_diagnostics(evaluation, predicted, truth, families, rank, geometry),
            "paired_scene_bootstrap": paired_scene_bootstrap(truth, predictions, scenes, repetitions)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("replay", "screen"):
        action = commands.add_parser(command)
        action.add_argument("--train-zip", type=Path, required=True)
        action.add_argument("--output", type=Path, required=True)
    action.add_argument("--split", type=Path, required=True)
    action.add_argument("--candidates", type=Path, required=True)
    action.add_argument("--bootstrap-repeats", type=int, default=300)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = (historical_replay(args.train_zip) if args.command == "replay" else
              screen(args.train_zip, args.split, args.candidates, args.bootstrap_repeats))
    args.output.mkdir()
    write_json(args.output / "comparison.json", result)
    metrics = {"A": result["A"]["metrics"]} if args.command == "replay" else {
        key: item["metrics"] for key, item in result["cases"].items()}
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
