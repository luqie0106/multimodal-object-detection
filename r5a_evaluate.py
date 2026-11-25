"""Score R5-A candidate caches on the frozen scene-isolated E subset using CPU only."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np
from bt1ab_candidate_eval import maximum_matched_count
from e05_competition_eval import Box, CLASSES, iou, read_labels, score_competition, top_predictions, write_json
from make_results_zip import check_archive, comparison_metrics, write_archive
from r3_long_eval import digest
from r4b_evaluate import BANDS, bootstrap_scores, pair_bootstrap, rank_diagnostics, scene_resamples
from r5a_collect_candidates import EXPERIMENTS, INFERENCE_OPTIONS, evaluation_images


SPLIT = Path("runs/val/mmd-r5a-split.json")
DATASET = Path("datasets/Train2000")
DEFAULT_CACHES = Path("runs/val/mmd-r5a/candidates")
EXPERIMENT_IDS = ("A0", "A1", "A2", "A3", "A4", "A5")
SIZES = {"small": (0, 32), "medium": (32, 96), "large": (96, float("inf"))}
COVERAGE_IOUS = (0.50, 0.75, 0.90, 0.95)


def unpack(rows):
    return [Box(int(row[0]), tuple(map(float, row[1:5])), float(row[5])) for row in rows]


def load_cache(path, experiment, split_hash, stems):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        bundle = json.load(stream)
    metadata = bundle["metadata"]
    if (metadata["protocol"] != "r5a-candidates-v1" or metadata["experiment"] != experiment
            or metadata["split_sha256"] != split_hash or metadata["inference_options"] != INFERENCE_OPTIONS
            or metadata["image_count"] != len(stems) or metadata.get("config_sha256") != digest(EXPERIMENTS)
            or metadata.get("pre_nms_saved_cap_per_image") != 1000):
        raise ValueError(f"Candidate provenance differs from frozen evaluation contract: {path}")
    candidates = bundle["candidates"]
    if set(candidates) != set(stems):
        raise ValueError(f"Candidate image IDs differ from E subset: {path}")
    if any("pre_nms_count" not in row or "post_nms_count" not in row for row in candidates.values()):
        raise ValueError(f"Candidate cache lacks per-image stage counts: {path}")
    predictions = {
        stage: {stem: unpack(rows[stage]) for stem, rows in candidates.items()}
        for stage in ("pre_nms", "post_nms")
    }
    counts = {stem: {"pre_nms_thresholded": rows["pre_nms_count"],
                     "pre_nms_saved": len(rows["pre_nms"]),
                     "post_nms": rows["post_nms_count"]}
              for stem, rows in candidates.items()}
    return metadata, predictions, counts


def coverage(truth, predictions, dimensions):
    counts = {threshold: {name: [0, 0, 0] for name in ("all", *SIZES)}
              for threshold in COVERAGE_IOUS}
    for stem, targets in truth.items():
        width, height = dimensions[stem]
        by_class = defaultdict(list)
        for index, box in enumerate(predictions[stem]):
            by_class[box.category].append((index, box.xyxy))
        for name, (low, high) in {"all": (0, float("inf")), **SIZES}.items():
            selected = [box for box in targets if low <= (box.xywh[2] * width * box.xywh[3] * height) ** 0.5 < high]
            for threshold, sizes in counts.items():
                sizes[name][1] += len(selected)
                neighbors = [[index for index, xyxy in by_class[target.category]
                              if iou(target.xyxy, xyxy) >= threshold] for target in selected]
                sizes[name][0] += maximum_matched_count(neighbors)
                overlapping = {index for row in neighbors for index in row}
                sizes[name][2] += len(overlapping)
    return {f"{threshold:.2f}": {
        name: {"matched": matched, "ground_truth": total,
               "recall": matched / total if total else None,
               "overlapping_candidates": overlapping,
               "unmatched_overlapping_candidates": overlapping - matched}
        for name, (matched, total, overlapping) in sizes.items()} for threshold, sizes in counts.items()}


def fixed_and_common_metrics(score, supported_classes):
    present = [score["per_class"][name]["AP50-95"] for name in supported_classes]
    return {"fixed_12_class_mAP50_95": score["mAP50-95"],
            "common_supported_class_mAP50_95": (sum(present) / len(present) if present else None),
            "common_supported_class_count": len(present)}


def scene_bootstrap(ranked, counts, groups, stems, repetitions=300):
    scene_indices = defaultdict(list)
    stem_indices = {stem: index for index, stem in enumerate(stems)}
    for stem in stems:
        scene_indices[groups[stem]].append(stem_indices[stem])
    blocks = [np.asarray(indices, dtype=np.intp) for _, indices in sorted(scene_indices.items())]
    if len(blocks) < 2:
        raise ValueError("Scene-paired bootstrap requires at least two E scene groups")
    resamples = scene_resamples(blocks, len(stems), repetitions)
    draws = {name: bootstrap_scores(index, counts[name], resamples)
             for name, index in ranked.items()}
    baseline = draws["A0"]
    return {"groups": len(blocks), "repetitions": repetitions, "seed": 20261124,
            "paired_delta_vs_A0": {name: pair_bootstrap(baseline, values)
                                   for name, values in draws.items()}}


def run(split_path, dataset, candidates_root, output, repetitions, selected_experiments):
    split = json.loads(split_path.read_text(encoding="utf-8"))
    if split["status"] != "healthy":
        raise ValueError(f"R5-A split is {split['status']}")
    split_hash = digest(split_path)
    images = evaluation_images(split_path, dataset)
    stems = [image.stem for image in images]
    source_groups = split["groups"]
    if {stem.casefold() for stem in stems} - set(source_groups):
        raise ValueError("E subset has images without scene group IDs")
    groups = {stem: source_groups[stem.casefold()] for stem in stems}
    truth = {stem: read_labels(dataset / "labels" / f"{stem}.txt")[0] for stem in stems}
    from PIL import Image
    dimensions = {}
    for image in images:
        with Image.open(image) as source:
            dimensions[image.stem] = source.size

    config = json.loads(EXPERIMENTS.read_text(encoding="utf-8"))
    config_hash = digest(EXPERIMENTS)
    metadata, stages, candidate_counts = {}, {"pre_nms": {}, "post_nms": {}}, {}
    for experiment in selected_experiments:
        metadata[experiment], found, candidate_counts[experiment] = load_cache(
            candidates_root / f"{experiment}.json.gz", experiment, split_hash, stems)
        spec = config["experiments"][experiment]
        if (metadata[experiment].get("config_sha256") != config_hash
                or metadata[experiment].get("modality") != spec["modality"]
                or metadata[experiment].get("p2") != spec["p2"]
                or metadata[experiment].get("seed") != spec["seed"]
                or metadata[experiment].get("completed_epochs") != config["training"]["epochs"]
                or len(metadata[experiment].get("checkpoint_sha256", "")) != 64):
            raise ValueError(f"Experiment configuration or checkpoint provenance differs: {experiment}")
        for stage in stages:
            stages[stage][experiment] = found[stage]

    results, ranked, counts, selected_predictions = {}, {}, {}, {}
    supported_classes = [name for index, name in enumerate(CLASSES)
                         if any(box.category == index for boxes in truth.values() for box in boxes)]
    for experiment in selected_experiments:
        post_nms = stages["post_nms"][experiment]
        official = {stem: top_predictions(post_nms[stem]) for stem in stems}
        selected_predictions[experiment] = official
        score = score_competition(truth, official)
        model_ranks, model_counts, size_results = rank_diagnostics(truth, official, dimensions)
        ranked[experiment], counts[experiment] = model_ranks, model_counts
        expected_official = np.ones(len(stems), dtype=int)
        replay = bootstrap_scores(model_ranks, model_counts, [expected_official])[0, 0]
        if not np.isclose(replay, score["mAP50-95"], atol=1e-13, rtol=0):
            raise ValueError(f"Rank diagnostic replay differs from official score: {experiment}")
        archive_path = output / f"{experiment}_results.zip"
        output.mkdir(parents=True, exist_ok=True)
        write_archive(official, archive_path)
        check_archive(archive_path, stems)
        count_rows = {
            stem: {**candidate_counts[experiment][stem], "official_top100": len(official[stem])}
            for stem in stems
        }
        count_columns = tuple(count_rows[stems[0]])
        stage_counts = {
            stage: {"total": sum(row[stage] for row in count_rows.values()),
                    "mean_per_image": sum(row[stage] for row in count_rows.values()) / len(stems),
                    "max_per_image": max(row[stage] for row in count_rows.values())}
            for stage in count_columns
        }
        stage_counts["pre_nms_to_post_nms_count_drop"] = sum(
            max(0, row["pre_nms_thresholded"] - row["post_nms"]) for row in count_rows.values())
        stage_counts["top100_removed"] = sum(
            max(0, row["post_nms"] - row["official_top100"]) for row in count_rows.values())
        results[experiment] = {
            "metadata": metadata[experiment], "competition_score": score,
            "fixed_and_common_class_metrics": fixed_and_common_metrics(score, supported_classes),
            "per_class_AP": score["per_class"], "size_metrics": size_results,
            "result_archive": archive_path.name,
            "stage_candidate_counts": stage_counts, "per_image_candidate_counts": count_rows,
            "coverage": {stage: coverage(truth, rows, dimensions) for stage, rows in {
                "pre_nms": stages["pre_nms"][experiment], "post_nms": post_nms,
                "official_top100": official,
            }.items()},
        }

    baseline_score = results.get("A0", {}).get("competition_score")
    deltas = None
    if baseline_score:
        deltas = {}
        for name in selected_experiments:
            score = results[name]["competition_score"]
            deltas[name] = {
                "mAP50-95": (score["mAP50-95"] - baseline_score["mAP50-95"]) * 100,
                "AP50": (score["mAP50"] - baseline_score["mAP50"]) * 100,
                "AP75": (score["AP75"] - baseline_score["AP75"]) * 100,
                **{f"AP{iou}": (score["by_iou"][f"0.{iou}"] - baseline_score["by_iou"][f"0.{iou}"]) * 100
                   for iou in (90, 95)},
            }

    def contrast(left, right):
        left_score = results[left]["competition_score"]
        right_score = results[right]["competition_score"]
        return {
            "mAP50-95_pp": (left_score["mAP50-95"] - right_score["mAP50-95"]) * 100,
            "AP75_pp": (left_score["AP75"] - right_score["AP75"]) * 100,
            "AP90_pp": (left_score["by_iou"]["0.90"] - right_score["by_iou"]["0.90"]) * 100,
        }

    contrasts = {
        "P2_structure_A1_minus_A0": ("A1", "A0"),
        "seed_change_A5_minus_A0": ("A5", "A0"),
        "IR_independent_A2_minus_A0": ("A2", "A0"),
        "Depth_independent_A3_minus_A0": ("A3", "A0"),
        "Depth_increment_given_IR_A4_minus_A2": ("A4", "A2"),
        "IR_increment_given_Depth_A4_minus_A3": ("A4", "A3"),
    }
    factorial = {name: contrast(*pair) if set(pair) <= set(selected_experiments)
                 else {"status": "unavailable", "missing_experiments": sorted(set(pair) - set(selected_experiments))}
                 for name, pair in contrasts.items()}
    if {"A0", "A2", "A3", "A4"} <= set(selected_experiments):
        factorial["interaction_A4_minus_A2_minus_A3_plus_A0"] = {
            key: deltas["A4"][key] - deltas["A2"][key] - deltas["A3"][key]
            for key in ("mAP50-95", "AP75", "AP90")}
    else:
        factorial["interaction_A4_minus_A2_minus_A3_plus_A0"] = {
            "status": "unavailable",
            "missing_experiments": sorted({"A0", "A2", "A3", "A4"} - set(selected_experiments))}

    per_scene = {}
    if "A0" in selected_experiments:
        scene_stems = defaultdict(list)
        for stem in stems:
            scene_stems[groups[stem]].append(stem)
        for group, members in sorted(scene_stems.items()):
            scene_truth = {stem: truth[stem] for stem in members}
            baseline = score_competition(scene_truth, {stem: selected_predictions["A0"][stem] for stem in members})
            per_scene[group] = {"images": len(members), "A0": comparison_metrics(baseline), "experiments": {}}
            for experiment in selected_experiments:
                score = score_competition(scene_truth, {stem: selected_predictions[experiment][stem]
                                                        for stem in members})
                per_scene[group]["experiments"][experiment] = {
                    "metrics": comparison_metrics(score),
                    "delta_vs_A0_pp": {key: (comparison_metrics(score)[key] - comparison_metrics(baseline)[key]) * 100
                                       for key in comparison_metrics(score)},
                }
    bootstrap = (scene_bootstrap(ranked, counts, groups, stems, repetitions)
                 if "A0" in selected_experiments and repetitions >= 2 else None)
    write_json(output / "comparison.json", {
        "protocol": "r5a-evaluation-v1", "split_sha256": split_hash, "images": len(stems),
        "scene_groups": len(set(groups[stem] for stem in stems)),
        "inference_options": {**INFERENCE_OPTIONS, "top_k": 100},
        "pre_nms_coverage_basis": "top 1000 raw candidates by confidence per image after conf threshold; full pre-cap count is recorded separately",
        "selected_experiments": list(selected_experiments), "fixed_class_count": len(CLASSES),
        "common_supported_classes": supported_classes, "deltas_vs_A0_pp": deltas,
        "factorial_contrasts": factorial, "scene_paired_bootstrap": bootstrap,
        "per_scene_differences": per_scene, "experiments": results,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=SPLIT)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CACHES)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiments", nargs="+", choices=EXPERIMENT_IDS, default=list(EXPERIMENT_IDS))
    parser.add_argument("--bootstrap-repeats", type=int, default=300)
    args = parser.parse_args()
    if args.bootstrap_repeats < 2:
        parser.error("--bootstrap-repeats must be at least 2")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if len(args.experiments) != len(set(args.experiments)):
        parser.error("--experiments cannot contain duplicates")
    run(args.split, args.dataset, args.candidates, args.output, args.bootstrap_repeats, args.experiments)


if __name__ == "__main__":
    main()
