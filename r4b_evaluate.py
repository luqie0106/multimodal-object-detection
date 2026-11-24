"""R4-B CPU-only competition scoring from frozen historical and new candidate caches."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from bt1ab_candidate_eval import maximum_matched_count
from e05_competition_eval import (
    CLASSES, IOU_THRESHOLDS, MAX_BOXES, ap101, iou, score_competition, summarize_ap, validation_images, write_json,
)
from e06_inference_eval import PRIMARY
from make_results_zip import comparison_metrics
from postproc_eval import fuse, submit
from r3_evaluate import CACHE, FLIP, VAL, WBF_IOU, load_members, read_gzip, read_truth, unpack
from r3_long_eval import digest
from r4a_quality_geometry import HISTORY, WINNER, read_truth_archive, validated_archive
from r4b_collect_candidates import HOLDOUT_CHANNELS, SOUP_PARENTS, WEIGHTS, load_cached, metadata

BASE = ("a1024", "b2long_1024", "a1152", "b1152", "b1024_flip", "a1024_flip", "r0_1024", "r1_1280")
A3 = ("a1024", "a1152", "a1024_flip")
RGB5 = tuple(name for name in BASE if name not in A3)
NEW = tuple(HOLDOUT_CHANNELS)
TILE_BUDGETS = {"r1_tiles_2x2": "r1_1408", "r1_tiles_3x3": "r1_1536"}
HISTORICAL_MODEL_CHANNELS = {"r0": "r0_1024", "r1": "r1_1280", "b2long": "b2long_1024"}
SOUP_RESOLUTIONS = (1024, 1280)
SOUP_STOP_DELTA_PP = -0.5
ROOT = Path("runs/val/mmd-r4b-p0")
REVIEWED = Path("runs/val/mmd-r4a-scene-reviewed.json")
CLAUDE = Path("runs/val/mmd-r4-claude-diagnostics")
RARE = ("ball", "tricycle", "boat", "uav")
COVERAGE_IOUS = (0.50, 0.75, 0.90, 0.95)
BANDS = ("small", "medium", "large")
FUSION_CHANNELS = ("r1_1280_flip", "r1_1536", "r1_tiles_2x2")
FUSION_ANCHOR = "a_half_r1x2"
FINAL_CHANNELS = (*FUSION_CHANNELS, "b2long_1280", "r1_1024")
FINAL_BEST = "weighted_flip_1536_tiles2"
FINAL_LOW_COST = "weighted_flip_tiles2"


def load_history():
    report = json.loads((HISTORY / "comparison.json").read_text(encoding="utf-8"))
    stems = {image.stem: image.name for image in validation_images(VAL, Path("."))}
    if digest(VAL) != report["holdout_sha256"] or tuple(report["cases"][WINNER]["members"]) != BASE:
        raise ValueError("Historical eight-member manifest or order differs")
    hashes = {key.replace("\\", "/"): value for key, value in report["input_sha256"].items()}
    for path in (CACHE, FLIP):
        if digest(path) != hashes[path.as_posix()]:
            raise ValueError(f"Historical input hash differs: {path}")
    members = load_members(report["holdout_sha256"], stems.keys())
    for name in BASE:
        if name in members:
            continue
        path = HISTORY / f"{name}_candidates.json.gz"
        if digest(path) != report["inference"][name]["candidate_sha256"]:
            raise ValueError(f"Historical input hash differs: {path}")
        members[name] = unpack(read_gzip(path))
        if members[name].keys() != stems.keys():
            raise ValueError(f"Historical image IDs differ: {path}")
    return stems, {name: members[name] for name in BASE}, report


def load_new(root, selected, stems, history):
    members, provenance = {}, {}
    images = validation_images(VAL, Path("."))
    images_hash = sha256("".join(f"{image.as_posix()}\n" for image in images).encode("utf-8")).hexdigest()
    cache_root = root / "candidates"
    for channel in selected:
        expected = metadata("holdout", channel, images, images_hash, output=root)
        loaded = load_cached(cache_root, expected, load_rows=True)
        if loaded is None:
            raise FileNotFoundError(cache_root / f"{channel}.json")
        meta, rows = loaded
        model = HOLDOUT_CHANNELS[channel].model
        parents = SOUP_PARENTS.get(model, (model,))
        for parent in parents:
            reference = HISTORICAL_MODEL_CHANNELS[parent]
            if WEIGHTS[parent][1] != history["inference"][reference]["sha256"]:
                raise ValueError(f"Checkpoint source differs from the historical record: {parent}")
        if meta["status"] != "complete" or meta["holdout_sha256"] != history["holdout_sha256"]:
            raise ValueError(f"Candidate provenance differs from historical run: {channel}")
        if rows.keys() != stems.keys():
            raise ValueError(f"Cache images differ from holdout: {channel}")
        members[channel] = rows
        provenance[channel] = meta
    return members, provenance


def matrix(selected):
    cases = {
        "baseline8": (BASE, None),
        "rgb5": (RGB5, None),
        "r1x2": (BASE, (1, 1, 1, 1, 1, 1, 1, 2)),
        "r1x3": (BASE, (1, 1, 1, 1, 1, 1, 1, 3)),
        "a_half_r1x2": (BASE, (.5, 1, .5, 1, 1, .5, 1, 2)),
        "a_zero_r1x2_claude": (BASE, (0, 1, 0, 1, 1, 0, 1, 2)),
        "rgb5_r1x2": (RGB5, (1, 1, 1, 1, 2)),
        "rgbdt3": (A3, None),
        "single_a1024": (("a1024",), None),
        "single_b1152": (("b1152",), None),
    }
    registered = {
        "single_r0_1024": ("r0_1024",),
        "single_r1_1280": ("r1_1280",),
        **{f"single_{name}": (name,) for name in NEW},
        **{f"baseline8_add_{name}": (*BASE, name) for name in NEW},
        "r0_cross_resolution": ("r0_1024", "r0_1280"),
        "r1_cross_resolution": ("r1_1280", "r1_1024"),
        "r0_r1_cross_resolution": ("r0_1024", "r0_1280", "r1_1024", "r1_1280"),
        "r1_high_and_flip": ("r1_1280", "r1_1408", "r1_1536", "r1_1280_flip"),
        "r1_full_and_tiles_2x2": ("r1_1280", "r1_tiles_2x2"),
        "r1_full_and_tiles_3x3": ("r1_1280", "r1_tiles_3x3"),
        "r1_budget_full_and_tiles_2x2": ("r1_1408", "r1_tiles_2x2"),
        "r1_budget_full_and_tiles_3x3": ("r1_1536", "r1_tiles_3x3"),
        "baseline8_add_tta_tiles": (*BASE, "r1_1280_flip", "r1_tiles_2x2"),
    }
    available = {*BASE, *selected}
    for soup, parents in SOUP_PARENTS.items():
        for side in SOUP_RESOLUTIONS:
            if f"{soup}_{side}" not in available:
                continue
            parent_channels = tuple(f"{parent}_{side}" for parent in parents)
            for parent in parent_channels:
                registered[f"single_{parent}"] = (parent,)
            registered[f"parents_wbf_{soup}_{side}"] = parent_channels
    return cases | {key: (names, None) for key, names in registered.items() if available.issuperset(names)}


def fusion_matrix():
    """Fixed post-P0 follow-up with matched member and weight controls."""
    flip, high, tiles = FUSION_CHANNELS
    anchor = matrix(())[FUSION_ANCHOR]
    weights = anchor[1]
    return {
        "baseline8": (BASE, None),
        FUSION_ANCHOR: anchor,
        "equal_flip_1536": ((*BASE, flip, high), None),
        "weighted_flip": ((*BASE, flip), (*weights, 1)),
        "weighted_1536": ((*BASE, high), (*weights, 1)),
        "weighted_flip_1536": ((*BASE, flip, high), (*weights, 1, 1)),
        "weighted_flip_1536_r1_original_x1": ((*BASE, flip, high), (*weights[:-1], 1, 1, 1)),
        "weighted_flip_tiles2": ((*BASE, flip, tiles), (*weights, 1, .5)),
        "weighted_flip_1536_tiles2": ((*BASE, flip, high, tiles), (*weights, 1, 1, .5)),
    }


def final_fusion_matrix():
    prior = fusion_matrix()
    best, low_cost = prior[FINAL_BEST], prior[FINAL_LOW_COST]
    r1_index = BASE.index("r1_1280")

    def lower_r1(recipe):
        members, weights = recipe
        return members, (*weights[:r1_index], 1, *weights[r1_index + 1:])

    def add(recipe, *extra):
        members, weights = recipe
        return members + extra, weights + (1,) * len(extra)

    full_x1, low_x1 = lower_r1(best), lower_r1(low_cost)
    b2, r1 = "b2long_1280", "r1_1024"
    return {
        **{key: prior[key] for key in ("baseline8", FUSION_ANCHOR, FINAL_BEST, FINAL_LOW_COST)},
        "F1": add(best, b2),
        "F2": add(best, r1),
        "F3": add(best, b2, r1),
        "F4": full_x1,
        "F5": add(low_cost, b2),
        "F6": low_x1,
        "F7": add(full_x1, b2),
        "F8": add(full_x1, b2, r1),
    }


def build_predictions(stems, members, selection, weights):
    if len(selection) == 1:
        return {stem: submit(members[selection[0]][stem], 0) for stem in stems}
    return {stem: submit(fuse([members[name][stem] for name in selection], WBF_IOU, weights), 0) for stem in stems}


def scene_inputs(stems):
    scene_report = json.loads(REVIEWED.read_text(encoding="utf-8"))
    by_id = defaultdict(list)
    for index, stem in enumerate(stems):
        by_id[scene_report["scene_groups"][stem]].append(index)
    lists = json.loads((CLAUDE / "scene_lists.json").read_text(encoding="utf-8"))
    canonical = {stem.casefold(): stem for stem in stems}
    masks = {key: {canonical[value.casefold()] for value in values} for key, values in lists.items()}
    if (set.union(*masks.values()) != set(stems) or sum(map(len, masks.values())) != len(stems)):
        raise ValueError("Scene novelty slices do not partition the historical holdout")
    return list(by_id.values()), masks


def scene_resamples(blocks, count, repetitions):
    rng = np.random.default_rng(20261124)
    image_block = np.empty(count, dtype=np.intp)
    for index, block in enumerate(blocks):
        image_block[block] = index
    return [np.bincount(draw, minlength=len(blocks))[image_block]
            for draw in rng.integers(len(blocks), size=(repetitions, len(blocks)))]


def size_band(box, dimensions):
    width, height = dimensions
    side = (box.xywh[2] * width * box.xywh[3] * height) ** .5
    return 0 if side < 32 else 1 if side < 96 else 2


def rank_diagnostics(truth, predictions, dimensions):
    """Prepare official greedy matches once, plus area-restricted diagnostic matches."""
    scores, size_scores, gt_sizes = {}, {}, {}
    image_count = len(predictions)
    by_category = [defaultdict(list) for _ in CLASSES]
    ranked = [[] for _ in CLASSES]
    for index, (stem, boxes) in enumerate(predictions.items()):
        for box in truth[stem]:
            by_category[box.category][index].append((box.xyxy, size_band(box, dimensions[stem])))
        for box in boxes:
            ranked[box.category].append((box.confidence, index, box.xyxy, size_band(box, dimensions[stem])))

    gt_counts = np.zeros((len(CLASSES), image_count), dtype=int)
    for category, targets in enumerate(by_category):
        rows = sorted(ranked[category], key=lambda row: -row[0])
        image_indices = np.array([row[1] for row in rows], dtype=np.intp)
        matches = np.zeros((len(IOU_THRESHOLDS), len(rows)), dtype=bool)
        sizes = np.zeros((len(BANDS), len(IOU_THRESHOLDS), len(rows)), dtype=np.int8)
        gt_sizes[category] = np.bincount(
            [band for boxes in targets.values() for _, band in boxes], minlength=len(BANDS)
        )
        for image, boxes in targets.items():
            gt_counts[category, image] = len(boxes)
        candidates = [
            sorted(((iou(coords, gt), inner, band) for inner, (gt, band) in enumerate(targets.get(image, ()))),
                   key=lambda edge: -edge[0])
            for _, image, coords, _ in rows
        ]
        for t, threshold in enumerate(IOU_THRESHOLDS):
            used = set()
            area_used = [set() for _ in BANDS]
            for rank, ((_, image, _, pred_band), neighbors) in enumerate(zip(rows, candidates)):
                valid = [(inner, band) for overlap, inner, band in neighbors if overlap >= threshold]
                for inner, _ in valid:
                    if (image, inner) not in used:
                        used.add((image, inner))
                        matches[t, rank] = True
                        break
                for area, seen in enumerate(area_used):
                    eligible = [(inner, band) for inner, band in valid if (image, inner) not in seen]
                    chosen = next(((inner, band) for inner, band in eligible if band == area), None)
                    if chosen is None and eligible:
                        chosen = eligible[0]
                    if chosen is not None:
                        inner, band = chosen
                        seen.add((image, inner))
                        sizes[area, t, rank] = 1 if band == area else -1
                    elif pred_band != area:
                        sizes[area, t, rank] = -1

        # Repeated equal-score boxes from one image are ordered by replica then box, as in the grader.
        tied = []
        offset = 0
        for _, run in groupby(rows, key=lambda row: row[:2]):
            length = sum(1 for _ in run)
            if length > 1:
                tied.append((offset, length))
            offset += length
        scores[category] = (image_indices, matches, tied)
        size_scores[category] = sizes
    size_results = {}
    for area, band in enumerate(BANDS):
        by_class = {
            category: [ap101(flags[flags >= 0] == 1, gt_sizes[category][area])
                       for flags in size_scores[category][area]]
            for category in range(len(CLASSES)) if gt_sizes[category][area]
        }
        row = summarize_ap(by_class)
        size_results[band] = {
            "ground_truth": {CLASSES[category]: int(gt_sizes[category][area]) for category in range(len(CLASSES))},
            "present_class_count": len(by_class), "metrics": comparison_metrics(row),
        }
    return scores, gt_counts, size_results


def weighted_ap(flags, target_count):
    if not target_count:
        return 0.0
    true_ranks = np.flatnonzero(flags) + 1
    true_counts = np.arange(1, len(true_ranks) + 1)
    envelope = np.maximum.accumulate(np.append(true_counts / true_ranks, 0.0)[::-1])[::-1]
    idx = np.searchsorted(100 * true_counts, np.arange(101) * target_count, side="right")
    return float(envelope[idx].mean())


def bootstrap_scores(scores, counts, resamples):
    metric_keys = ("mAP50-95", "AP75", "AP90")
    summaries = np.zeros((len(resamples), len(metric_keys)))
    for draw, weight in enumerate(resamples):
        ap = np.zeros((len(CLASSES), len(IOU_THRESHOLDS)))
        gt = counts @ weight
        for category, (images, matches, ties) in scores.items():
            if not gt[category]:
                continue
            repetitions = weight[images]
            expanded = np.repeat(matches, repetitions, axis=1)
            starts = np.cumsum(repetitions) - repetitions
            for start, size in ties:
                repeats = repetitions[start]
                if repeats > 1:
                    left = starts[start]
                    expanded[:, left:left + repeats * size] = np.tile(matches[:, start:start + size], repeats)
            for t, flags in enumerate(expanded):
                ap[category, t] = weighted_ap(flags, gt[category])
        summaries[draw] = ap.mean(), ap[:, 5].mean(), ap[:, 8].mean()
    return summaries


def pair_bootstrap(baseline, variant):
    deltas = (variant - baseline) * 100
    metrics = ("mAP50-95", "AP75", "AP90")
    return {metric: {"mean_pp": float(np.mean(rows)), "ci95_pp": np.percentile(rows, [2.5, 97.5]).tolist(),
                     "positive_fraction": float(np.mean(rows > 0))}
            for metric, rows in zip(metrics, deltas.T)}


def overlap_lists(targets, predictions):
    by_cat = defaultdict(list)
    for idx, box in enumerate(predictions):
        by_cat[box.category].append((idx, box.xyxy))
    return [[(idx, affinity) for idx, coords in by_cat[gt.category]
             if (affinity := iou(gt.xyxy, coords)) >= COVERAGE_IOUS[0]] for gt in targets]


def match_coverage(truth, dimensions, reference, variant):
    """Same-class maximum matching and strict exclusives (no qualifying edge in other system)."""
    tables = defaultdict(lambda: defaultdict(Counter))
    for stem, targets in truth.items():
        left, right = [overlap_lists(targets, predictions[stem]) for predictions in (reference, variant)]
        width, height = dimensions[stem]
        by_band = defaultdict(list)
        for index, gt in enumerate(targets):
            by_band[BANDS[size_band(gt, dimensions[stem])]].append(index)
        frame = range(len(targets))
        for band, selected in {"all": frame, f"shape/{width}x{height}": frame, **by_band}.items():
            for threshold in COVERAGE_IOUS:
                a, b = [[[idx for idx, value in rows[gt] if value >= threshold] for gt in selected]
                        for rows in (left, right)]
                row = tables[band][f"{threshold:.2f}"]
                row["gt"] += len(selected)
                row["reference"] += maximum_matched_count(a)
                row["variant"] += maximum_matched_count(b)
                row["reference_exclusive"] += maximum_matched_count([edges for edges, other in zip(a, b) if not other])
                row["variant_exclusive"] += maximum_matched_count([edges for edges, other in zip(b, a) if not other])
    return tables


def rare_sensitivity(truth, score, baseline):
    counts = Counter(box.category for boxes in truth.values() for box in boxes)
    deltas = {name: 100 * (value["AP50-95"] - baseline["per_class"][name]["AP50-95"])
              for name, value in score["per_class"].items()}
    return {
        "holdout_gt_by_class": {name: counts[i] for i, name in enumerate(CLASSES)},
        "per_class_delta_pp": deltas,
        "rare_macro_delta_pp": sum(deltas[name] for name in RARE) / len(RARE),
        "other_macro_delta_pp": sum(deltas[name] for name in CLASSES if name not in RARE) / (len(CLASSES) - len(RARE)),
        "macro_delta_without_class_pp": {name: (sum(deltas.values()) - delta) / (len(CLASSES) - 1)
                                         for name, delta in deltas.items()},
    }


def high_confidence_background(truth, predictions, dimensions):
    by_class, by_size = Counter(), Counter()
    for stem, boxes in predictions.items():
        ground_truth = [target.xyxy for target in truth[stem]]
        for box in boxes:
            if box.confidence >= .50 and all(iou(box.xyxy, target) < .10 for target in ground_truth):
                by_class[CLASSES[box.category]] += 1
                by_size[BANDS[size_band(box, dimensions[stem])]] += 1
    return {"by_class": by_class, "by_size": by_size, "total": sum(by_class.values())}


def compare_budgets(provenance):
    budgets = {}
    for tile, full in TILE_BUDGETS.items():
        if tile in provenance and full in provenance:
            methods = {name: provenance[name]["metrics"] for name in (tile, full)}
            budgets[tile] = {
                "full": full,
                "pixel_ratio_tile_over_full": methods[tile]["input_pixels"] / methods[full]["input_pixels"],
                "forward_ratio_tile_over_full": methods[tile]["gpu_inference_seconds"] / methods[full]["gpu_inference_seconds"],
                "predict_wall_ratio_tile_over_full": methods[tile]["inference_wall_seconds"] / methods[full]["inference_wall_seconds"],
            }
    return budgets


def summarize_tiles(details, predictions, dimensions, edge_px):
    if details.keys() != predictions.keys():
        raise ValueError("Tile diagnostics and candidate image IDs differ")
    totals = defaultdict(Counter)
    for stem, item in details.items():
        width, height = dimensions[stem]
        origins = item["source_tile_and_ltrb_edge_px"]
        if item["original_wh"] != [width, height] or len(origins) != len(predictions[stem]):
            raise ValueError(f"Tile diagnostics do not match image size or candidates: {stem}")
        rects = item["tiles_xyxy"]
        near_internal_seam = 0
        for tile_id, edges in origins:
            x1, y1, x2, y2 = rects[tile_id]
            internal = (x1 > 0, y1 > 0, x2 < width, y2 < height)
            near_internal_seam += any(is_internal and distance <= edge_px
                                      for is_internal, distance in zip(internal, edges))
        counts = {"images": 1, "tile_passes": len(rects), "retained": len(origins),
                  "retained_near_internal_seam": near_internal_seam,
                  **{f"dropped/{reason}": item["discarded"].get(reason, 0)
                     for reason in ("invalid", "seam", "overlap_nms")}}
        for label in ("all", f"shape/{width}x{height}"):
            totals[label].update(counts)
    return dict(totals)


def compare_soups(cases):
    summaries = {}
    for soup, parents in SOUP_PARENTS.items():
        rows = {}
        for side in SOUP_RESOLUTIONS:
            key = f"{soup}_{side}"
            refs = {parent: f"single_{parent}_{side}" for parent in parents}
            refs["parent_pair_wbf"] = f"parents_wbf_{key}"
            soup_case = f"single_{key}"
            needed = (soup_case, *refs.values())
            if any(case not in cases for case in needed):
                rows[str(side)] = {"missing_cases": [case for case in needed if case not in cases]}
                continue
            metrics = cases[soup_case]["metrics"]
            differences = {name: {metric: 100 * (value - cases[case]["metrics"][metric])
                                  for metric, value in metrics.items()}
                           for name, case in refs.items()}
            rows[str(side)] = {
                "soup": soup_case, "references": refs, "delta_pp": differences,
                "below_both_parents_by_at_least_0.5_pp": all(
                    metrics["mAP50-95"] <= cases[refs[parent]]["metrics"]["mAP50-95"] + SOUP_STOP_DELTA_PP / 100
                    for parent in parents
                ),
                "baseline8_add_delta_pp": cases[f"baseline8_add_{key}"]["delta_vs_baseline_pp"],
            }
        complete = all("delta_pp" in row for row in rows.values())
        stop = complete and all(row["below_both_parents_by_at_least_0.5_pp"] for row in rows.values())
        summaries[soup] = {
            "parents": parents, "status": "STOP" if stop else "EXPLORATORY" if complete else "INCOMPLETE",
            "stop_rule": "mAP50-95 <= each matched-resolution parent minus 0.5 pp at both 1024 and 1280",
            "resolutions": rows,
        }
    return summaries


def missing_channel_details(root, channel):
    model = HOLDOUT_CHANNELS[channel].model
    logs = root.with_name(root.name + "-logs")
    stage = logs / channel
    preparation = logs / f"prepare_{model}"
    if model in SOUP_PARENTS and not (root / "soups" / f"{model}.json").is_file():
        stage = preparation
    exit_code = stage / "exit_code.txt"
    stderr = stage / "stderr.log"
    return {
        "status": "unavailable",
        "exit_code": int(exit_code.read_text(encoding="utf-8-sig").strip()) if exit_code.is_file() else None,
        "stderr": str(stderr) if stderr.is_file() else None,
    }


def run(train_zip, root, channels, repetitions, dataset=None, unavailable=(), *, fusion_followup=False,
        final_followup=False):
    started = perf_counter()
    images, members, history = load_history()
    new, provenance = load_new(root, channels, images, history)
    members |= new
    if dataset is None:
        truth, dimensions = read_truth_archive(train_zip, images)
    else:
        truth, dimensions = read_truth(validation_images(VAL, dataset))
    scene_blocks, scene_masks = scene_inputs(sorted(images))
    draws = scene_resamples(scene_blocks, len(images), repetitions)
    cases = {}
    baseline = history["cases"][WINNER]["competition_score"]
    absent = Counter()
    fusion_followup = fusion_followup or final_followup
    references = {}
    reference_draws = {}
    followup = {}
    if fusion_followup:
        registered = final_fusion_matrix() if final_followup else fusion_matrix()
        source = root / "scored" / "comparison.json"
        prior = json.loads(source.read_text(encoding="utf-8"))
        source_hash = digest(source)
        if prior["holdout_sha256"] != history["holdout_sha256"] or any(
            prior["candidate_provenance"][name]["candidate_sha256"] != provenance[name]["candidate_sha256"]
            for name in channels
        ):
            raise ValueError("Follow-up candidates differ from the completed P0 report")
        references[FUSION_ANCHOR] = prior["cases"][FUSION_ANCHOR]["competition_score"]
        followup["fusion_followup"] = {
            "source": str(source), "source_sha256": source_hash,
            "weighted_anchor": FUSION_ANCHOR, "selection": "exploratory_same_holdout",
        }
        if final_followup:
            previous = root / "scored-fusion-followup" / "comparison.json"
            earlier = json.loads(previous.read_text(encoding="utf-8"))
            if (earlier["holdout_sha256"] != history["holdout_sha256"]
                    or earlier["fusion_followup"]["source_sha256"] != source_hash):
                raise ValueError("Earlier fusion report does not match the completed P0 report")
            for key in (FINAL_BEST, FINAL_LOW_COST):
                references[key] = earlier["cases"][key]["competition_score"]
            followup["final_followup"] = {
                "source": str(previous), "source_sha256": digest(previous),
                "current_best_reference": FINAL_BEST, "low_cost_reference": FINAL_LOW_COST,
            }
        reported = {}
    else:
        registered = matrix(channels)
        diagnostics = json.loads((CLAUDE / "diag12.result.json").read_text(encoding="utf-8"))
        reported = {"baseline8": 48.5842, "rgb5": 48.947,
                    "r1x2": diagnostics["weights_r1x2"]["mAP"], "r1x3": diagnostics["weights_r1x3"]["mAP"],
                    "a_half_r1x2": diagnostics["weights_A x0.5,r1x2"]["mAP"],
                    "a_zero_r1x2_claude": diagnostics["weights_A x0, r1x2"]["mAP"]}
    for case, (selection, weights) in registered.items():
        retained = build_predictions(images, members, selection, weights)
        archive = validated_archive(retained)
        official = score_competition(truth, archive)
        if case == "baseline8":
            if official != baseline:
                raise ValueError("Historical baseline differs from all 120 recorded AP cells")
            base_predictions = archive
        if case in references and official != references[case]:
            raise ValueError(f"Control replay differs from the recorded competition score: {case}")
        ranked, counts, sizes = rank_diagnostics(truth, archive, dimensions)
        full_draw = bootstrap_scores(ranked, counts, [np.ones(len(images), dtype=int)])[0, 0]
        if not np.isclose(full_draw, official["mAP50-95"], atol=1e-13, rtol=0):
            raise ValueError(f"Paired resampling preparation disagrees with official score: {case}")
        sampled = bootstrap_scores(ranked, counts, draws)
        if case == "baseline8":
            base_sampled = sampled
            for weight in draws:
                absent.update(CLASSES[i] for i, count in enumerate(counts @ weight) if not count)
        if case in references:
            reference_draws[case] = sampled
        metrics = comparison_metrics(official)
        baseline_metrics = comparison_metrics(baseline)
        delta = {key: 100 * (value - baseline_metrics[key]) for key, value in metrics.items()}
        extra_times = {name: provenance[name]["metrics"]["gpu_inference_seconds"]
                       for name in selection if name in provenance}
        extra_wall = {name: provenance[name]["metrics"]["inference_wall_seconds"]
                      for name in selection if name in provenance}
        weighted_members = dict(zip(selection, weights)) if weights is not None else None
        case_row = {
            "members": selection, "weights": weighted_members, "metrics": metrics,
            "competition_score": official, "delta_vs_baseline_pp": delta,
            "scene_paired_bootstrap_vs_baseline": pair_bootstrap(base_sampled, sampled),
            "scene_slices": {
                label: {"images": len(ids), "gt_counts": Counter(CLASSES[box.category] for stem in ids for box in truth[stem]),
                        "score": score_competition(
                            {stem: truth[stem] for stem in archive if stem in ids},
                            {stem: rows for stem, rows in archive.items() if stem in ids},
                        )}
                for label, ids in scene_masks.items()
            },
            "size_metrics": sizes, "coverage_vs_baseline": match_coverage(truth, dimensions, base_predictions, archive),
            "background_fp_conf_ge_0.50_iou_lt_0.10": high_confidence_background(truth, archive, dimensions),
            "class_sensitivity": rare_sensitivity(truth, official, baseline),
            "channel_count": len(selection), "new_gpu_forward_seconds": sum(extra_times.values()),
            "new_gpu_forward_seconds_by_channel": extra_times,
            "new_predict_wall_seconds": sum(extra_wall.values()),
            "new_predict_wall_seconds_by_channel": extra_wall,
            "delta_pp_per_new_gpu_forward_minute": (60 * delta["mAP50-95"] / sum(extra_times.values())
                                                   if extra_times and len(selection) > len(BASE) else None),
            "delta_pp_per_new_predict_wall_minute": (60 * delta["mAP50-95"] / sum(extra_wall.values())
                                                    if extra_wall and len(selection) > len(BASE) else None),
        }
        if fusion_followup and case != "baseline8":
            weighted_metrics = comparison_metrics(references[FUSION_ANCHOR])
            case_row["delta_vs_weighted_anchor_pp"] = {
                key: 100 * (value - weighted_metrics[key]) for key, value in metrics.items()
            }
            case_row["scene_paired_bootstrap_vs_weighted_anchor"] = pair_bootstrap(
                reference_draws[FUSION_ANCHOR], sampled
            )
        if final_followup and case not in references and case != "baseline8":
            for label, reference in (("current_best", FINAL_BEST), ("low_cost", FINAL_LOW_COST)):
                reference_metrics = comparison_metrics(references[reference])
                case_row[f"delta_vs_{label}_pp"] = {
                    key: 100 * (value - reference_metrics[key]) for key, value in metrics.items()
                }
                case_row[f"scene_paired_bootstrap_vs_{label}"] = pair_bootstrap(reference_draws[reference], sampled)
        if case in reported:
            claude = score_competition(truth, retained)
            unrounded_map = 100 * claude["mAP50-95"]
            case_row["claude_reproduction"] = {
                "reported_pct": reported[case], "formal_zip_pct": 100 * official["mAP50-95"],
                "without_zip_roundtrip_pct": unrounded_map,
                "same_reported_precision": round(unrounded_map, 4 if case == "baseline8" else 3) == reported[case],
            }
        print(f"{case}: {100*metrics['mAP50-95']:.4f}% ({delta['mAP50-95']:+.4f} pp)", flush=True)
        cases[case] = case_row

    raw_coverage = {}
    tile_diagnostics = {}
    if final_followup:
        r1_without_1536 = ("r1_1280", "r1_1280_flip", "r1_tiles_2x2")
        for channel, reference_members in (
            ("b2long_1280", (*r1_without_1536, "r1_1536")),
            ("r1_1536", r1_without_1536),
        ):
            reference_pool = {stem: [box for name in reference_members for box in members[name][stem]]
                              for stem in images}
            raw_coverage[channel] = {
                "reference_pool_members": reference_members,
                "coverage_and_exclusive": match_coverage(truth, dimensions, reference_pool, members[channel]),
            }
    for channel in (() if fusion_followup else channels):
        spec = HOLDOUT_CHANNELS[channel]
        if spec.model in SOUP_PARENTS:
            raw_coverage[channel] = {
                f"vs_{parent}_{spec.imgsz}": match_coverage(truth, dimensions, members[key], members[channel])
                for parent in SOUP_PARENTS[spec.model]
                if (key := f"{parent}_{spec.imgsz}") in members
            }
            continue
        reference = HISTORICAL_MODEL_CHANNELS[spec.model]
        raw_coverage[channel] = {
            "reference": reference,
            "coverage_and_exclusive": match_coverage(truth, dimensions, members[reference], members[channel]),
        }
        budget_full = TILE_BUDGETS.get(channel)
        if budget_full in channels:
            raw_coverage[channel]["budget_matched_reference"] = budget_full
            raw_coverage[channel]["coverage_vs_budget_matched_reference"] = match_coverage(
                truth, dimensions, members[budget_full], members[channel]
            )
        if channel in TILE_BUDGETS:
            path = root / "candidates" / f"{channel}.tiles.json.gz"
            tile_diagnostics[channel] = summarize_tiles(
                read_gzip(path), members[channel], dimensions, provenance[channel]["tile_options"]["edge_pixels"]
            )
    return {
        "holdout_sha256": history["holdout_sha256"], "images": len(images),
        "historical_checkpoint_provenance": history["inference"],
        "completed_channels": channels, "candidate_provenance": provenance,
        "missing_channels": [] if fusion_followup else [name for name in NEW if name not in channels],
        **followup,
        "unavailable_channels": {name: missing_channel_details(root, name) for name in unavailable},
        "budget_comparisons": compare_budgets(provenance),
        "wbf": {"iou": WBF_IOU, "candidate_confidence": PRIMARY, "conf_type": "avg",
                "allows_overflow": False, "top": MAX_BOXES},
        "scene_bootstrap": {"group_source": str(REVIEWED), "groups": len(scene_blocks),
                            "largest_group": max(map(len, scene_blocks)), "repetitions": repetitions,
                            "seed": 20261124, "absent_class_draws": absent},
        "size_metrics": {"small": "sqrt(pixel area) < 32", "medium": "32 <= sqrt(pixel area) < 96",
                         "large": "sqrt(pixel area) >= 96", "macro": "GT-present classes only",
                         "out_of_size_rule": "match in-band GT first, ignore matches to out-of-band GT and unmatched out-of-band predictions"},
        "coverage_rule": "maximum same-class one-to-one counts independently per reported band; "
                         "exclusive means no qualifying edge in the other system",
        "cases": cases, "raw_candidate_coverage": raw_coverage, "tile_diagnostics": tile_diagnostics,
        "soup_comparisons": compare_soups(cases),
        "elapsed_seconds": perf_counter() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    truth_source = parser.add_mutually_exclusive_group(required=True)
    truth_source.add_argument("--train-zip", type=Path, help="Read truth directly from the official Train2000 ZIP")
    truth_source.add_argument("--dataset", type=Path, help="Read the extracted Train2000 dataset")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--weights-only", action="store_true")
    selection.add_argument("--channels", nargs="+", choices=NEW, help="Explicit completed channels after a partial run")
    selection.add_argument("--available", action="store_true", help="Score channels with completed sidecars; report missing channels")
    selection.add_argument("--fusion-followup", action="store_true", help="Score registered post-P0 fusion ablations")
    selection.add_argument("--final-followup", action="store_true", help="Score the eight final cached fusion variants")
    parser.add_argument("--bootstrap-repeats", type=int, default=300)
    args = parser.parse_args()
    if args.bootstrap_repeats < 2:
        parser.error("--bootstrap-repeats must be at least 2")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    channels = () if args.weights_only else tuple(dict.fromkeys(args.channels or NEW))
    if args.fusion_followup:
        channels = FUSION_CHANNELS
    elif args.final_followup:
        channels = FINAL_CHANNELS
    missing = ()
    if args.available:
        missing = tuple(name for name in channels if not (args.root / "candidates" / f"{name}.json").is_file())
        channels = tuple(name for name in channels if name not in missing)
        if not channels:
            parser.error("No completed R4-B channels are available to score")
    if args.fusion_followup:
        results = run(args.train_zip, args.root, channels, args.bootstrap_repeats, args.dataset, fusion_followup=True)
    elif args.final_followup:
        results = run(args.train_zip, args.root, channels, args.bootstrap_repeats, args.dataset, final_followup=True)
    else:
        results = run(args.train_zip, args.root, channels, args.bootstrap_repeats, args.dataset, missing)
    args.output.mkdir(parents=True)
    write_json(args.output / "comparison.json", results)


if __name__ == "__main__":
    main()
