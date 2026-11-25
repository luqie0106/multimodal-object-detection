"""Replay frozen F1 and replace the same 1024 RGB reference slot with each R5-A model."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from bt1ab_candidate_eval import maximum_matched_count
from e05_competition_eval import Box, CLASSES, read_labels, score_competition, write_json
from make_results_zip import check_archive, comparison_metrics, write_archive
from postproc_eval import above_cutoff, fuse, submit
from r4a_quality_geometry import validated_archive
from r4b_collect_candidates import (
    FROZEN_CONFIG, WBF_IOU, digest, inputs, load_cached, read_predictions,
    runtime_sha256, save_candidates, test_recipe,
)
from r4b_evaluate import ROOT as HISTORY_ROOT, final_fusion_matrix, load_history, load_new, overlap_lists
from r5a_collect_candidates import (
    DATASET, EXPERIMENTS, SPLIT, INFERENCE_OPTIONS, evaluation_images, raw_predictor, reuse_candidates,
)
from r5a_evaluate import DEFAULT_CACHES as E_CACHE_ROOT, EXPERIMENT_IDS
from train_bt import rebase


SLOT = "r0_1024"
CACHE_ROOT = Path("runs/val/mmd-r5a-f1/candidates")
RUNS = Path("runs/rgbdt")
CHANNELS = {"rgb": (3, ()), "rgbir": (6, ("infrared",)), "rgbdepth": (4, ("depth",)),
            "rgbdt": (7, ("infrared", "depth"))}
RECALL_THRESHOLDS = (0.50, 0.75, 0.90)


def frozen_state():
    recipe = test_recipe("best")
    channels = tuple(recipe["channels"])
    weights = recipe["weights"]
    if (channels, tuple(weights)) != final_fusion_matrix()["F1"]:
        raise ValueError("Frozen F1 channel order or weights differ from the historical replay")
    slot = recipe["channels"][SLOT]
    if (slot.model, slot.imgsz, slot.flip, slot.grid) != ("r0", 1024, False, 0):
        raise ValueError("Unexpected geometry for the controlled replacement slot")
    reference = recipe["score"]
    path = Path(reference["source"])
    if digest(path) != reference["source_sha256"]:
        raise ValueError(f"F1 reference score hash differs: {path}")
    report = json.loads(path.read_bytes())
    return recipe, channels, weights, report


def partition(images, dataset):
    split = json.loads(SPLIT.read_bytes())
    if split["status"] != "healthy":
        raise ValueError(f"R5-A split is {split['status']}")
    membership = {}
    for name in ("fit", "select", "evaluate"):
        for path in split["splits"][name]:
            stem = Path(rebase(path, dataset)).stem.casefold()
            if stem in membership:
                raise ValueError(f"Duplicated stem in R5-A split: {stem}")
            membership[stem] = name
    return {image.stem: membership[image.stem.casefold()] for image in images}


def expected_cache(experiment, images, image_hash):
    config = json.loads(EXPERIMENTS.read_bytes())
    spec = config["experiments"][experiment]
    run = RUNS / f"mmd-r5a-{experiment.lower()}"
    marker = run / "r5a_complete.json"
    complete = json.loads(marker.read_bytes())
    expected = {"experiment": experiment, "completed_epochs": config["training"]["epochs"],
                "manifest_sha256": digest(SPLIT), "config_sha256": digest(EXPERIMENTS)}
    if any(complete.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Completed training provenance differs: {marker}")
    weight = run / "weights/best.pt"
    checkpoint_hash = digest(weight)
    if checkpoint_hash != complete["checkpoint_sha256"]:
        raise ValueError(f"Best checkpoint differs from completion marker: {weight}")
    return {
        **expected, "protocol": "r5a-f1-replacement-v1", "scope": "holdout", "channel": experiment,
        "grid": 0, "flip": False, "imgsz": 1024, "checkpoint": weight.as_posix(),
        "checkpoint_sha256": checkpoint_hash, "training_complete_sha256": digest(marker),
        "modality": spec["modality"], "seed": spec["seed"], "p2": spec["p2"],
        "image_count": len(images), "image_list_sha256": image_hash,
        "inference_options": INFERENCE_OPTIONS, "frozen_config_sha256": digest(FROZEN_CONFIG),
        "collector_sha256": digest(Path(__file__).resolve()),
        "inference_runtime_sha256": runtime_sha256(Path(__file__).resolve().parent),
    }


def historical_inputs(images, channels, report):
    stems, members, history = load_history()
    if tuple(stems) != tuple(image.stem for image in images):
        raise ValueError("Historical cache image order differs from the F1 holdout")
    new_channels = tuple(name for name in channels if name not in members)
    new, provenance = load_new(HISTORY_ROOT, new_channels, stems, history)
    for name, record in provenance.items():
        if record["candidate_sha256"] != report["candidate_provenance"][name]["candidate_sha256"]:
            raise ValueError(f"Cache differs from frozen F1 scoring run: {name}")
    return members | new, provenance


def validate_pairs(images, dataset, modality):
    for image in images:
        if not image.is_file():
            raise FileNotFoundError(image)
        relative = image.relative_to(dataset / "visible")
        for folder in CHANNELS[modality][1]:
            paired = dataset / folder / relative
            if not paired.is_file():
                raise FileNotFoundError(paired)


def preflight(images, image_hash, dataset, experiments):
    _, channels, _, report = frozen_state()
    historical_inputs(images, channels, report)
    membership = partition(images, dataset)
    print(f"Historical caches verified; holdout membership: {dict(Counter(membership.values()))}", flush=True)
    all_images = set(images) | set(evaluation_images(SPLIT, dataset))
    for image in all_images:
        label = dataset / "labels" / f"{image.stem}.txt"
        if not label.is_file():
            raise FileNotFoundError(label)
    for experiment in experiments:
        record = expected_cache(experiment, images, image_hash)
        validate_pairs(all_images, dataset, record["modality"])
        print(f"{experiment}: verified completed training, best.pt SHA-256, and paired input paths", flush=True)


def collect(experiment, images, image_hash, dataset, cache, device):
    record = expected_cache(experiment, images, image_hash)
    weight = Path(record["checkpoint"])
    marker = weight.parents[1] / "r5a_complete.json"
    complete = json.loads(marker.read_bytes())
    e_images = evaluation_images(SPLIT, dataset)
    e_path = E_CACHE_ROOT / f"{experiment}.json.gz"
    e_complete = reuse_candidates(e_path, experiment, record, complete, marker,
                                  record["checkpoint_sha256"], digest(SPLIT), e_images)
    if load_cached(cache, record) is not None:
        if not e_complete:
            raise FileNotFoundError(f"Historical cache exists but its independently published E cache is missing: {e_path}")
        print(f"{experiment}: verified and reused complete holdout candidates", flush=True)
        return

    from ultralytics import YOLO

    started = perf_counter()
    checkpoint = record["checkpoint"]
    model = YOLO(checkpoint)
    channels = CHANNELS[record["modality"]][0]
    if (model.task != "detect" or model.names != dict(enumerate(CLASSES))
            or int(model.model.yaml.get("channels", 3)) != channels):
        raise ValueError(f"Unexpected detector task, class order, or input channels: {checkpoint}")
    if record["imgsz"] % int(model.model.stride.max()):
        raise ValueError(f"Frozen inference side and detector stride differ: {checkpoint}")

    e_stems = {image.stem for image in e_images}
    historical_stems = {image.stem for image in images}
    if e_complete:
        with gzip.open(e_path, "rt", encoding="utf-8") as stream:
            e_rows = json.load(stream)["candidates"]
        predictions = {stem: [Box(int(row[0]), tuple(row[1:5]), row[5]) for row in e_rows[stem]["post_nms"]]
                       for stem in historical_stems & e_stems}
    else:
        e_rows, predictions = {}, {}
    needed = {image.stem: image for image in (images if e_complete else [*images, *e_images])}
    planned = [image for stem, image in needed.items() if stem not in predictions]
    predictor = None if e_complete else raw_predictor()
    forward_seconds = 0.0
    for index, image in enumerate(planned, 1):
        result = model.predict([str(image)] if channels > 3 else str(image), device=device,
                               predictor=predictor, save=False, verbose=False, **INFERENCE_OPTIONS)[0]
        if Path(result.path).stem != image.stem:
            raise ValueError(f"Prediction path {result.path} does not match {image}")
        rows = read_predictions(result)
        if image.stem in historical_stems:
            predictions[image.stem] = rows
        if not e_complete and image.stem in e_stems:
            e_rows[image.stem] = {
                "pre_nms": model.predictor.raw_by_image[0], "pre_nms_count": model.predictor.raw_counts_by_image[0],
                "post_nms": [[box.category, *box.xywh, box.confidence] for box in rows], "post_nms_count": len(rows),
            }
        forward_seconds += result.speed["inference"] / 1000
        if index % 100 == 0:
            print(f"{experiment}: {index}/{len(planned)}", flush=True)

    if not e_complete:
        e_meta = {
            "protocol": "r5a-candidates-v1", "experiment": experiment, "modality": record["modality"],
            "p2": record["p2"], "seed": record["seed"], "split_sha256": record["manifest_sha256"],
            "manifest_sha256": record["manifest_sha256"], "config_sha256": record["config_sha256"],
            "training_complete_sha256": record["training_complete_sha256"],
            "checkpoint_sha256": record["checkpoint_sha256"], "completed_epochs": record["completed_epochs"],
            "image_count": len(e_images), "pre_nms_saved_cap_per_image": 1000,
            "image_list_sha256": sha256("".join(f"{x.as_posix()}\n" for x in e_images).encode()).hexdigest(),
            "inference_options": INFERENCE_OPTIONS, "seconds": perf_counter() - started,
        }
        e_path.parent.mkdir(parents=True, exist_ok=True)
        e_staged = e_path.with_suffix(".tmp")
        with gzip.open(e_staged, "wt", encoding="utf-8") as stream:
            json.dump({"metadata": e_meta, "candidates": e_rows}, stream, allow_nan=False, separators=(",", ":"))
        e_staged.replace(e_path)

    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{experiment}.json.gz"
    staged = path.with_suffix(".gz.tmp")
    save_candidates(staged, predictions)
    staged.replace(path)
    record.update(status="complete", candidate_sha256=digest(path), seconds=perf_counter() - started,
                  gpu_forward_seconds=forward_seconds, collected_forwards=len(planned))
    sidecar = cache / f"{experiment}.json"
    staged = sidecar.with_suffix(".json.tmp")
    write_json(staged, record)
    staged.replace(sidecar)
    print(f"{experiment}: {len(planned)} forwards, {forward_seconds:.1f}s GPU forward, {record['seconds']:.1f}s total",
          flush=True)


def candidate_stats(predictions):
    counts = list(map(len, predictions.values()))
    return {"total": sum(counts), "mean_per_image": sum(counts) / len(counts), "max_per_image": max(counts)}


def recall(truth, predictions):
    total = sum(map(len, truth.values()))
    matched = Counter()
    for stem, targets in truth.items():
        edges = overlap_lists(targets, predictions[stem])
        for threshold in RECALL_THRESHOLDS:
            matched[threshold] += maximum_matched_count(
                [[index for index, overlap in candidates if overlap >= threshold] for candidates in edges])
    return {f"{threshold:.2f}": {"matched": matched[threshold], "ground_truth": total,
                                "recall": matched[threshold] / total if total else None}
            for threshold in RECALL_THRESHOLDS}


def fused_predictions(stems, channels, weights, members, replacement=None):
    staged, retained = {}, {}
    for stem in stems:
        per_channel = [replacement[stem] if name == SLOT and replacement is not None
                       else members[name][stem] for name in channels]
        staged[stem] = fuse(per_channel, WBF_IOU, weights)
        retained[stem] = submit(staged[stem], 0)
    return staged, retained


def scored(truth, predictions, unseen):
    subset_truth = {stem: truth[stem] for stem in unseen}
    subset_predictions = {stem: rows for stem, rows in predictions.items() if stem in unseen}
    return {
        "historical_600": {"competition_score": score_competition(truth, predictions),
                           "recall_top100": recall(truth, predictions)},
        "r5a_e_intersect_holdout": {"competition_score": score_competition(subset_truth, subset_predictions),
                                   "recall_top100": recall(subset_truth, subset_predictions)},
    }


def score(images, image_hash, dataset, experiments, cache, output):
    recipe, channels, weights, report = frozen_state()
    members, provenance = historical_inputs(images, channels, report)
    truth = {image.stem: read_labels(dataset / "labels" / f"{image.stem}.txt")[0] for image in images}
    memberships = partition(images, dataset)
    unseen = {stem for stem, group in memberships.items() if group == "evaluate"}
    if not unseen:
        raise ValueError("Expected R5-A E images in the historical F1 holdout")
    records = {}
    base_record = report["cases"][recipe["score"]["case"]]["competition_score"]
    output.mkdir(parents=True, exist_ok=False)
    for name, experiment in [("F1", None), *((f"F1-{item}", item) for item in experiments)]:
        replacement = None
        if experiment is not None:
            loaded = load_cached(cache, expected_cache(experiment, images, image_hash), load_rows=True)
            if loaded is None:
                raise FileNotFoundError(cache / f"{experiment}.json")
            provenance[experiment], replacement = loaded
            if replacement.keys() != truth.keys():
                raise ValueError(f"Replacement candidate IDs do not match frozen holdout: {experiment}")

        staged, retained = fused_predictions(truth, channels, weights, members, replacement)
        archive = output / name / "results.zip"
        archive.parent.mkdir()
        write_archive(retained, archive)
        official = check_archive(archive, truth.keys())
        scores = scored(truth, official, unseen)
        if experiment is None and scores["historical_600"]["competition_score"] != base_record:
            raise ValueError("F1 replay differs from the frozen report's full competition score")
        slot_rows = members[SLOT] if replacement is None else replacement
        records[name] = {
            "channels": list(channels), "weights": weights, "slot_source": experiment or "r0",
            "archive": archive.relative_to(output).as_posix(), "scores": scores,
            "candidate_counts": {"replacement_slot_post_nms": candidate_stats(slot_rows),
                                 "wbf_raw": candidate_stats(staged),
                                 "wbf_before_top100": candidate_stats(
                                     {stem: above_cutoff(rows) for stem, rows in staged.items()}),
                                 "official_top100": candidate_stats(official)},
            "slot_standalone": scored(
                truth, validated_archive({stem: submit(rows, 0) for stem, rows in slot_rows.items()}), unseen),
        }
        print(f"{name}: {100*scores['historical_600']['competition_score']['mAP50-95']:.4f}% (historical 600)",
              flush=True)

    for case in records.values():
        deltas = {}
        for reference in ("F1", "F1-A0"):
            if reference not in records:
                continue
            deltas[reference] = {}
            for scope, current in case["scores"].items():
                base = records[reference]["scores"][scope]["competition_score"]
                metrics = comparison_metrics(current["competition_score"])
                old = comparison_metrics(base)
                deltas[reference][scope] = {key: 100 * (value - old[key]) for key, value in metrics.items()}
        case["delta_pp"] = deltas

    write_json(output / "comparison.json", {
        "protocol": "r5a-f1-replacement-v1", "frozen_version": recipe["version"], "replaced_slot": SLOT,
        "holdout_sha256": recipe["score"]["holdout_sha256"], "cases": records, "candidate_provenance": provenance,
        "holdout_r5a_membership": dict(Counter(memberships.values())),
        "r5a_e_intersect_holdout_stems": sorted(unseen),
        "r5a_e_intersect_holdout_gt_per_class": dict(Counter(
            CLASSES[box.category] for stem in unseen for box in truth[stem])),
        "r5a_e_full_count": len(evaluation_images(SPLIT, dataset)),
        "historical_600_interpretation": "legacy replay including R5-A fit and select images",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "collect", "score"))
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--cache", type=Path, default=CACHE_ROOT)
    parser.add_argument("--experiments", nargs="+", choices=EXPERIMENT_IDS, default=list(EXPERIMENT_IDS))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    if len(args.experiments) != len(set(args.experiments)):
        parser.error("duplicate experiments")
    if args.mode == "collect" and len(args.experiments) != 1:
        parser.error("collect takes exactly one experiment")
    if args.mode == "score" and (args.output is None or args.output.exists()):
        parser.error("score requires a new --output directory")
    images, image_hash = inputs("holdout", args.dataset)
    if args.mode == "preflight":
        preflight(images, image_hash, args.dataset, args.experiments)
    elif args.mode == "collect":
        collect(args.experiments[0], images, image_hash, args.dataset, args.cache, args.device)
    else:
        score(images, image_hash, args.dataset, args.experiments, args.cache, args.output)


if __name__ == "__main__":
    main()
