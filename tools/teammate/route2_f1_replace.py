"""Route 2 controlled F1 replacement: replay frozen F1, then swap ONE member slot for a Route 2 candidate cache.

Reuses the R5-A replay helpers (frozen_state, historical_inputs, fused_predictions, candidate_stats, recall) and the
official scorer unchanged. The F1 replay must reproduce the frozen score first; otherwise nothing else is scored.
Members, order, weights, WBF IoU and the Top-100 rule come only from the frozen config; nothing is tuned here.
"""

import argparse
from collections import Counter
from importlib.metadata import version
from math import isclose
from pathlib import Path
from platform import python_version
from subprocess import check_output
from time import perf_counter

from e05_competition_eval import CLASSES, MAX_BOXES, iou, read_labels, score_competition, write_json
from make_results_zip import check_archive, comparison_metrics, write_archive
from postproc_eval import above_cutoff, submit
from r3_evaluate import read_gzip, read_truth, unpack
from r4b_collect_candidates import HOLDOUT_HASH, WBF_IOU, digest, inputs
from r4b_evaluate import rank_diagnostics
from r5a_f1_replacement import candidate_stats, frozen_state, fused_predictions, historical_inputs, recall

# slot in the frozen F1 -> Route 2 run that replaces it (same imgsz 1024, no flip, no tiling)
CASES = (("F1-E4s1", "r0_1024", "route2-e4s1-bal-rgb-b8-w4"),
         ("F1-RGBDTs0", "a1024", "route2-e1-rgbdt-b8-w4"))
HISTORY_FILES = (  # relative to runs/val; the exact historical inputs the frozen F1 replay reads
    "bt1ab-candidate-eval/candidates.json.gz", "bt1-followups/tta/a1024_flip.json.gz",
    "mmd-r3-r0r1-b2long-150ep-score/comparison.json", "mmd-r3-r0r1-b2long-150ep-score/b2long_1024_candidates.json.gz",
    "mmd-r3-r0r1-b2long-150ep-score/r0_1024_candidates.json.gz", "mmd-r3-r0r1-b2long-150ep-score/r1_1280_candidates.json.gz",
    "mmd-r4b-p0/scored-final-followup/comparison.json",
    *(f"mmd-r4b-p0/candidates/{name}" for name in (
        "r1_1280_flip.json", "r1_1280_flip.json.gz", "r1_1536.json", "r1_1536.json.gz", "r1_tiles_2x2.json",
        "r1_tiles_2x2.json.gz", "r1_tiles_2x2.tiles.json.gz", "b2long_1280.json", "b2long_1280.json.gz")),
)
FOCUS = ("boat", "animal", "ball", "tricycle")
ADD = "ADD"  # case slot meaning "append as an extra member" instead of replacing a frozen one


def missing_files(root=Path("runs/val")):
    return [name for name in HISTORY_FILES if not (root / name).is_file()]


def load_route2(name, root, images, image_hash, imgsz=1024):
    sidecar = read_json(root / f"{name}.json")
    path = root / f"{name}.json.gz"
    if (sidecar.get("status") != "complete" or sidecar["holdout_sha256"] != HOLDOUT_HASH
            or sidecar["image_list_sha256"] != image_hash or (imgsz is not None and sidecar["imgsz"] != imgsz)
            or digest(path) != sidecar["candidate_sha256"]):
        raise ValueError(f"Route 2 candidate cache does not match the frozen holdout run: {path}")
    rows = unpack(read_gzip(path))
    if rows.keys() != {image.stem for image in images}:
        raise ValueError(f"Route 2 candidate IDs differ from the 600 holdout images: {path}")
    return sidecar, rows


def read_json(path):
    import json

    return json.loads(path.read_text(encoding="utf-8"))


def duplicate_false_positives(truth, predictions, threshold=0.5):
    """Greedy same-class matching at IoU>=threshold: TP, duplicates of an already matched GT, and other false positives."""
    tp = duplicate = other = 0
    for stem, boxes in predictions.items():
        taken = set()
        for box in sorted(boxes, key=lambda item: -item.confidence):
            overlaps = [(index, iou(box.xyxy, gt.xyxy)) for index, gt in enumerate(truth[stem])
                        if gt.category == box.category]
            free = [(index, value) for index, value in overlaps if value >= threshold and index not in taken]
            if free:
                taken.add(max(free, key=lambda pair: pair[1])[0])
                tp += 1
            elif any(value >= threshold for _, value in overlaps):
                duplicate += 1
            else:
                other += 1
    return {"tp": tp, "duplicate_fp": duplicate, "other_fp": other, "iou": threshold}


def truncation(staged):
    over = [len(rows) for rows in map(above_cutoff, staged.values()) if len(rows) > MAX_BOXES]
    return {"images_over_limit": len(over), "boxes_dropped": sum(count - MAX_BOXES for count in over)}


def official(retained, archive, truth):
    archive.parent.mkdir(parents=True, exist_ok=True)
    write_archive(retained, archive)
    parsed = check_archive(archive, truth.keys())
    return parsed, score_competition(truth, parsed)


def evaluate(name, truth, dimensions, channels, weights, members, output, slot_rows):
    started = perf_counter()
    staged, retained = fused_predictions(truth, channels, weights, members)
    parsed, score = official(retained, output / name / "results.zip", truth)
    _, _, sizes = rank_diagnostics(truth, parsed, dimensions)
    standalone_parsed, standalone = official({stem: submit(rows, 0) for stem, rows in slot_rows.items()},
                                             output / name / "slot_standalone.zip", truth)
    record = {
        "score": score, "size_bands": {band: value["metrics"] for band, value in sizes.items()},
        "size_ground_truth": {band: value["ground_truth"] for band, value in sizes.items()},
        "recall_top100": recall(truth, parsed), "matching": duplicate_false_positives(truth, parsed),
        "candidates": {"slot_post_nms": candidate_stats(slot_rows), "wbf_raw": candidate_stats(staged),
                       "wbf_above_cutoff": candidate_stats({s: above_cutoff(r) for s, r in staged.items()}),
                       "official_top100": candidate_stats(parsed)},
        "top100_truncation": truncation(staged),
        "slot_standalone": {"metrics": comparison_metrics(standalone), "per_class": {
            name: values["AP50-95"] for name, values in standalone["per_class"].items()}},
        "seconds": perf_counter() - started, "archive_bytes": (output / name / "results.zip").stat().st_size,
    }
    print(f"{name}: {100 * score['mAP50-95']:.4f}% ({record['seconds']:.0f}s)", flush=True)
    return record


def deltas(record, base):
    now, old = comparison_metrics(record["score"]), comparison_metrics(base["score"])
    return {
        "metrics_pp": {key: 100 * (now[key] - old[key]) for key in now},
        "per_class_pp": {name: 100 * (values["AP50-95"] - base["score"]["per_class"][name]["AP50-95"])
                         for name, values in record["score"]["per_class"].items()},
        "size_bands_pp": {band: 100 * (metrics["mAP50-95"] - base["size_bands"][band]["mAP50-95"])
                          for band, metrics in record["size_bands"].items()},
    }


def summary(records, replacements):
    names = list(records)
    lines = ["| case | mAP50-95 | AP50 | AP75 | AP90 | AP95 | d mAP vs F1 (pp) |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name in names:
        m = comparison_metrics(records[name]["score"])
        d = "" if name == "F1" else f"{records[name]['delta_vs_F1']['metrics_pp']['mAP50-95']:+.4f}"
        lines.append(f"| {name} | " + " | ".join(f"{100 * m[k]:.4f}" for k in ("mAP50-95", "AP50", "AP75", "AP90", "AP95"))
                     + f" | {d} |")
    lines += ["", "| class | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    for cls in CLASSES:
        cells = []
        for name in names:
            value = 100 * records[name]["score"]["per_class"][cls]["AP50-95"]
            delta = "" if name == "F1" else f" ({records[name]['delta_vs_F1']['per_class_pp'][cls]:+.1f})"
            cells.append(f"{value:.1f}{delta}")
        lines.append(f"| {'**' + cls + '**' if cls in FOCUS else cls} | " + " | ".join(cells) + " |")
    lines += ["", "| size band (mAP50-95) | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    for band in ("small", "medium", "large"):
        lines.append(f"| {band} | " + " | ".join(f"{100 * records[n]['size_bands'][band]['mAP50-95']:.2f}" for n in names) + " |")
    lines += ["", "| case | TP@.5 | duplicate FP@.5 | other FP@.5 | recall@.5 | recall@.75 | recall@.9 | wbf raw boxes | "
              "above cutoff | official top100 | images >100 | boxes dropped | slot candidates |",
              "|---|" + "---:|" * 12]
    for name in names:
        r = records[name]
        lines.append(f"| {name} | {r['matching']['tp']} | {r['matching']['duplicate_fp']} | {r['matching']['other_fp']} | "
                     + " | ".join(f"{r['recall_top100'][k]['recall']:.4f}" for k in ("0.50", "0.75", "0.90")) + " | "
                     f"{r['candidates']['wbf_raw']['total']} | {r['candidates']['wbf_above_cutoff']['total']} | "
                     f"{r['candidates']['official_top100']['total']} | {r['top100_truncation']['images_over_limit']} | "
                     f"{r['top100_truncation']['boxes_dropped']} | {r['candidates']['slot_post_nms']['total']} |")
    lines += ["", "| replaced slot | new member standalone mAP50-95 | replaced F1 slot standalone mAP50-95 |", "|---|---:|---:|"]
    for name, slot in replacements.items():
        lines.append(f"| {slot} ({name}) | {100 * records[name]['slot_standalone']['metrics']['mAP50-95']:.4f} | "
                     f"{100 * records['F1']['slot_standalone']['metrics']['mAP50-95']:.4f} |")
    return "\n".join(lines) + "\n"


def run(mode, candidates, dataset, output, cases=CASES):
    missing = missing_files()
    if missing:
        raise FileNotFoundError("Missing historical F1 inputs under runs/val: " + ", ".join(missing))
    images, image_hash = inputs("holdout", dataset)
    recipe, channels, weights, report = frozen_state()
    members, provenance = historical_inputs(images, channels, report)
    new = {name: load_route2(run_name, candidates, images, image_hash, None if slot == ADD else 1024)
           for name, slot, run_name in cases}
    for name, slot, _ in cases:
        if slot == ADD:
            continue
        channel = recipe["channels"][slot]
        if (channel.imgsz, channel.flip, channel.grid) != (1024, False, 0):
            raise ValueError(f"Slot {slot} is not a plain 1024 member")
    print(f"preflight OK: {len(channels)} frozen members, {[s for _, s, _ in CASES]} replaceable, "
          f"{len(new)} Route 2 caches verified", flush=True)
    if mode == "preflight":
        return
    truth, dimensions = read_truth(images)
    reference = recipe["score"]
    base_record = report["cases"][reference["case"]]["competition_score"]
    output.mkdir(parents=True, exist_ok=False)
    records = {"F1": evaluate("F1", truth, dimensions, channels, weights, members, output, members["r0_1024"])}
    got = records["F1"]["score"]["mAP50-95"]
    exact = records["F1"]["score"] == base_record
    if not (isclose(got, reference["mAP50-95"], abs_tol=1e-9) and isclose(got, base_record["mAP50-95"], abs_tol=1e-9)):
        write_json(output / "replay_mismatch.json", {"replayed": got, "frozen": reference["mAP50-95"],
                                                      "frozen_report": base_record["mAP50-95"]})
        raise ValueError(f"F1 replay {100 * got:.4f}% differs from frozen {100 * reference['mAP50-95']:.4f}%; stopped")
    print(f"F1 replay reproduces the frozen score (exact dict equality: {exact})", flush=True)
    replacements = {}
    for name, slot, run_name in cases:
        swapped = {**members, slot: new[name][1]}
        if slot == ADD:  # 13th member appended after the 12 frozen ones, weight 1, nothing else changed
            records[name] = evaluate(name, truth, dimensions, (*channels, ADD), [*weights, 1], swapped, output, new[name][1])
        else:
            records[name] = evaluate(name, truth, dimensions, channels, weights, swapped, output, new[name][1])
        replacements[name] = slot
    for name in replacements:
        records[name]["delta_vs_F1"] = deltas(records[name], records["F1"])
    write_json(output / "comparison.json", {
        "protocol": "route2-f1-replacement-v1", "frozen_version": recipe["version"],
        "frozen_config_sha256": recipe["configuration_sha256"], "channels": list(channels), "weights": weights,
        "wbf_iou": WBF_IOU, "top": MAX_BOXES, "holdout_sha256": HOLDOUT_HASH, "f1_replay_exact_dict_equal": exact,
        "replacements": replacements,
        "route2_candidates": {name: {k: new[name][0][k] for k in (
            "run", "checkpoint_sha256", "candidate_sha256", "candidate_bytes", "candidates_total",
            "inference_seconds", "peak_reserved_bytes", "git_commit", "train_holdout_disjoint")} for name in new},
        "historical_input_sha256": {name: digest(Path("runs/val") / name) for name in HISTORY_FILES},
        "historical_provenance": provenance, "cases": records,
        "versions": {"python": python_version(), **{pkg: version(pkg) for pkg in ("numpy", "numba", "ensemble_boxes")}},
        "git_commit": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "interpretation": "Historical600 exploratory score; F1 members were selected on this same holdout",
    })
    (output / "summary.md").write_text(summary(records, replacements), encoding="utf-8")
    print((output / "summary.md").read_text(encoding="utf-8"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "score"))
    parser.add_argument("--candidates", type=Path, default=Path("runs/route2_f1/candidates"))
    parser.add_argument("--dataset", type=Path, default=Path("datasets/Train2000"))
    parser.add_argument("--output", type=Path, default=Path("runs/route2_f1/f1_replacement"))
    parser.add_argument("--case", action="append", metavar="NAME:SLOT:RUN",
                        help="Replacement to score (repeatable); default is the two registered cases")
    args = parser.parse_args()
    cases = tuple(tuple(item.split(":")) for item in args.case) if args.case else CASES
    run(args.mode, args.candidates, args.dataset.resolve(strict=True), args.output, cases)


if __name__ == "__main__":
    main()
