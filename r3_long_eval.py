"""Evaluate three 150-epoch models and fixed B2-baseline WBF combinations."""

import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean
from time import perf_counter

from bt1ab_followup_eval import measure_case
from e05_competition_eval import CLASSES, iou, validation_images, write_json
from e06_inference_eval import INFERENCE
from make_results_zip import check_archive, collect
from postproc_eval import submit
from r3_evaluate import CACHE, FLIP, REFERENCE, VAL, WBF_IOU, coverage, fused_boxes, load_members, read_truth, unpack

TRAIN = Path("runs/rgbdt")
RUNS = {
    "r0": TRAIN / "mmd-r3-r0-rgb-1024-b4-150ep-seed0",
    "r1": TRAIN / "mmd-r3-r1-rgb-1280-b4-150ep-seed0",
    "b2long": TRAIN / "mmd-r3-b2-rgb-1024-b4-150ep-seed1",
}
B2 = Path("runs/val/mmd-r3-b2-rgb-1024-b4-60ep-seed1")
B2_REFERENCE = B2 / "comparison.json"
B2_CACHE = B2 / "replacement_candidates.json.gz"
B2_REFERENCE_SHA = "a6c67a8ada8c36f4fd1eca90e8f27c96d959e49a5cef36d37bb9764cf82049ba"
BASE_MEMBERS = ("a1024", "b2_1024", "a1152", "b1152", "b1024_flip", "a1024_flip")
PASSES = (("r0_1024", "r0", 1024), ("r1_1280", "r1", 1280),
          ("b2long_1024", "b2long", 1024))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def configurations():
    base = BASE_MEMBERS
    return {
        "baseline_b2": base,
        "replace_r0": (base[0], "r0_1024", *base[2:]),
        "replace_r1": (*base[:3], "r1_1280", *base[4:]),
        "replace_both": (base[0], "r0_1024", base[2], "r1_1280", *base[4:]),
        "r0_r1_wbf": ("r0_1024", "r1_1280"),
        "add_r0": (*base, "r0_1024"),
        "add_r1": (*base, "r1_1280"),
        "add_both": (*base, "r0_1024", "r1_1280"),
        "replace_b2long": (base[0], "b2long_1024", *base[2:]),
        "long_models_wbf": ("r0_1024", "r1_1280", "b2long_1024"),
        "add_b2long": (*base, "b2long_1024"),
        "add_all_long": (*base, "r0_1024", "r1_1280", "b2long_1024"),
        "replace_b2long_add_r0_r1": (base[0], "b2long_1024", *base[2:], "r0_1024", "r1_1280"),
    }


def training_summary(run):
    import yaml

    with (run / "results.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file, skipinitialspace=True))
    config = yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8-sig"))
    target = int(config["epochs"])
    if [int(row["epoch"]) for row in rows] != list(range(1, target + 1)):
        raise ValueError(f"Incomplete training CSV: {run}")
    key = "metrics/mAP50-95(B)"
    values = [float(row[key]) for row in rows]
    switch = target - int(config["close_mosaic"])
    peak = max(values)
    logs = run.with_name(run.name + "-logs")
    if not logs.exists():
        logs = run
    if (logs / "exit_code.txt").exists():
        exit_code = int((logs / "exit_code.txt").read_text())
    else:
        exit_code = None
    # A successful resume has its own log and exit code; retain the original status as well.
    attempts = sorted(run.parent.glob(run.name + "-resume*-logs"),
                      key=lambda path: int(path.name.rsplit("-resume", 1)[1].split("-")[0]))
    final_logs = attempts[-1] if attempts else logs
    final_exit = int((final_logs / "exit_code.txt").read_text()) if (final_logs / "exit_code.txt").exists() else exit_code
    stdout = (final_logs / "stdout.log").read_text(encoding="utf-8", errors="replace")
    match = re.search(r"Validating [^\n]*best\.pt[^\n]*", stdout)
    final_validation = None
    if match:
        result = re.search(r"^\s*all\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$",
                           stdout[match.end():], re.MULTILINE)
        if result:
            final_validation = {"images": int(result[1]), "instances": int(result[2]),
                                "mAP50": float(result[5]), "mAP50-95": float(result[6])}
    return {
        "epochs": target, "peak": peak, "peak_epoch": values.index(peak) + 1,
        "final": values[-1], "last10_mean": mean(values[-10:]),
        "before_mosaic_close_10_mean": mean(values[switch - 10:switch]),
        "after_mosaic_close_10_mean": mean(values[switch:switch + 10]),
        "mosaic_closes_at_epoch": switch + 1, "hours": float(rows[-1]["time"]) / 3600,
        "last10_min": min(values[-10:]), "last10_max": max(values[-10:]),
        "loss_epoch1": {key: float(rows[0][key]) for key in rows[0] if key.startswith(("train/", "val/"))},
        "loss_final": {key: float(rows[-1][key]) for key in rows[-1] if key.startswith(("train/", "val/"))},
        "exit_code": exit_code, "final_exit_code": final_exit, "final_best_validation": final_validation,
        "config": {key: config[key] for key in ("epochs", "imgsz", "batch", "seed", "nbs", "optimizer",
                                                  "lr0", "warmup_epochs", "close_mosaic", "workers")},
    }


def audit_weights(run):
    import torch
    from ultralytics.nn.tasks import torch_safe_load

    files = {name: run / "weights" / f"{name}.pt" for name in ("best", "last")}
    states, metadata = {}, {}
    for name, path in files.items():
        ckpt, _ = torch_safe_load(str(path.resolve(strict=True)))
        model = ckpt.get("ema") or ckpt["model"]
        if model.names != dict(enumerate(CLASSES)):
            raise ValueError(f"Checkpoint classes differ: {path}")
        states[name] = model.state_dict()
        metadata[name] = {"path": str(path), "bytes": path.stat().st_size, "sha256": digest(path),
                          "epoch_metadata": ckpt.get("epoch")}
    if states["best"].keys() != states["last"].keys():
        raise ValueError(f"Checkpoint architectures differ: {run}")
    metadata["different_state_tensors"] = sum(
        not torch.equal(value, states["last"][key]) for key, value in states["best"].items()
    )
    return metadata


def audit():
    result = {}
    for name, run in RUNS.items():
        summary = training_summary(run)
        if summary["epochs"] != 150 or summary["final_exit_code"] != 0 or not summary["final_best_validation"]:
            raise ValueError(f"Training completion not verified: {run}")
        result[name] = {**summary, "weights": audit_weights(run)}
    return result


def save_candidates(path, predictions):
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        json.dump({stem: [[box.category, *box.xywh, box.confidence] for box in rows]
                   for stem, rows in predictions.items()}, stream, separators=(",", ":"), allow_nan=False)


def load_baseline(holdout, stems):
    if digest(B2_REFERENCE) != B2_REFERENCE_SHA:
        raise ValueError("Unexpected B2 reference JSON")
    reference = json.loads(B2_REFERENCE.read_text(encoding="utf-8"))
    if reference["holdout_sha256"] != holdout or reference["replaced_slot"] != "b1024":
        raise ValueError("B2 baseline configuration differs")
    for path, expected in reference["input_sha256"].items():
        if digest(Path(path.replace("\\", "/"))) != expected:
            raise ValueError(f"Historical input hash differs: {path}")
    members = load_members(holdout, stems)
    with gzip.open(B2_CACHE, "rt", encoding="utf-8") as stream:
        b2 = unpack(json.load(stream))
    if b2.keys() != stems:
        raise ValueError("B2 cache image IDs differ from the holdout")
    members["b2_1024"] = b2
    return {name: members[name] for name in BASE_MEMBERS}, reference


def check_stop(stop_file):
    if stop_file is not None and stop_file.is_file():
        print("Scoring stopped between stages.", flush=True)
        raise SystemExit(75)


def complementarity(truth, left, right):
    """Same-class GT coverage by either model; independent matches (not AP or one-to-one recall)."""
    counts = {f"{threshold:.2f}": dict(both=0, left_only=0, right_only=0, neither=0)
              for threshold in (0.50, 0.75, 0.90)}
    for stem, targets in truth.items():
        for gt in targets:
            best = [max((iou(gt.xyxy, box.xyxy) for box in predictions[stem] if box.category == gt.category), default=0)
                    for predictions in (left, right)]
            for threshold, row in counts.items():
                a, b = (value >= float(threshold) for value in best)
                row["both" if a and b else "left_only" if a else "right_only" if b else "neither"] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/Train2000"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="0")
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if not args.audit_only and args.output is None:
        parser.error("--output is required for scoring")
    check_stop(args.stop_file)
    started = perf_counter()
    training = audit()
    if args.audit_only:
        print(json.dumps(training, indent=2))
        return
    images = validation_images(VAL, args.dataset)
    stems = {image.stem: None for image in images}.keys()
    holdout = digest(VAL)
    members, reference = load_baseline(holdout, stems)
    truth, dimensions = read_truth(images)
    target = reference["cases"]["replace_b1024"]
    args.output.mkdir(parents=True)
    write_json(args.output / "training_audit.json", training)
    cases, inference = {}, {}

    def measure(name, predictions, member_names):
        check_stop(args.stop_file)
        result = measure_case(args.output, name, predictions, stems, truth, target["metrics"])
        result["delta_vs_b2_pp"] = result.pop("delta_vs_verified_four_pp")
        result["members"] = list(member_names)
        result["per_class_delta_pp"] = {
            category: 100 * (entry["AP50-95"] - target["competition_score"]["per_class"][category]["AP50-95"])
            for category, entry in result["competition_score"]["per_class"].items()
        }
        result["coverage"] = coverage(truth, check_archive(args.output / f"{name}.zip", stems), dimensions)
        cases[name] = result

    baseline = {stem: submit(rows, 0) for stem, rows in fused_boxes(members, stems).items()}
    measure("baseline_b2", baseline, BASE_MEMBERS)
    if cases["baseline_b2"]["competition_score"] != target["competition_score"]:
        raise ValueError("B2 six-member baseline replay differs from the recorded score")
    for name, model, size in PASSES:
        check_stop(args.stop_file)
        checkpoint = RUNS[model] / "weights/best.pt"
        t = perf_counter()
        members[name] = collect(checkpoint, images, size, args.device, stop_file=args.stop_file)
        elapsed = perf_counter() - t
        path = args.output / f"{name}_candidates.json.gz"
        save_candidates(path, members[name])
        inference[name] = {"checkpoint": str(checkpoint), "sha256": training[model]["weights"]["best"]["sha256"],
                           "imgsz": size, "seconds": elapsed, "candidate_sha256": digest(path)}
        measure(f"single_{name}", {stem: submit(rows, 0) for stem, rows in members[name].items()}, (name,))
    for name, selection in configurations().items():
        if name != "baseline_b2":
            check_stop(args.stop_file)
            boxes = fused_boxes({key: members[key] for key in selection}, stems)
            measure(name, {stem: submit(rows, 0) for stem, rows in boxes.items()}, selection)
    report = {
        "holdout_sha256": holdout, "reference": target["metrics"],
        "input_sha256": {str(path): digest(path) for path in (CACHE, FLIP, REFERENCE, B2_REFERENCE, B2_CACHE)},
        "training": training, "inference": inference,
        "inference_options": {key: value for key, value in INFERENCE.items() if key != "imgsz"},
        "wbf": {"iou": WBF_IOU, "weights": "equal", "cap": 0, "max_submission_boxes": 100},
        "cases": cases,
        "complementarity_raw": {
            f"{left}_vs_{right}": complementarity(truth, members[left], members[right])
            for left, right in (("r0_1024", "r1_1280"), ("b2_1024", "b2long_1024"))
        },
        "elapsed_seconds": perf_counter() - started,
    }
    check_stop(args.stop_file)
    write_json(args.output / "comparison.json", report)


if __name__ == "__main__":
    main()
