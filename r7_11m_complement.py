"""Offline high-IoU complement diagnostic for a YOLO11m F1-slot candidate cache.

Inputs are standard R4B ``channel.json.gz`` candidate exports on the exact H600
image stems. This does not run inference or alter the frozen F1 recipe.
"""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

from e05_competition_eval import Box, CLASSES, IOU_THRESHOLDS, iou, read_labels, score_competition, validation_images, write_json
from postproc_eval import fuse, submit
from e06_inference_eval import INFERENCE
from r4b_collect_candidates import HOLDOUT_HASH, digest, read_predictions, save_candidates
from train_bt import atomic_write

DEFAULT_DATASET = Path("datasets/Train2000")
DEFAULT_VAL = Path(".e02-split/multimodal_val_30.txt")
SLOT = "r0_1024"


def load_rows(path, stems):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        raw = json.load(stream)
    if set(raw) != set(stems):
        raise ValueError(f"{path}: candidate stems do not match H600")
    return {stem: [
        # R4B cache rows: class, normalized xywh, confidence.
        Box(int(row[0]), tuple(row[1:5]), float(row[5]))
        for row in rows
    ] for stem, rows in raw.items()}


def recall_by_iou(truth, pred):
    counts = {f"{t:.2f}": [0, 0] for t in IOU_THRESHOLDS}
    for stem, labels in truth.items():
        boxes = pred[stem]
        for gt in labels:
            matching = [iou(gt.xyxy, b.xyxy) for b in boxes if b.category == gt.category]
            best = max(matching, default=0.0)
            for threshold, pair in zip(IOU_THRESHOLDS, counts.values()):
                pair[1] += 1
                pair[0] += int(best >= threshold)
    return {key: float(hit / total) if total else 0.0 for key, (hit, total) in counts.items()}


def pool_complement(truth, anchor, candidate):
    pairs = []
    for stem, labels in truth.items():
        for gt in labels:
            pairs.append(tuple(
                max((iou(gt.xyxy, box.xyxy) for box in rows[stem] if box.category == gt.category), default=0.0)
                for rows in (anchor, candidate)
            ))
    out = {}
    for threshold in IOU_THRESHOLDS:
        newly = sum(int(a < threshold <= b) for a, b in pairs)
        lost = sum(int(b < threshold <= a) for a, b in pairs)
        covered = sum(int(max(a, b) >= threshold) for a, b in pairs)
        out[f"{threshold:.2f}"] = {"newly_covered_gt": newly, "lost_gt": lost, "gt_count": len(pairs),
                                    "complement_fraction": newly / len(pairs) if pairs else 0,
                                    "union_recall": covered / len(pairs) if pairs else 0}
    return out


def f1_holdout(dataset, val_list):
    from r5a_f1_replacement import frozen_state, historical_inputs

    if digest(val_list) != HOLDOUT_HASH:
        raise ValueError("The historical H600 manifest has changed")
    _, channels, weights, report = frozen_state()
    images = validation_images(val_list, dataset)
    stems = [p.stem for p in images]
    members, _ = historical_inputs(images, channels, report)
    return stems, channels, weights, members


def run(candidate_path, candidate_report, dataset, val_list, output):
    if output.is_file():
        try:
            json.loads(output.read_bytes())
        except (ValueError, UnicodeError):
            invalid = output.with_name(f"{output.name}.{uuid4().hex}.incomplete")
            output.replace(invalid)
            print(f"Quarantined incomplete scoring output: {invalid}", flush=True)
    stems, channels, weights, members = f1_holdout(dataset, val_list)
    identity = json.loads(candidate_report.read_bytes())
    expected_stems_hash = sha256("".join(f"{stem}\n" for stem in stems).encode()).hexdigest()
    protocol = identity.get("protocol")
    if protocol == "r7-rtdetr-candidates-v1":
        compatible = (identity.get("scope") == "holdout" and identity.get("preview") is False
                      and identity.get("image_stems") == stems and identity.get("images") == len(stems))
    elif protocol in {"r7-11m-candidates-v1", "r7-external-candidates-v1"}:
        compatible = identity.get("image_stems_sha256") == expected_stems_hash and identity.get("image_stems") == len(stems)
    else:
        raise ValueError("Candidate report protocol is missing or unsupported")
    if (not compatible or identity.get("candidate_sha256") != digest(candidate_path)
            or identity.get("classes") != list(CLASSES)):
        raise ValueError("Candidate provenance does not match H600 inputs")
    model = load_rows(candidate_path, stems)
    truth = {s: read_labels(dataset / "labels" / f"{s}.txt")[0] for s in stems}
    anchor = members[SLOT]
    # Complement is measured against the union of every frozen F1 candidate member.
    union = {stem: [box for member in members.values() for box in member[stem]] for stem in stems}
    model_name = identity.get("candidate_name", "rtdetr_l_640" if protocol == "r7-rtdetr-candidates-v1" else candidate_path.stem)
    cases = {}
    for label, replacement in (("F1", anchor), (f"F1-replace-{model_name}", model)):
        rows = {}
        for stem in stems:
            per_model = [replacement if name == SLOT else members[name] for name in channels]
            rows[stem] = submit(fuse([part[stem] for part in per_model], .75, weights), 0)
        cases[label] = rows
    result = {
        "protocol": "r7-11m-complement-v1", "scope": "H600", "model_cache": model_name,
        "replacement_slot": SLOT, "fusion_iou": .75, "f1_weights": weights,
        "candidate_pool_recall_by_iou": {"F1_union": recall_by_iou(truth, union), model_name: recall_by_iou(truth, model)},
        "candidate_pool_complement_vs_F1_union": pool_complement(truth, union, model),
        "post_fusion_top100_changed_coverage": pool_complement(truth, cases["F1"], cases[f"F1-replace-{model_name}"]),
        "post_fusion_top100_recall_by_iou": {name: recall_by_iou(truth, rows) for name, rows in cases.items()},
        "post_fusion_top100_competition_score": {name: score_competition(truth, rows) for name, rows in cases.items()},
        "top100_candidate_counts": {name: {"mean": sum(map(len, rows.values())) / len(rows),
            "images_at_100": sum(len(v) == 100 for v in rows.values())} for name, rows in cases.items()},
        "candidate_provenance": identity,
        "interpretation": "Replacement is the preregistered equal-cost r0_1024 slot (weight 1); recall is GT coverage, not official mAP.",
    }
    def numpy_scalar(value):
        import numpy as np

        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Unsupported score value: {type(value).__name__}")

    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False, default=numpy_scalar) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(output, payload.encode("utf-8"))


def collect(checkpoint, dataset, val_list, cache_dir, device):
    """One RGB forward pass per H600 image; writes the standard R4B row format."""
    images = validation_images(val_list, dataset)
    if digest(val_list) != HOLDOUT_HASH:
        raise ValueError("The historical H600 manifest has changed")
    cache = cache_dir / "yolo11m_1024.json.gz"
    report = cache_dir / "yolo11m_1024.json"
    manifest = {
        "protocol": "r7-11m-candidates-v1", "checkpoint": str(checkpoint), "checkpoint_sha256": digest(checkpoint),
        "candidate_name": "yolo11m_1024", "collector_sha256": digest(Path(__file__)),
        "image_stems_sha256": sha256("".join(f"{p.stem}\n" for p in images).encode()).hexdigest(),
        "image_stems": 600, "classes": list(CLASSES), "inference_options": {**INFERENCE, "imgsz": 1024},
    }
    if report.is_file():
        existing = json.loads(report.read_bytes())
        if any(existing.get(key) != value for key, value in manifest.items()) or digest(cache) != existing["candidate_sha256"]:
            raise ValueError(f"Existing YOLO11m cache differs from the requested diagnostic: {report}")
        print(f"Verified and reused {cache}", flush=True)
        return
    from ultralytics import YOLO
    model = YOLO(str(checkpoint))
    if model.names != dict(enumerate(CLASSES)) or model.model.model[0].conv.in_channels != 3:
        raise ValueError("Unexpected YOLO11m class order or input channels")
    rows = {}
    for index, image in enumerate(images, 1):
        result = model.predict(str(image), device=device, save=False, verbose=False,
                               **{**INFERENCE, "imgsz": 1024})[0]
        if Path(result.path).stem != image.stem:
            raise ValueError(f"YOLO11m returned a mismatched result for {image}")
        rows[image.stem] = read_predictions(result)
        if index % 100 == 0:
            print(f"YOLO11m: {index}/600", flush=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    staged = cache.with_suffix(".tmp")
    save_candidates(staged, rows)
    staged.replace(cache)
    manifest["candidate_sha256"] = digest(cache)
    atomic_write(report, (json.dumps(manifest, indent=2) + "\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("runs/val/mmd-r7-11m/candidates"))
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--val-list", type=Path, default=DEFAULT_VAL)
    parser.add_argument("--channel", default="yolo11m_1024")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--candidate-cache", type=Path)
    parser.add_argument("--candidate-report", type=Path)
    parser.add_argument("--collect-checkpoint", type=Path)
    parser.add_argument("--check-f1", action="store_true")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    if args.check_f1:
        stems, channels, _, _ = f1_holdout(args.dataset, args.val_list)
        print(f"Verified {len(channels)} frozen F1 routes on {len(stems)} H600 images", flush=True)
    elif args.collect_checkpoint:
        collect(args.collect_checkpoint, args.dataset, args.val_list, args.cache_dir, args.device)
    else:
        cache = args.candidate_cache or (args.cache_dir / f"{args.channel}.json.gz")
        report_path = args.candidate_report or cache.with_suffix("").with_suffix(".json")
        if args.output is None:
            parser.error("--output is required for diagnostic scoring")
        run(cache, report_path, args.dataset, args.val_list, args.output)


if __name__ == "__main__":
    main()
