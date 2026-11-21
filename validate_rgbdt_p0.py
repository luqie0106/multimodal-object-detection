"""Run P0-1 on the existing RGBDT checkpoint and its saved holdout."""

import csv
import ctypes
import hashlib
import json
import logging
import os
import sys
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from ultralytics.data.build import build_dataloader, build_yolo_dataset
from ultralytics.data.dataset import YOLO3ModalDataset, save_dataset_cache_file
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.models.yolo.detect.val import plot_images
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils import LOGGER, YAML
from ultralytics.utils.metrics import smooth
from ultralytics.utils.torch_utils import init_seeds, select_device


RUN = "rgbdt-50epoch-w4-20261120-141814-406454Z"
THRESHOLDS = (0.001, 0.01, 0.05, 0.10, 0.25)
METRICS = ("precision", "recall", "map50", "map50_95")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else digest(stream)


def digest(stream):
    result = hashlib.sha256()
    for chunk in iter(partial(stream.read, 1024 * 1024), b""):
        result.update(chunk)
    return result.hexdigest()


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def listed_images(path, name):
    require(path.is_absolute() and path.name == name, f"Unexpected split list: {path}")
    paths = [Path(line).resolve(strict=True) for line in path.read_text(encoding="utf-8").splitlines() if line]
    require(paths and len(paths) == len(set(paths)), f"Empty or duplicate split: {path}")
    require(all(p.is_file() and "visible" in p.parts for p in paths), f"Invalid image list: {path}")
    return set(paths)


def validate_modal_inputs(paths):
    for visible in paths:
        parts = list(visible.parts)
        i = max(i for i, part in enumerate(parts[:-1]) if part == "visible")
        for modality in ("infrared", "depth"):
            paired = Path(*parts[:i], modality, *parts[i + 1:])
            require(paired.is_file(), f"Missing aligned modality: {paired}")
        cache = visible.with_suffix(".npy")
        if cache.exists():
            image = np.load(cache, mmap_mode="r", allow_pickle=False)
            require(image.ndim == 3 and image.shape[2] == 7 and image.dtype == np.uint8,
                    f"Invalid existing image cache: {cache}")


def forbid_image_repair(*args, **kwargs):
    raise RuntimeError("P0-1 cannot repair or rewrite source images.")


class FailOnNMSTimeout(logging.Handler):
    def emit(self, record):
        if "NMS time limit" in record.getMessage():
            raise RuntimeError(record.getMessage())


class P0Validator(DetectionValidator):
    """Share model forwards and use the stock validator for every NMS/matching pass."""

    def __init__(self, *args, sweep, **kwargs):
        super().__init__(*args, **kwargs)
        self.sweep = sweep
        self.counts = []
        self.seconds = [0.0] * len(sweep)
        self.raw = None

    def init_metrics(self, model):
        super().init_metrics(model)
        for validator in self.sweep:
            validator.data = self.data
            validator.device = self.device
            validator.init_metrics(model)

    def postprocess(self, preds):
        self.raw = preds[0].clone()  # Stock NMS changes box coordinates in place.
        return super().postprocess(preds)

    def update_metrics(self, preds, batch):
        self.counts.extend(len(pred["conf"]) for pred in preds)
        super().update_metrics(preds, batch)
        for i, (validator, counts) in enumerate(self.sweep_runs):
            started = perf_counter()
            candidates = validator.postprocess(self.raw.clone())
            counts.extend(len(pred["conf"]) for pred in candidates)
            validator.update_metrics(candidates, batch)
            torch.cuda.synchronize(self.device)
            self.seconds[i] += perf_counter() - started
        self.raw = None
        if self.batch_i % 5 == 0 or self.batch_i + 1 == len(self.dataloader):
            print(f"progress_utc={utc_now()} pid={os.getpid()} images={self.seen}", flush=True)

    @property
    def sweep_runs(self):
        return zip(self.sweep, self.sweep_counts)

    def get_stats(self):
        # Capture exact counts before the stock validator releases image-level stats.
        self.sweep_operating_points = []
        for validator in self.sweep:
            stats = validator.metrics.stats
            tp = np.concatenate(stats["tp"])[:, 0]
            pred_cls = np.concatenate(stats["pred_cls"]).astype(int)
            targets = np.concatenate(stats["target_cls"]).astype(int)
            n = self.nc
            hits = np.bincount(pred_cls[tp], minlength=n)
            preds = np.bincount(pred_cls, minlength=n)
            labels = np.bincount(targets, minlength=n)
            self.sweep_operating_points.append((hits, preds, labels))
        return super().get_stats()


def summarize(metrics):
    return dict(zip(METRICS, map(float, metrics.mean_results())), map75=float(metrics.box.map75))


def max_f1_conf(box):
    return float(box.px[smooth(box.f1_curve.mean(axis=0), 0.1).argmax()])


def main(out):
    require(out.is_dir() and not (out / "overall.json").exists(), f"Invalid output directory: {out}")
    keep_awake = ctypes.windll.kernel32.SetThreadExecutionState
    require(keep_awake(0x80000001), "Windows rejected the task-local no-sleep request.")
    try:
        run_validation(out)
    finally:
        keep_awake(0x80000000)


def run_validation(out):
    print(f"started_utc={utc_now()} pid={os.getpid()} python={sys.executable}", flush=True)
    root = Path.cwd()
    run = root / "runs" / "rgbdt" / RUN
    weights = run / "weights" / "best.pt"
    args_path = run / "args.yaml"
    results_path = run / "results.csv"
    settings = YAML.load(args_path)
    yaml_path = Path(settings["data"])
    require(yaml_path.resolve() == root / "ultralytics/cfg/datasets/splits/multimodal_70_30.yaml",
            f"Baseline configured a different holdout: {yaml_path}")
    data = YAML.load(yaml_path)
    train_list, val_list = (Path(data[key]) for key in ("train", "val"))
    train = listed_images(train_list, "multimodal_train_70.txt")
    val = listed_images(val_list, "multimodal_val_30.txt")
    require(not train & val, "Train and validation contain overlapping image paths.")
    require(len(train) == round(0.7 * (len(train) + len(val))), "Lists do not match the original split ratio.")
    run_start = datetime.strptime(RUN.split("w4-")[1], "%Y%m%d-%H%M%S-%fZ").replace(tzinfo=timezone.utc).timestamp()
    for path in (yaml_path, train_list, val_list):
        require(abs(path.stat().st_mtime - run_start) < 5, f"Split timestamp differs from run start: {path}")
    protected = (weights, weights.with_name("last.pt"), args_path, results_path, yaml_path, train_list, val_list)
    signatures = {str(path): sha256(path) for path in protected}
    require(weights.is_file() and signatures[str(weights)] ==
            "3c49702d5f1b17f4e6a73346da38831839375b840e4c0aa63d16c0bbc7394ca3",
            "best.pt digest does not match the preflight checkpoint.")
    require(settings["imgsz"] == 1024 and settings["split"] == "val" and data["channels"] == 7,
            "Unexpected image size, split, or number of input channels.")
    validate_modal_inputs(val)

    init_seeds(settings["seed"], deterministic=settings["deterministic"])
    device = select_device(settings["device"])
    require(device.type == "cuda", "Expected the baseline CUDA device.")
    model, checkpoint = load_checkpoint(weights, device=device, fuse=False)
    require(Path(model.args["data"]).resolve() == yaml_path.resolve(), "Checkpoint references a different split.")
    require(model.names == data["names"] and model.yaml["ch"] == 7 and not model.end2end,
            "Checkpoint class mapping, channels, or detection head does not match.")
    with results_path.open(encoding="utf-8", newline="") as stream:
        original = list(csv.DictReader(stream))[-1]
    require(int(original["epoch"]) == settings["epochs"] == 50, "Unexpected original epoch.")

    detailed = out / "detailed"
    sweep_dir = out / "sweep"
    common = settings | {"model": str(weights), "mode": "val"}
    sweep = [
        DetectionValidator(save_dir=sweep_dir, args=common | {"plots": False, "max_det": 100, "conf": conf})
        for conf in THRESHOLDS
    ]
    validator = P0Validator(save_dir=detailed, args=common | {"plots": True}, sweep=sweep)
    # The training loss expects namespace attributes; load_checkpoint restores a dict.
    model.args = SimpleNamespace(**settings)
    validator.sweep_counts = [[] for _ in sweep]
    val_batch = settings["batch"] * 2
    stride = max(int(model.stride.max()), 32)
    expected_cache = out / "val_labels.cache"

    def save_experiment_cache(prefix, path, labels, version):
        save_dataset_cache_file(prefix, expected_cache, labels, version)

    # The stock verifier may repair truncated JPEGs and rebuild the shared label cache.
    # Keep label-cache writes in this run and reject any image repair.
    with patch("ultralytics.data.dataset.save_dataset_cache_file", save_experiment_cache), \
            patch.object(Image.Image, "save", forbid_image_repair):
        dataset = build_yolo_dataset(
            validator.args, data["val"], val_batch, data, mode="val", rect=True, stride=stride,
        )
    require(isinstance(dataset, YOLO3ModalDataset), "The holdout did not select the RGBDT loader.")
    require(len(dataset) == len(val) and {Path(p).resolve() for p in dataset.im_files} == val,
            "The validator dropped or replaced images from the holdout.")
    labels = np.concatenate([label["cls"].ravel() for label in dataset.labels])
    histogram = np.bincount(labels.astype(int), minlength=len(model.names))
    require(len(labels) and np.array_equal(labels, labels.astype(int)) and len(histogram) == len(model.names),
            "Invalid validation class histogram.")
    print(f"preflight_utc={utc_now()} train={len(train)} val={len(val)} overlap=0 "
          f"labels={dict(zip(model.names.values(), map(int, histogram)))}", flush=True)
    (out / "inputs.json").write_text(json.dumps({
        "train_images": len(train), "val_images": len(val), "overlap": 0,
        "class_instances": dict(zip(model.names.values(), map(int, histogram))),
        "sha256": signatures, "checkpoint_epoch_field": checkpoint["epoch"],
        "checkpoint_model": type(model).__name__, "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(device),
    }, indent=2), encoding="utf-8")

    validator.dataloader = build_dataloader(dataset, val_batch, settings["workers"] * 2, shuffle=False, rank=-1)
    trainer_context = SimpleNamespace(
        device=device, data=data, amp=settings["amp"], ema=SimpleNamespace(ema=model),
        model=model, args=validator.args, loss_items=torch.zeros(3, device=device),
        stopper=SimpleNamespace(possible_stop=False), epoch=49, epochs=settings["epochs"], world_size=1,
        label_loss_items=lambda losses, prefix: dict(zip(
            (f"{prefix}/box_loss", f"{prefix}/cls_loss", f"{prefix}/dfl_loss"), losses.tolist(),
        )),
    )
    timeout_handler = FailOnNMSTimeout()
    LOGGER.addHandler(timeout_handler)
    started = perf_counter()
    try:
        with patch("ultralytics.models.yolo.detect.val.plot_images", partial(plot_images, threaded=False)):
            rounded = validator(trainer=trainer_context)
    finally:
        LOGGER.removeHandler(timeout_handler)
    wall = perf_counter() - started
    require(validator.seen == len(val) and np.array_equal(validator.metrics.nt_per_class, histogram),
            "Validation totals do not match preflight.")
    require(all(sha256(path) == signatures[str(path)] for path in protected),
            "Original baseline inputs changed during validation.")

    detailed_metrics = summarize(validator.metrics)
    detailed_metrics.update(images=validator.seen, instances=int(histogram.sum()),
                            prediction_boxes=sum(validator.counts), max_f1_conf=max_f1_conf(validator.metrics.box))
    class_rows = []
    box = validator.metrics.box
    ap_rows = {c: i for i, c in enumerate(box.ap_class_index)}
    for c, name in model.names.items():
        row = {"class_id": c, "class": name, "instances": int(histogram[c]),
               "images": int(validator.metrics.nt_per_image[c])}
        row.update(dict.fromkeys((*METRICS, "map75")))
        if c in ap_rows:
            i = ap_rows[c]
            row.update(dict(zip(METRICS, map(float, box.class_result(i)))), map75=float(box.all_ap[i, 5]))
        class_rows.append(row)
    write_csv(detailed / "per_class.csv", class_rows)
    names = [*model.names.values(), "background"]
    write_csv(detailed / "confusion_counts.csv", [
        {"predicted / true": name, **dict(zip(names, row.astype(int)))}
        for name, row in zip(names, validator.confusion_matrix.matrix)
    ])

    sweep_rows, operating_rows = [], []
    for i, (check, counts) in enumerate(validator.sweep_runs):
        require(check.seen == len(val) and len(counts) == len(val), "Incomplete sweep prediction counts.")
        check.get_stats()
        hits, preds, labels = validator.sweep_operating_points[i]
        require(np.array_equal(labels, histogram) and sum(counts) == preds.sum(), "Sweep totals disagree.")
        precision = np.divide(hits, preds, out=np.zeros_like(hits, dtype=float), where=preds > 0)
        recall = hits / np.maximum(labels, 1)
        sweep_rows.append({
            "conf": check.args.conf, **summarize(check.metrics), "max_f1_conf": max_f1_conf(check.metrics.box),
            "precision_at_cutoff_macro": precision[labels > 0].mean(),
            "recall_at_cutoff_macro": recall[labels > 0].mean(),
            "prediction_boxes": sum(counts), "boxes_per_image": np.mean(counts),
            "images_at_cap": counts.count(check.args.max_det), "images_without_predictions": counts.count(0),
            "nms_and_matching_s": validator.seconds[i],
        })
        operating_rows.extend(
            {"conf": check.args.conf, "class": name, "instances": labels[c], "predictions": preds[c],
             "tp50": hits[c], "precision_at_cutoff": precision[c], "recall_at_cutoff": recall[c]}
            for c, name in model.names.items() if labels[c]
        )
    write_csv(sweep_dir / "thresholds.csv", sweep_rows)
    write_csv(sweep_dir / "per_class_operating_points.csv", operating_rows)
    original_metrics = dict(zip(METRICS, [float(original[key]) for key in validator.metrics.keys]))
    for filename in ("BoxPR_curve.png", "confusion_matrix.png", "confusion_matrix_normalized.png"):
        require((detailed / filename).stat().st_size > 0, f"Missing or empty plot: {filename}")
    (out / "overall.json").write_text(json.dumps({
        "training_csv_epoch50": original_metrics, "detailed": detailed_metrics,
        "delta": {key: detailed_metrics[key] - original_metrics[key] for key in METRICS},
        "rounded_training_validator": rounded, "shared_validation_wall_s": wall,
        "detailed_ms_per_image": validator.speed, "finished_utc": utc_now(),
        "parameters": {"batch": val_batch, "workers_requested": settings["workers"] * 2, "rect": True,
                       "imgsz": settings["imgsz"], "half": validator.args.half, "iou": settings["iou"],
                       "baseline_conf": validator.args.conf, "baseline_max_det": settings["max_det"],
                       "sweep_max_det": 100, "multi_label": True, "agnostic_nms": settings["agnostic_nms"]},
    }, indent=2), encoding="utf-8")
    print(f"finished_utc={utc_now()} shared_validation_wall_s={wall:.3f}", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
