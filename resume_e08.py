"""Manually resume a failed E08 run into a new output directory."""

import argparse
import csv
import re
from functools import partial
from pathlib import Path, PureWindowsPath
from shutil import copy2

import torch
from ultralytics import YOLO
from ultralytics.engine import trainer
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.nn.tasks import torch_safe_load, yaml_model_load
from ultralytics.utils import YAML

from train_yolo_3modal import (
    EXPERIMENTS, MODEL_CONFIG, TRAIN_PROJECT, check_e08_batch, check_e08_start,
    check_e08_validation, finish_e08_epoch, fixed_baseline_split,
)


RUN_ID = EXPERIMENTS["e08"][0]


def check_data(path):
    baseline = fixed_baseline_split(TRAIN_PROJECT / EXPERIMENTS["e04"][0] / "launch" / "split")
    original = YAML.load(baseline)
    current = YAML.load(path)
    root = TRAIN_PROJECT.parent.parent
    if (Path(current["path"]).resolve() != root or current["channels"] != original["channels"]
            or current["names"] != original["names"] or "test" in current):
        raise ValueError("E08 data configuration differs from the original holdout")
    original_visible = PureWindowsPath(original["train"]).parents[4] / "datasets/Train2000/visible"
    visible = root / "datasets" / "Train2000" / "visible"
    for split in ("train", "val"):
        filename = PureWindowsPath(original[split]).name
        manifest = path.parent / filename
        expected = [
            (visible / PureWindowsPath(line).relative_to(original_visible).as_posix()).resolve()
            for line in (baseline.parent / filename).read_text(encoding="utf-8").splitlines()
        ]
        actual = [Path(line).resolve() for line in manifest.read_text(encoding="utf-8").splitlines()]
        if Path(current[split]).resolve() != manifest or actual != expected:
            raise ValueError(f"E08 {split} manifest differs from the original holdout")


def read_resume_model(source):
    last = source / "weights" / "last.pt"
    last.resolve(strict=True)
    model = YOLO(str(last))
    ckpt = model.ckpt
    args = ckpt["train_args"]
    epoch = ckpt["epoch"]
    optimizer = ckpt.get("optimizer")
    if (not isinstance(epoch, int) or not 0 <= epoch < 99 or not optimizer or not optimizer["state"]
            or not ckpt.get("ema") or not ckpt.get("updates") or not ckpt.get("scaler")):
        raise ValueError("last.pt does not contain a resumable E08 epoch; use a valid training checkpoint")
    expected = dict(epochs=100, imgsz=1280, batch=8, nbs=16, workers=4, seed=0,
                    deterministic=True, amp=True, pretrained=False, optimizer="auto",
                    close_mosaic=10, time=None, augmentations=None, save=True, val=True)
    if (Path(args["save_dir"]).resolve() != source or args["name"] != source.name
            or any(args.get(key) != value for key, value in expected.items())):
        raise ValueError("last.pt does not match the E08 training configuration")
    cfg = yaml_model_load(MODEL_CONFIG)
    if any(model.model.yaml.get(key) != cfg[key] for key in ("backbone", "head", "scales", "nc", "scale")):
        raise ValueError("last.pt model architecture does not match E08")
    data = TRAIN_PROJECT / RUN_ID / "data" / "multimodal_70_30.yaml"
    if not data.is_file() or Path(args["data"]).resolve() != data:
        raise ValueError("Original E08 training data YAML missing or mismatched")
    check_data(data)

    best = source / "weights" / "best.pt"
    best_ckpt, _ = torch_safe_load(best)
    if (not best_ckpt.get("ema") or not 0 <= best_ckpt["epoch"] <= epoch
            or best_ckpt["best_fitness"] != ckpt["best_fitness"]):
        raise ValueError("Source best.pt does not match last.pt's best fitness; preserve the run for review")
    with (source / "results.csv").open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file, skipinitialspace=True)
        fields = reader.fieldnames
        rows = [row for row in reader if int(row["epoch"]) <= epoch + 1]
    if [int(row["epoch"]) for row in rows] != list(range(1, epoch + 2)):
        raise ValueError("Source results.csv does not contain the completed checkpoint epochs")
    return model, best, fields, rows


def prepare_resume(state):
    check_e08_start(state)
    # The infinite loader starts its workers before resume applies the late mosaic change.
    if state.start_epoch > state.epochs - state.args.close_mosaic:
        state.train_loader.reset()


def disable_oom_retry(state):
    if state.epoch == state.start_epoch:
        state._oom_retries = 3


def main(source_id, attempt):
    source_attempt = re.fullmatch(rf"{re.escape(RUN_ID)}(?:-resume([1-9][0-9]*))?", source_id)
    if not source_attempt or attempt != int(source_attempt[1] or 0) + 1:
        raise ValueError("Choose the formal E08 run or a resume run and its next attempt number")
    source = (TRAIN_PROJECT / source_id).resolve(strict=True)
    destination = TRAIN_PROJECT / f"{RUN_ID}-resume{attempt}"
    if source != TRAIN_PROJECT / source_id or destination.resolve(strict=True) != destination:
        raise ValueError("E08 recovery paths must be local run directories")
    model, best, fields, rows = read_resume_model(source)

    class IsolatedResumeTrainer(DetectionTrainer):
        def check_resume(self, overrides):
            super().check_resume(overrides)
            self.args.save_dir = str(destination)

    (destination / "weights").mkdir()
    copy2(best, destination / "weights" / "best.pt")
    with (destination / "results.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    model.add_callback("on_pretrain_routine_end", prepare_resume)
    model.add_callback("on_train_epoch_start", disable_oom_retry)
    model.add_callback("on_train_batch_end", check_e08_batch)
    model.add_callback("on_val_batch_end", check_e08_validation)
    model.add_callback("on_fit_epoch_end", partial(finish_e08_epoch, smoke=False))
    check_amp = trainer.check_amp
    trainer.check_amp = lambda model: True  # Same seven-channel AMP precheck as E08.
    try:
        model.train(resume=True, trainer=IsolatedResumeTrainer)
    except torch.cuda.OutOfMemoryError:
        print(
            f"E08 OOM peak_allocated={torch.cuda.max_memory_allocated() / 2**20:.1f} MiB, "
            f"peak_reserved={torch.cuda.max_memory_reserved() / 2**20:.1f} MiB", flush=True,
        )
        raise
    finally:
        trainer.check_amp = check_amp


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True)
    parser.add_argument("--attempt", required=True, type=int)
    options = parser.parse_args()
    main(options.source_run, options.attempt)
