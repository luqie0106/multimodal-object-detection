"""Post-train a frozen F1 RGB member under matched control and quality-aware recipes."""

import argparse
from functools import partial
import hashlib
import json
from math import isfinite
from pathlib import Path, PureWindowsPath
import re
import shutil
from tempfile import TemporaryDirectory

from e05_competition_eval import CLASSES
from multimodal_config import DEVICE, ROOT, TRAIN_PROJECT
from r5a_train import digest, read_split
from train_bt import (
    SPLIT_HASHES,
    check_loss,
    disable_oom_retry,
    finish_fit_smoke,
    prepare_data,
    read_lines,
    report_epoch,
    require_full_schedule,
    verify_split,
)


CONFIG = ROOT / "mmd_r6_experiments.json"
FROZEN_F1 = ROOT / "mmd_r4b_frozen.json"
LEGACY_SPLIT = ROOT / ".e02-split"


def select_partitions(splits, legacy_train):
    def stems(lines):
        return {PureWindowsPath(line).stem.casefold() for line in lines}

    allowed = stems(legacy_train)
    partitions = {phase: [line for line in splits[phase] if PureWindowsPath(line).stem.casefold() in allowed]
                  for phase in ("fit", "select")}
    if not all(partitions.values()):
        raise ValueError("The legacy training intersection must have both Fit and Select images")
    return partitions, len(stems(splits["evaluate"]) & allowed)


def blend_assigned_scores(pred_boxes, target_boxes, target_scores, foreground, blend):
    """Blend detached plain IoU into supported TAL positives in the existing class channel."""
    import torch
    from ultralytics.utils.metrics import bbox_iou

    with torch.no_grad():
        foreground = foreground.bool()
        positives = target_scores[foreground]
        iou = bbox_iou(pred_boxes[foreground].float(), target_boxes[foreground].float(), xywh=False)
        adjusted = target_scores.clone()
        adjusted[foreground] = torch.where(positives > 0, positives.lerp(iou.to(positives.dtype), blend), positives)
        return adjusted


def quality_criterion(model, blend):
    """Intercept only the classification labels in the standard one-to-many criterion."""
    criterion = model.init_criterion()
    original_bce = criterion.bce
    quality_targets = None

    def capture_assignment(_assigner, inputs, outputs):
        nonlocal quality_targets
        _, target_boxes, target_scores, foreground, _ = outputs
        quality_targets = blend_assigned_scores(inputs[1], target_boxes, target_scores, foreground, blend)

    def quality_bce(logits, target_scores):
        nonlocal quality_targets
        targets, quality_targets = quality_targets, None
        return original_bce(logits, targets.to(target_scores.dtype))

    criterion.assigner.register_forward_hook(capture_assignment)
    criterion.bce = quality_bce
    return criterion


def setup_data(run_dir, dataset, partitions):
    paths = {}
    for phase, rows in partitions.items():
        path = run_dir / f"{phase}-source.txt"
        path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        paths[phase] = path
    return prepare_data(run_dir, dataset, LEGACY_SPLIT, "rgb", train_list=paths["fit"], val_list=paths["select"])


def write_record(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    raw = CONFIG.read_bytes()
    config = json.loads(raw)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=config["experiments"])
    parser.add_argument("--source", choices=config["sources"], default="r1")
    parser.add_argument("--dataset", type=Path, default=ROOT / "datasets/Train2000")
    parser.add_argument("--manifest", type=Path, default=ROOT / "runs/val/mmd-r5a-split.json")
    parser.add_argument("--name", required=True)
    parser.add_argument("--stop-file", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--smoke-fit-epochs", type=int)
    args = parser.parse_args()
    recipe = config["training"]
    if not re.fullmatch(r"mmd-r6-[a-zA-Z0-9-]+", args.name):
        parser.error("--name must be a new single mmd-r6-* run-directory slug")
    smoke_epochs = args.smoke_fit_epochs
    if smoke_epochs is not None and not 1 <= smoke_epochs < recipe["epochs"]:
        parser.error("Smoke must cover at least one full Fit epoch and stop before the formal end")

    verify_split(LEGACY_SPLIT)
    splits, split_hash = read_split(args.manifest)
    partitions, historical_overlap = select_partitions(splits, read_lines(LEGACY_SPLIT / "multimodal_train_70.txt"))
    dataset = args.dataset.resolve(strict=True)
    if dataset.name.casefold() != "train2000":
        raise ValueError("R6 data must come from Train2000")
    source = json.loads(FROZEN_F1.read_bytes())["models"][args.source]
    weights = ROOT / source["checkpoint"]
    if digest(weights) != source["sha256"]:
        raise ValueError(f"Checkpoint SHA256 differs from frozen F1: {weights}")

    import torch
    from ultralytics import YOLO

    yolo = YOLO(str(weights))
    model = yolo.model
    if (model.model[0].conv.in_channels != 3 or model.names != dict(enumerate(CLASSES))
            or model.end2end or [int(value) for value in model.stride] != [8, 16, 32]):
        raise ValueError("Expected the frozen RGB 12-class YOLO11s one-to-many detector")

    blend = config["experiments"][args.experiment]["quality_blend"]
    training = {**recipe, "imgsz": source["training_imgsz"]}
    record = {
        "experiment": args.experiment,
        "source": args.source,
        "checkpoint": source["checkpoint"],
        "checkpoint_sha256": source["sha256"],
        "config_sha256": hashlib.sha256(raw).hexdigest(),
        "split_sha256": split_hash,
        "legacy_train_sha256": SPLIT_HASHES["multimodal_train_70.txt"],
        "protected_holdout_sha256": SPLIT_HASHES["multimodal_val_30.txt"],
        "fit_images": len(partitions["fit"]),
        "select_images": len(partitions["select"]),
        "e_images_in_legacy_train": historical_overlap,
        "quality_blend": blend,
        "training": training,
    }
    if args.preflight:
        with TemporaryDirectory() as path:
            setup_data(Path(path), dataset, partitions)
        print(json.dumps(record, indent=2))
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    from ultralytics.engine import trainer
    from ultralytics.models.yolo.detect import DetectionTrainer

    run_dir = TRAIN_PROJECT / args.name
    run_dir.mkdir(parents=True)
    data = setup_data(run_dir, dataset, partitions)
    write_record(run_dir / "r6_provenance.json", record)
    milestones = config["checkpoints_at_epochs"]

    class R6Trainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            return weights  # Warm-start exact detector weights, with a new optimizer and schedule.

        def save_model(self):
            super().save_model()
            epoch = self.epoch + 1
            if epoch in milestones:
                target = self.wdir / f"epoch{epoch}.pt"
                temporary = target.with_suffix(".pt.tmp")
                shutil.copyfile(self.last, temporary)
                temporary.replace(target)

    def setup_criterion(state):
        # The EMA validator uses the same stock metric and validation criterion in both groups.
        state.model.criterion = quality_criterion(state.model, blend) if blend else state.model.init_criterion()
        state.ema.ema.criterion = state.ema.ema.init_criterion()
        for detector in (state.model, state.ema.ema):
            detector.criterion.assigner.allow_cpu_fallback = False

    def begin_epoch(state):
        disable_oom_retry(state)
        torch.cuda.reset_peak_memory_stats(state.device)

    def finish_epoch(state):
        if not state.validator.training:
            return  # Final best.pt validation is separate from the epoch series.
        if not all(map(isfinite, state.metrics.values())):
            raise FloatingPointError(f"Non-finite Select metrics at epoch {state.epoch + 1}")
        row = {
            "epoch": state.epoch + 1,
            "seconds": state.epoch_time,
            "peak_allocated_mib": torch.cuda.max_memory_allocated(state.device) / 2 ** 20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved(state.device) / 2 ** 20,
            "learning_rates": state.lr,
            "metrics": state.metrics,
        }
        with (run_dir / "r6_epochs.jsonl").open("a", encoding="utf-8") as output:
            output.write(json.dumps(row, allow_nan=False) + "\n")
        report_epoch(state)

    def check_stop(_state):
        if args.stop_file.is_file():
            print("R6 stopped at a work boundary. Completed checkpoints are retained.", flush=True)
            raise SystemExit(75)

    yolo.add_callback("on_pretrain_routine_end", setup_criterion)
    yolo.add_callback("on_train_epoch_start", begin_epoch)
    yolo.add_callback("on_train_batch_end", check_loss)
    yolo.add_callback("on_fit_epoch_end", finish_epoch)
    yolo.add_callback("on_fit_epoch_end", partial(finish_fit_smoke, batch=recipe["batch"], epochs=smoke_epochs)
                      if smoke_epochs is not None else require_full_schedule)
    if args.stop_file:
        for event in ("on_train_start", "on_train_batch_end", "on_val_batch_start", "on_fit_epoch_end"):
            yolo.add_callback(event, check_stop)

    # The full Fit+Select smoke exercises real CUDA/AMP without requesting Ultralytics demo weights.
    check_amp = trainer.check_amp
    trainer.check_amp = lambda _model: True
    try:
        yolo.train(trainer=R6Trainer, data=str(data), device=DEVICE, project=str(TRAIN_PROJECT),
                   name=args.name, exist_ok=True, **training)
    except torch.cuda.OutOfMemoryError:
        import traceback

        traceback.print_exc()
        raise SystemExit(76)
    finally:
        trainer.check_amp = check_amp

    completed = yolo.trainer.epoch + 1
    if completed != (smoke_epochs or recipe["epochs"]) or not yolo.trainer.scaler.is_enabled():
        raise RuntimeError(f"Unexpected completed Fit epoch count or AMP status: {completed}")
    names = ["best.pt", "last.pt", *(f"epoch{epoch}.pt" for epoch in milestones if epoch <= completed)]
    markers = {name: digest(run_dir / "weights" / name) for name in names}
    write_record(run_dir / ("r6_smoke.json" if smoke_epochs else "r6_complete.json"), {
        **record, "completed_epochs": completed, "weights_sha256": markers,
    })


if __name__ == "__main__":
    main()
