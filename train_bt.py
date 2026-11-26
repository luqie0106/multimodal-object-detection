"""Fine-tune a pretrained YOLO on the fixed 1400/600 split with RGB-only or seven-channel RGBDT input."""

import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
import json
from math import ceil, isfinite
import os
from pathlib import Path, PureWindowsPath
import tempfile
from time import monotonic, time
import re

from e05_competition_eval import CLASSES
from multimodal_config import DEVICE, ROOT, TRAIN_PROJECT


SPLIT_HASHES = {
    "multimodal_70_30.yaml": "4a26df50eab6979914bc0201bfb698639d76cca5c9055354fefb37f7012baca8",
    "multimodal_train_70.txt": "096e357be43225c1edbc58f7c416571bcbf6f1308baa623392261af446b602e9",
    "multimodal_val_30.txt": "eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa",
}
MODALITIES = {
    "rgb": ("visible",),
    "rgbir": ("visible", "infrared"),
    "rgbdepth": ("visible", "depth"),
    "rgbdt": ("visible", "infrared", "depth"),
}
INPUT_CHANNELS = {name: sum(1 if band == "depth" else 3 for band in bands) for name, bands in MODALITIES.items()}
NBS = 16
WORKERS = 2  # E08 exhausted the Windows commit limit (WinError 1455) when mosaic closed with 4 workers
CLOSE_MOSAIC = 10
DEADLINE_BUFFER = 300
FIXED_ADAMW = dict(optimizer="AdamW", lr0=0.000625, momentum=0.9, warmup_epochs=3.0,
                   warmup_momentum=0.8, warmup_bias_lr=0.0, lrf=0.01, cos_lr=False)


def verify_split(split_dir):
    for name, expected in SPLIT_HASHES.items():
        if sha256((split_dir / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Split file differs from the fixed baseline: {split_dir / name}")


def rebase(line, dataset):
    """Map a Windows path under datasets/Train2000/visible onto this machine's Train2000 directory."""
    parts = PureWindowsPath(line).parts
    lower = tuple(part.casefold() for part in parts)
    index = next((i for i in range(len(parts) - 3) if lower[i:i + 3] == ("datasets", "train2000", "visible")), None)
    if index is None:
        raise ValueError(f"Expected a Train2000/visible image: {line}")
    return (dataset / "visible").joinpath(*parts[index + 3:]).as_posix()


def read_lines(path):
    return [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def prepare_data(run_dir, dataset, split_dir, modality, *, full=False, train_list=None, val_list=None):
    """Write rebased train/val lists and the dataset config into run_dir/data, checking every input file."""
    if val_list is None:
        verify_split(split_dir)
        val = read_lines(split_dir / "multimodal_val_30.txt")
        train = read_lines(train_list or split_dir / "multimodal_train_70.txt")
    else:
        if train_list is None or full:
            raise ValueError("Explicit validation requires an explicit training list and a non-full run")
        train, val = read_lines(train_list), read_lines(val_list)
    if full:
        train = train + val
    images = {line: rebase(line, dataset) for line in {*train, *val}}
    if val_list is not None:
        train_stems = {Path(images[line]).stem.casefold() for line in train}
        val_stems = {Path(images[line]).stem.casefold() for line in val}
        if not train_stems or not val_stems or train_stems & val_stems:
            raise ValueError("Explicit training and validation lists must be nonempty and image-disjoint")
    for path in map(Path, set(images.values())):
        for modality_dir in MODALITIES[modality]:
            file = path.parents[1] / modality_dir / path.name
            if not file.is_file() or file.stat().st_size == 0:
                raise FileNotFoundError(f"Missing or empty {modality_dir} image: {file}")
        label = path.parents[1] / "labels" / f"{path.stem}.txt"
        if not label.is_file():
            raise FileNotFoundError(f"Missing label: {label}")
    data_dir = run_dir / "data"
    data_dir.mkdir()
    for name, lines in (("train.txt", train), ("val.txt", val)):
        (data_dir / name).write_text("".join(f"{images[line]}\n" for line in lines), encoding="utf-8")
    config = {
        "path": dataset.as_posix(),
        "train": (data_dir / "train.txt").as_posix(),
        "val": (data_dir / "val.txt").as_posix(),
        "names": list(CLASSES),
    }
    if modality != "rgb":
        config.update(channels=INPUT_CHANNELS[modality], modalities=MODALITIES[modality], rgb_photometric=True)
    data_file = data_dir / "data.yaml"
    data_file.write_text(json.dumps(config, indent=1), encoding="utf-8")  # JSON is valid YAML
    return data_file


def inflate_first_conv(model, channels=7):
    """Expand a 3-channel RGB stem to a BGR-first multimodal stem with zero auxiliary weights."""
    import torch

    stem = model.model[0].conv
    if stem.in_channels != 3:
        raise ValueError(f"Expected a 3-channel stem, found {stem.in_channels} channels")
    inflated = torch.nn.Conv2d(channels, stem.out_channels, stem.kernel_size, stem.stride, stem.padding, bias=False)
    with torch.no_grad():
        inflated.weight.zero_()
        inflated.weight[:, :3] = stem.weight[:, [2, 1, 0]]  # the loader stores the visible image as BGR
    model.model[0].conv = inflated
    model.yaml["ch"] = model.yaml["channels"] = channels


def check_transfer(model, nc):
    """Require every weight except the class-specific output convolutions to load into the target model."""
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils.torch_utils import intersect_dicts

    target = DetectionModel(deepcopy(model.yaml), nc=nc, ch=model.model[0].conv.in_channels, verbose=False)
    state = target.state_dict()
    matched = intersect_dicts(model.state_dict(), state)
    output = re.compile(rf"model\.{len(target.model) - 1}\.cv3\.\d\.2\.(weight|bias)")  # the 80 -> 12 class convs
    unexpected = sorted(key for key in set(state) - set(matched) if not output.fullmatch(key))
    print(f"BT transfer: {len(matched)}/{len(state)} tensors, unmatched besides class outputs: {len(unexpected)}", flush=True)
    if unexpected:
        raise RuntimeError(f"Pretrained weights do not match the model, first keys: {unexpected[:5]}")


def write_provenance(run_dir, args, ckpt, **details):
    record = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "weights": str(args.weights.resolve()),
        "weights_sha256": sha256(args.weights.read_bytes()).hexdigest(),
        "weights_url": args.weights_url,
        "checkpoint_version": ckpt.get("version"),
        "checkpoint_license": ckpt.get("license"),
        "checkpoint_training_data": (ckpt.get("train_args") or {}).get("data"),
        "arguments": {key: str(value) for key, value in vars(args).items()},
        **details,
    }
    (run_dir / "provenance.json").write_text(json.dumps(record, indent=1), encoding="utf-8")


def atomic_write(path, data):
    """Publish a complete checkpoint or run record on the same filesystem."""
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as output:
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def save_resumable_checkpoint(trainer, metadata, *, save_best=False):
    """Use the R5-A state layout and atomic replacement for long-run recovery.

    EMA and optimizer state keep their in-memory FP32 precision. Ultralytics' own save casts both to FP16, which
    underflows AdamW second moments to zero and can overflow large BatchNorm running_var values to inf.
    """
    import io
    import torch
    from ultralytics.utils.torch_utils import unwrap_model

    payload = {
        "epoch": trainer.epoch, "best_fitness": trainer.best_fitness, "model": None,
        "ema": deepcopy(unwrap_model(trainer.ema.ema)), "updates": trainer.ema.updates,
        "optimizer": deepcopy(trainer.optimizer.state_dict()),
        "scaler": trainer.scaler.state_dict(), "train_args": vars(trainer.args),
        "train_metrics": {**trainer.metrics, "fitness": trainer.fitness},
        "train_results": trainer.read_results_csv(), **metadata,
    }
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    trainer.wdir.mkdir(parents=True, exist_ok=True)
    atomic_write(trainer.last, buffer.getvalue())
    if save_best and trainer.best_fitness == trainer.fitness:
        atomic_write(trainer.best, buffer.getvalue())


def full_run_identity(run_dir, args):
    data = run_dir / "data"
    train = read_lines(data / "train.txt")
    val = read_lines(data / "val.txt")
    return {
        "run": args.name, "planned_epochs": args.epochs, "modality": args.modality,
        "dataset": str(args.dataset.resolve(strict=True)),
        "train_images": len(train), "health_images": len(val),
        "data_sha256": {name: sha256((data / name).read_bytes()).hexdigest()
                        for name in ("data.yaml", "train.txt", "val.txt")},
        "initial_weights_sha256": sha256(args.weights.read_bytes()).hexdigest(),
    }


def inspect_full_checkpoint(run_dir, args, *, repair_log=False):
    """Admit only the unfinished full-run checkpoint and its committed CSV prefix."""
    import torch

    verify_split(args.split_dir)
    last = (run_dir / "weights/last.pt").resolve(strict=True)
    ckpt = torch.load(last, map_location="cpu", weights_only=False)
    if ckpt["bt_full"] != full_run_identity(run_dir, args):
        raise ValueError("checkpoint does not match this full run, initialization, or data manifest")
    completed = ckpt["epoch"] + 1
    config = ckpt["train_args"]
    expected = dict(epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, seed=args.seed,
                    nbs=NBS, workers=WORKERS, close_mosaic=CLOSE_MOSAIC, amp=True, time=None,
                    save=True, val=False, patience=0, fraction=1.0, **FIXED_ADAMW)
    if (not 1 <= completed < args.epochs or Path(config["save_dir"]).resolve() != run_dir
            or Path(config["data"]).resolve() != run_dir / "data/data.yaml"
            or any(config.get(key) != value for key, value in expected.items())):
        raise ValueError("last.pt does not match the unfinished formal schedule")
    if (not ckpt["optimizer"]["state"] or not ckpt["optimizer"]["param_groups"] or not ckpt["scaler"]
            or not 0 < ckpt["optimizer_updates"] <= ckpt["updates"]
            or not all(t.isfinite().all().item() for t in ckpt["ema"].state_dict().values())):
        raise ValueError("checkpoint is missing valid optimizer, AMP, or EMA state")

    csv_path = run_dir / "results.csv"
    lines = csv_path.read_bytes().splitlines(keepends=True)
    rows = list(csv.DictReader(line.decode("utf-8") for line in lines[:completed + 1]))
    if ([int(row["epoch"]) for row in rows] != list(range(1, completed + 1))
            or int(rows[-1]["bt/optimizer_updates"]) != ckpt["optimizer_updates"]
            or int(rows[-1]["bt/ema_updates"]) != ckpt["updates"]):
        raise ValueError("results.csv is missing the checkpoint's committed epoch history")
    elapsed = float(rows[-1]["time"])
    if not isfinite(elapsed) or elapsed < 0:
        raise ValueError("results.csv has invalid elapsed fit time")
    if repair_log and len(lines) > completed + 1:
        atomic_write(csv_path, b"".join(lines[:completed + 1]))
    return {
        **ckpt["bt_full"], "completed_epochs": completed, "updates": ckpt["updates"],
        "optimizer_updates": ckpt["optimizer_updates"], "path": str(last),
        "elapsed_seconds": elapsed,
        "lrs": [group["lr"] for group in ckpt["optimizer"]["param_groups"]],
    }


def full_trainer(run_identity, resumed):
    from ultralytics.models.yolo.detect import DetectionTrainer

    class FullTrainer(DetectionTrainer):
        optimizer_updates = 0

        def _setup_train(self):
            super()._setup_train()
            if not self.scaler.is_enabled() or self.batch_size != self.args.batch or self.args.time is not None:
                raise RuntimeError("full run did not start with the configured CUDA AMP, batch and untimed schedule")
            lrs = [group["lr"] for group in self.optimizer.param_groups]
            if resumed:
                if (self.start_epoch != resumed["completed_epochs"] or self.scheduler.last_epoch != self.start_epoch - 1
                        or self.ema.updates != resumed["updates"] or lrs != resumed["lrs"] or not self.optimizer.state):
                    raise RuntimeError("resume did not restore the optimizer, LR schedule, epoch and EMA")
                self.optimizer_updates = resumed["optimizer_updates"]
                self.add_callback("on_train_start", self._restore_elapsed)
            self.optimizer.register_step_post_hook(self._count_optimizer_step)
            print("BT_FULL_START " + json.dumps({
                "start_epoch": self.start_epoch + 1, "planned_epochs": self.epochs,
                "scheduler_last_epoch": self.scheduler.last_epoch, "updates": self.ema.updates,
                "optimizer_updates": self.optimizer_updates, "lrs": lrs,
            }), flush=True)

        def _count_optimizer_step(self, *_):
            self.optimizer_updates += 1

        def _restore_elapsed(self, trainer):
            trainer.train_time_start -= resumed["elapsed_seconds"]

        def save_metrics(self, metrics):
            super().save_metrics({**metrics, "bt/optimizer_updates": self.optimizer_updates,
                                  "bt/ema_updates": self.ema.updates,
                                  "bt/ema_decay": self.ema.decay(self.ema.updates)})

        def save_model(self):
            save_resumable_checkpoint(self, {"bt_full": run_identity, "optimizer_updates": self.optimizer_updates})

        def final_eval(self):
            """The training loop already validates last-epoch EMA on H600. Keep last.pt intact."""

    return FullTrainer


def check_auto_optimizer(train_rows, epochs, batch):
    """optimizer=auto switches from AdamW to SGD above 10000 iterations; do not let a long list do that silently."""
    iterations = ceil(train_rows / max(batch, NBS)) * epochs
    if iterations > 10000:
        raise ValueError(f"{iterations} iterations would make optimizer=auto pick SGD instead of the E04 AdamW")


def disable_oom_retry(trainer):
    # The trainer would halve the batch on a first-epoch OOM. Stop and report instead.
    if trainer.epoch == trainer.start_epoch:
        trainer._oom_retries = 3


def check_loss(trainer):
    if not trainer.loss.detach().isfinite().item():
        raise FloatingPointError(f"Non-finite training loss at epoch {trainer.epoch + 1}")


def report_epoch(trainer):
    import torch

    remaining = trainer.epoch_time * (trainer.epochs - trainer.epoch - 1) / 3600
    print(
        f"BT epoch={trainer.epoch + 1}/{trainer.epochs}, elapsed={trainer.epoch_time:.1f}s, "
        f"batch={trainer.batch_size}, eta={remaining:.2f}h, "
        f"peak_allocated={torch.cuda.max_memory_allocated(trainer.device) / 2**20:.0f} MiB, "
        f"peak_reserved={torch.cuda.max_memory_reserved(trainer.device) / 2**20:.0f} MiB",
        flush=True,
    )


def finish_fit_smoke(trainer, *, batch, epochs):
    """Stop after complete fit epochs while keeping the formal schedule."""
    if not trainer.validator.training or trainer.epoch + 1 < epochs:
        return  # final best.pt validation calls this hook again
    if trainer.batch_size != batch or not trainer.scaler.is_enabled():
        raise RuntimeError("Smoke did not use the requested batch and CUDA AMP")
    if not trainer.optimizer.state or not all(map(isfinite, trainer.metrics.values())):
        raise RuntimeError("Smoke did not complete an optimizer update and finite validation")
    print(
        f"BT smoke passed {epochs} fit epoch(s): AMP=on, batch={trainer.batch_size}, "
        f"val_batch={trainer.test_loader.batch_size}, accumulate={trainer.accumulate} "
        f"(post-warmup target={trainer.args.nbs // batch})",
        flush=True,
    )
    trainer.stop = True


def check_fit_budget(trainer, *, deadline):
    if monotonic() >= deadline:
        raise TimeoutError(f"Training budget reached after epoch {trainer.epoch + 1}")


def check_training_window(_state, *, deadline, stop_file):
    if stop_file.is_file() or (deadline is not None and time() >= deadline - DEADLINE_BUFFER):
        print("R3 stopped at a work boundary; last.pt retains the last saved epoch.", flush=True)
        raise SystemExit(75)


def require_full_schedule(state):
    if state.stop and state.epoch + 1 < state.epochs:
        print("R3 stopped before the configured target; preserving the training checkpoint.", flush=True)
        raise SystemExit(77)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Pretrained 3-channel detection checkpoint")
    parser.add_argument("--weights-url", required=True, help="Where the checkpoint was downloaded from")
    parser.add_argument("--modality", choices=MODALITIES, required=True)
    parser.add_argument("--name", required=True, help="Run directory name under runs/rgbdt")
    parser.add_argument("--dataset", type=Path, required=True, help="Train2000 directory")
    parser.add_argument("--split-dir", type=Path, default=ROOT / ".e02-split")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fixed-adamw", action="store_true", help="Use the actual BT1 auto-optimizer settings explicitly")
    parser.add_argument("--max-fit-hours", type=float, help="Fail at an epoch boundary if this wall-time budget is exceeded")
    parser.add_argument("--deadline-utc", type=int, help="GPU deadline as Unix seconds")
    parser.add_argument("--stop-file", type=Path, help="Stop cooperatively when this file is created")
    parser.add_argument("--resume", action="store_true", help="Resume this run from its own last.pt")
    parser.add_argument("--inspect-checkpoint", action="store_true", help="Check an unfinished full run on CPU")
    parser.add_argument("--interrupt-after-epoch", type=int, metavar="N",
                        help="For recovery smoke only: exit 75 after saving full-schedule epoch N")
    parser.add_argument("--train-list", type=Path, help="Replace the 1400-image training list, e.g. a repeat list")
    parser.add_argument("--val-list", type=Path, help="Use explicit training and checkpoint-selection lists for a fresh run")
    parser.add_argument("--full", action="store_true", help="Train on all 2000 images and validate only at the end")
    smoke = parser.add_mutually_exclusive_group()
    smoke.add_argument("--smoke", action="store_true", help="Two epochs on 10%% of the training images")
    smoke.add_argument("--smoke-first-epoch", action="store_true", help="Stop after one full fit epoch on the formal schedule")
    smoke.add_argument("--smoke-fit-epochs", type=int, metavar="N", help="Stop after N full fit epochs on the formal schedule")
    args = parser.parse_args()
    if args.full and args.train_list:
        parser.error("--full and --train-list are mutually exclusive")
    if args.val_list and (args.train_list is None or args.resume or args.full):
        parser.error("--val-list requires --train-list and a fresh, non-full run")
    smoke_epochs = 1 if args.smoke_first_epoch else args.smoke_fit_epochs
    if args.max_fit_hours is not None and not (isfinite(args.max_fit_hours) and args.max_fit_hours > 0):
        parser.error("--max-fit-hours must be finite and positive")
    if smoke_epochs is not None and (args.full or not 1 <= smoke_epochs <= args.epochs):
        parser.error("Fit smoke requires validation and a count between 1 and --epochs")
    if args.resume and (args.smoke or smoke_epochs is not None or args.stop_file is None):
        parser.error("Resume requires a formal run and a stop file")
    if args.full and args.stop_file and (args.deadline_utc is not None or args.max_fit_hours is not None):
        parser.error("Managed full training uses a stop file without a time limit")
    if args.full and args.stop_file and not args.fixed_adamw:
        parser.error("Managed full training and recovery require the fixed AdamW recipe")
    if args.interrupt_after_epoch is not None and (
        not args.full or not args.fixed_adamw or args.stop_file is None or args.smoke
        or not 1 <= args.interrupt_after_epoch < args.epochs
    ):
        parser.error("Recovery smoke requires an unfinished epoch on the fixed full schedule with a stop file")
    run_dir = (TRAIN_PROJECT / args.name).resolve()
    if args.inspect_checkpoint:
        if not args.full or not args.fixed_adamw or args.resume or args.interrupt_after_epoch is not None:
            parser.error("Checkpoint inspection requires the fixed full recipe without training or interruption")
        try:
            print("BT_CHECKPOINT " + json.dumps(inspect_full_checkpoint(run_dir, args)), flush=True)
        except Exception as exc:
            import sys

            print(f"Checkpoint invalid: {exc}", file=sys.stderr, flush=True)
            raise SystemExit(79) from exc
        return
    window = None
    if args.deadline_utc is not None and args.stop_file is None:
        parser.error("Deadline requires a stop file")
    if args.stop_file is not None:
        if args.smoke or smoke_epochs is not None:
            parser.error("Stop file requires a formal run")
        window = partial(check_training_window, deadline=args.deadline_utc, stop_file=args.stop_file)
        window(None)

    import torch
    from ultralytics import YOLO
    from ultralytics.engine import trainer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    resumed = None
    identity = None
    if args.resume:
        if args.full:
            resumed = inspect_full_checkpoint(run_dir, args, repair_log=True)
            if args.interrupt_after_epoch is not None and args.interrupt_after_epoch <= resumed["completed_epochs"]:
                parser.error("Recovery smoke must advance beyond the saved epoch")
        last = (run_dir / "weights/last.pt").resolve(strict=True)
        yolo = YOLO(str(last))
        ckpt = yolo.ckpt
        if args.full:
            identity = ckpt["bt_full"]
        else:
            config = ckpt["train_args"]
            verify_split(args.split_dir)
            expected = dict(epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, seed=args.seed,
                            nbs=NBS, workers=WORKERS, close_mosaic=CLOSE_MOSAIC, amp=True, time=None, save=True,
                            **FIXED_ADAMW)
            if (not 0 <= ckpt["epoch"] < args.epochs - 1 or not ckpt.get("optimizer") or not ckpt.get("scaler")
                    or Path(config["save_dir"]).resolve() != run_dir
                    or Path(config["data"]).resolve(strict=True) != run_dir / "data/data.yaml"
                    or any(config.get(key) != value for key, value in expected.items())):
                raise ValueError("last.pt is not a resumable checkpoint for the selected formal run")
            with (run_dir / "results.csv").open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file, skipinitialspace=True))
            if len(rows) != ckpt["epoch"] + 1 or int(rows[-1]["epoch"]) != ckpt["epoch"] + 1:
                raise ValueError("results.csv and last.pt disagree on the last completed epoch")
        print(f"BT resumed from {last} at completed epoch {ckpt['epoch'] + 1}", flush=True)
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        if any((run_dir / name).exists() for name in ("args.yaml", "results.csv", "weights", "data")):
            raise FileExistsError(f"Training output already exists: {run_dir}")
        yolo = YOLO(str(args.weights))
        if args.modality != "rgb":
            inflate_first_conv(yolo.model, INPUT_CHANNELS[args.modality])
        check_transfer(yolo.model, len(CLASSES))
        data_file = prepare_data(
            run_dir, args.dataset.resolve(strict=True), args.split_dir, args.modality,
            full=args.full, train_list=args.train_list, val_list=args.val_list,
        )
        if args.full and args.stop_file:
            identity = full_run_identity(run_dir, args)
            write_provenance(run_dir, args, yolo.ckpt, **identity,
                             additional_images=read_lines(run_dir / "data/val.txt"),
                             validation="final epoch only, H600 training-health diagnostic", candidate="weights/last.pt")
        else:
            write_provenance(run_dir, args, yolo.ckpt)
    optimizer = {}
    if args.fixed_adamw:
        optimizer = FIXED_ADAMW
    else:
        check_auto_optimizer(len(read_lines(run_dir / "data" / "train.txt")), args.epochs, args.batch)
    yolo.add_callback("on_train_epoch_start", disable_oom_retry)
    yolo.add_callback("on_train_batch_end", check_loss)
    yolo.add_callback("on_fit_epoch_end", report_epoch)
    if window is not None:
        def end_epoch(state):
            if args.interrupt_after_epoch == state.epoch + 1:
                print(f"BT recovery smoke interrupted after checkpoint for epoch {state.epoch + 1}", flush=True)
                raise SystemExit(75)
            if not identity or state.epoch + 1 < state.epochs:
                window(state)
            require_full_schedule(state)

        for event in ("on_train_start", "on_train_batch_start", "on_val_batch_start"):
            yolo.add_callback(event, window)
        yolo.add_callback("on_fit_epoch_end", end_epoch)
    if args.resume:
        def reset_resumed_mosaic(state):
            if state.start_epoch > state.epochs - state.args.close_mosaic:
                state.train_loader.reset()

        yolo.add_callback("on_pretrain_routine_end", reset_resumed_mosaic)
    if args.max_fit_hours is not None:
        yolo.add_callback("on_fit_epoch_end", partial(check_fit_budget, deadline=monotonic() + args.max_fit_hours * 3600))
    if smoke_epochs is not None:
        yolo.add_callback("on_fit_epoch_end", partial(finish_fit_smoke, batch=args.batch, epochs=smoke_epochs))

    # The generic AMP check downloads a model. Seven-channel AMP was verified in E04/E08.
    check_amp = trainer.check_amp
    trainer.check_amp = lambda model: True
    full_kwargs = {"trainer": full_trainer(identity, resumed), "patience": 0, "val": False} if identity else {}
    try:
        if args.resume:
            yolo.train(resume=True, **full_kwargs)
        else:
            yolo.train(
                data=str(data_file), epochs=2 if args.smoke else args.epochs, imgsz=args.imgsz, batch=args.batch,
                nbs=NBS, workers=WORKERS, device=DEVICE, project=str(TRAIN_PROJECT), name=args.name, exist_ok=True,
                seed=args.seed, close_mosaic=1 if args.smoke else CLOSE_MOSAIC,
                plots=False, amp=True, fraction=0.1 if args.smoke else 1.0,
                **{"val": not args.full, **optimizer, **full_kwargs},
            )
    except torch.cuda.OutOfMemoryError:
        if window is None:
            raise
        import traceback

        traceback.print_exc()
        raise SystemExit(76)
    finally:
        trainer.check_amp = check_amp

    if identity:
        state = yolo.trainer
        if state.epoch + 1 != args.epochs:
            raise RuntimeError("full run returned before its planned epoch")
        result = {
            **identity, "completed_epochs": state.epoch + 1, "optimizer_updates": state.optimizer_updates,
            "ema_updates": state.ema.updates, "ema_decay": state.ema.decay(state.ema.updates),
            "checkpoint_sha256": sha256(state.last.read_bytes()).hexdigest(),
        }
        atomic_write(run_dir / "bt_complete.json", json.dumps(result, indent=2).encode())


if __name__ == "__main__":
    main()
