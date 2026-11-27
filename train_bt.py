"""Fine-tune a pretrained YOLO on the fixed 1400/600 split with RGB-only or seven-channel RGBDT input."""

import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
import json
from math import ceil, isfinite
from pathlib import Path, PureWindowsPath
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


def build_ir_fusion_stem(model, gate):
    """Swap the pretrained 3-channel RGB stem for RGBIRFusion that reproduces it exactly at initialisation.

    The RGB branch keeps the pretrained stem weights (visible is stored BGR, hence the channel flip, as in
    inflate_first_conv); the infrared branch and the optional gate start as a zero residual.
    """
    from ultralytics.nn.modules.block import RGBIRFusion
    import torch

    stem = model.model[0]
    if stem.conv.in_channels != 3:
        raise ValueError(f"Expected a 3-channel stem, found {stem.conv.in_channels} channels")
    fusion = RGBIRFusion(6, stem.conv.out_channels, stem.conv.kernel_size[0], stem.conv.stride[0], gate=gate)
    with torch.no_grad():
        fusion.conv_rgb.conv.weight.copy_(stem.conv.weight[:, [2, 1, 0]])
    fusion.conv_rgb.bn.load_state_dict(stem.bn.state_dict())
    fusion.i, fusion.f, fusion.type, fusion.np = stem.i, stem.f, "RGBIRFusion", sum(p.numel() for p in fusion.parameters())
    model.model[0] = fusion
    yaml = deepcopy(model.yaml)
    args = list(yaml["backbone"][0][3])
    yaml["backbone"][0] = [-1, 1, "RGBIRFusion", [*args, True] if gate else args]
    yaml["ch"] = yaml["channels"] = 6
    model.yaml = yaml


def check_transfer(model, nc):
    """Require every weight except the class-specific output convolutions to load into the target model."""
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils.torch_utils import intersect_dicts

    target = DetectionModel(deepcopy(model.yaml), nc=nc, ch=model.yaml.get("channels") or model.model[0].conv.in_channels,
                            verbose=False)
    state = target.state_dict()
    matched = intersect_dicts(model.state_dict(), state)
    output = re.compile(rf"model\.{len(target.model) - 1}\.cv3\.\d\.2\.(weight|bias)")  # the 80 -> 12 class convs
    unexpected = sorted(key for key in set(state) - set(matched) if not output.fullmatch(key))
    print(f"BT transfer: {len(matched)}/{len(state)} tensors, unmatched besides class outputs: {len(unexpected)}", flush=True)
    if unexpected:
        raise RuntimeError(f"Pretrained weights do not match the model, first keys: {unexpected[:5]}")


def write_provenance(run_dir, args, ckpt):
    record = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "weights": str(args.weights.resolve()),
        "weights_sha256": sha256(args.weights.read_bytes()).hexdigest(),
        "weights_url": args.weights_url,
        "checkpoint_version": ckpt.get("version"),
        "checkpoint_license": ckpt.get("license"),
        "arguments": {key: str(value) for key, value in vars(args).items()},
    }
    (run_dir / "provenance.json").write_text(json.dumps(record, indent=1), encoding="utf-8")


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
    parser.add_argument("--workers", type=int, default=WORKERS, help="Dataloader workers (default keeps the Windows-safe 2)")
    parser.add_argument("--ir-fusion", choices=("none", "branch", "gate"), default="none",
                        help="rgbir only: separate infrared stem as a zero-initialised residual on the RGB stem "
                             "(branch), optionally with a local input-dependent gate (gate); none keeps the early-fusion stem")
    parser.add_argument("--fixed-adamw", action="store_true", help="Use the actual BT1 auto-optimizer settings explicitly")
    parser.add_argument("--max-fit-hours", type=float, help="Fail at an epoch boundary if this wall-time budget is exceeded")
    parser.add_argument("--deadline-utc", type=int, help="GPU deadline as Unix seconds")
    parser.add_argument("--stop-file", type=Path, help="Stop cooperatively when this file is created")
    parser.add_argument("--resume", action="store_true", help="Resume this run from its own last.pt")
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
    if args.ir_fusion != "none" and args.modality != "rgbir":
        parser.error("--ir-fusion requires --modality rgbir")
    if args.val_list and (args.train_list is None or args.resume or args.full):
        parser.error("--val-list requires --train-list and a fresh, non-full run")
    smoke_epochs = 1 if args.smoke_first_epoch else args.smoke_fit_epochs
    if args.max_fit_hours is not None and not (isfinite(args.max_fit_hours) and args.max_fit_hours > 0):
        parser.error("--max-fit-hours must be finite and positive")
    if smoke_epochs is not None and (args.full or not 1 <= smoke_epochs <= args.epochs):
        parser.error("Fit smoke requires validation and a count between 1 and --epochs")
    if args.resume and (args.full or args.smoke or smoke_epochs is not None or args.stop_file is None):
        parser.error("Resume requires a formal run and a stop file")
    window = None
    if args.deadline_utc is not None and args.stop_file is None:
        parser.error("Deadline requires a stop file")
    if args.stop_file is not None:
        if args.full or args.smoke or smoke_epochs is not None:
            parser.error("Stop file requires a formal run")
        window = partial(check_training_window, deadline=args.deadline_utc, stop_file=args.stop_file)
        window(None)

    import torch
    from ultralytics import YOLO
    from ultralytics.engine import trainer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    run_dir = (TRAIN_PROJECT / args.name).resolve()
    if args.resume:
        last = (run_dir / "weights/last.pt").resolve(strict=True)
        yolo = YOLO(str(last))
        ckpt = yolo.ckpt
        config = ckpt["train_args"]
        verify_split(args.split_dir)
        expected = dict(epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, seed=args.seed,
                        nbs=NBS, workers=args.workers, close_mosaic=CLOSE_MOSAIC, optimizer="AdamW",
                        lr0=0.000625, warmup_epochs=3.0, warmup_bias_lr=0.0, warmup_momentum=0.8,
                        lrf=0.01, cos_lr=False, momentum=0.9, amp=True, time=None, save=True)
        if (not 0 <= ckpt["epoch"] < args.epochs - 1 or not ckpt.get("optimizer") or not ckpt.get("scaler")
                or Path(config["save_dir"]).resolve() != run_dir
                or Path(config["data"]).resolve(strict=True) != run_dir / "data/data.yaml"
                or any(config.get(key) != value for key, value in expected.items())):
            raise ValueError("last.pt is not a resumable checkpoint for the selected formal run")
        with (run_dir / "results.csv").open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file, skipinitialspace=True))
        if len(rows) != ckpt["epoch"] + 1 or int(rows[-1]["epoch"]) != ckpt["epoch"] + 1:
            raise ValueError("results.csv and last.pt disagree on the last completed epoch")
        print(f"R3 resumed from {last} at completed epoch {ckpt['epoch'] + 1}", flush=True)
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        if any((run_dir / name).exists() for name in ("args.yaml", "results.csv", "weights", "data")):
            raise FileExistsError(f"Training output already exists: {run_dir}")
        yolo = YOLO(str(args.weights))
        if args.ir_fusion != "none":
            build_ir_fusion_stem(yolo.model, gate=args.ir_fusion == "gate")
        elif args.modality != "rgb":
            inflate_first_conv(yolo.model, INPUT_CHANNELS[args.modality])
        check_transfer(yolo.model, len(CLASSES))
        data_file = prepare_data(
            run_dir, args.dataset.resolve(strict=True), args.split_dir, args.modality,
            full=args.full, train_list=args.train_list, val_list=args.val_list,
        )
        write_provenance(run_dir, args, yolo.ckpt)
    optimizer = {}
    if args.fixed_adamw:
        optimizer = dict(optimizer="AdamW", lr0=0.000625, momentum=0.9, warmup_epochs=3.0,
                         warmup_momentum=0.8, warmup_bias_lr=0.0, lrf=0.01, cos_lr=False)
    else:
        check_auto_optimizer(len(read_lines(run_dir / "data" / "train.txt")), args.epochs, args.batch)
    yolo.add_callback("on_train_epoch_start", disable_oom_retry)
    yolo.add_callback("on_train_batch_end", check_loss)
    yolo.add_callback("on_fit_epoch_end", report_epoch)
    if window is not None:
        for event in ("on_train_start", "on_train_batch_start", "on_val_batch_start", "on_fit_epoch_end"):
            yolo.add_callback(event, window)
        yolo.add_callback("on_fit_epoch_end", require_full_schedule)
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
    try:
        if args.resume:
            yolo.train(resume=True)
        else:
            yolo.train(
                data=str(data_file), epochs=2 if args.smoke else args.epochs, imgsz=args.imgsz, batch=args.batch,
                nbs=NBS, workers=args.workers, device=DEVICE, project=str(TRAIN_PROJECT), name=args.name, exist_ok=True,
                seed=args.seed, close_mosaic=1 if args.smoke else CLOSE_MOSAIC,
                plots=False, amp=True, fraction=0.1 if args.smoke else 1.0, val=not args.full,
                **optimizer,
            )
    except torch.cuda.OutOfMemoryError:
        if window is None:
            raise
        import traceback

        traceback.print_exc()
        raise SystemExit(76)
    finally:
        trainer.check_amp = check_amp


if __name__ == "__main__":
    main()
