"""Fine-tune a pretrained YOLO on the fixed 1400/600 split with RGB-only or seven-channel RGBDT input."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
import json
from math import ceil, isfinite
from pathlib import Path, PureWindowsPath
import re

from e05_competition_eval import CLASSES
from multimodal_config import DEVICE, ROOT, TRAIN_PROJECT


SPLIT_HASHES = {
    "multimodal_70_30.yaml": "4a26df50eab6979914bc0201bfb698639d76cca5c9055354fefb37f7012baca8",
    "multimodal_train_70.txt": "096e357be43225c1edbc58f7c416571bcbf6f1308baa623392261af446b602e9",
    "multimodal_val_30.txt": "eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa",
}
MODALITIES = {"rgb": ("visible",), "rgbdt": ("visible", "infrared", "depth")}
NBS = 16
WORKERS = 2  # E08 exhausted the Windows commit limit (WinError 1455) when mosaic closed with 4 workers
CLOSE_MOSAIC = 10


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


def prepare_data(run_dir, dataset, split_dir, modality, *, full=False, train_list=None):
    """Write rebased train/val lists and the dataset config into run_dir/data, checking every input file."""
    verify_split(split_dir)
    val = read_lines(split_dir / "multimodal_val_30.txt")
    train = read_lines(train_list or split_dir / "multimodal_train_70.txt")
    if full:
        train = train + val
    images = {line: rebase(line, dataset) for line in {*train, *val}}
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
    if modality == "rgbdt":
        config.update(channels=7, rgb_photometric=True)
    data_file = data_dir / "data.yaml"
    data_file.write_text(json.dumps(config, indent=1), encoding="utf-8")  # JSON is valid YAML
    return data_file


def inflate_first_conv(model):
    """Turn a 3-channel RGB stem into a BGR + infrared + depth stem that starts as the RGB model."""
    import torch

    stem = model.model[0].conv
    if stem.in_channels != 3:
        raise ValueError(f"Expected a 3-channel stem, found {stem.in_channels} channels")
    inflated = torch.nn.Conv2d(7, stem.out_channels, stem.kernel_size, stem.stride, stem.padding, bias=False)
    with torch.no_grad():
        inflated.weight.zero_()
        inflated.weight[:, :3] = stem.weight[:, [2, 1, 0]]  # the loader stores the visible image as BGR
    model.model[0].conv = inflated
    model.yaml["ch"] = model.yaml["channels"] = 7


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
    if trainer.epoch == 0:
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


def finish_first_epoch_smoke(trainer, *, batch):
    """Stop after a full fit epoch while keeping the formal schedule."""
    if not trainer.validator.training:
        return  # final best.pt validation calls this hook again
    if trainer.batch_size != batch or not trainer.scaler.is_enabled():
        raise RuntimeError("Smoke did not use the requested batch and CUDA AMP")
    if not trainer.optimizer.state or not all(map(isfinite, trainer.metrics.values())):
        raise RuntimeError("Smoke did not complete an optimizer update and finite validation")
    print(
        f"BT smoke passed first fit epoch: AMP=on, batch={trainer.batch_size}, "
        f"val_batch={trainer.test_loader.batch_size}, accumulate={trainer.accumulate} "
        f"(post-warmup target={trainer.args.nbs // batch})",
        flush=True,
    )
    trainer.stop = True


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
    parser.add_argument("--train-list", type=Path, help="Replace the 1400-image training list, e.g. a repeat list")
    parser.add_argument("--full", action="store_true", help="Train on all 2000 images and validate only at the end")
    parser.add_argument("--resume", type=Path, help="Resume an interrupted run from its own weights/last.pt")
    smoke = parser.add_mutually_exclusive_group()
    smoke.add_argument("--smoke", action="store_true", help="Two epochs on 10%% of the training images")
    smoke.add_argument("--smoke-first-epoch", action="store_true", help="Stop after one full fit epoch on the formal schedule")
    args = parser.parse_args()
    if args.full and args.train_list:
        parser.error("--full and --train-list are mutually exclusive")
    if args.full and args.smoke_first_epoch:
        parser.error("--smoke-first-epoch requires validation")
    if args.resume and (args.smoke or args.smoke_first_epoch or args.full):
        parser.error("--resume cannot be combined with smoke or --full")

    import torch
    from ultralytics import YOLO
    from ultralytics.engine import trainer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    if args.resume:
        # Ultralytics restores epochs/optimizer/data from the checkpoint; paths are the ones recorded by prepare_data.
        resume_dir = Path(args.resume).resolve().parent.parent
        print(f"BT resume from {args.resume} (run dir {resume_dir})", flush=True)
        check_amp = trainer.check_amp
        trainer.check_amp = lambda model: True
        try:
            YOLO(str(args.resume)).train(resume=True)
        finally:
            trainer.check_amp = check_amp
        return
    run_dir = (TRAIN_PROJECT / args.name).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    if any((run_dir / name).exists() for name in ("args.yaml", "results.csv", "weights", "data")):
        raise FileExistsError(f"Training output already exists: {run_dir}")

    yolo = YOLO(str(args.weights))
    if args.modality == "rgbdt":
        inflate_first_conv(yolo.model)
    check_transfer(yolo.model, len(CLASSES))
    data_file = prepare_data(
        run_dir, args.dataset.resolve(strict=True), args.split_dir, args.modality,
        full=args.full, train_list=args.train_list,
    )
    write_provenance(run_dir, args, yolo.ckpt)
    check_auto_optimizer(len(read_lines(run_dir / "data" / "train.txt")), args.epochs, args.batch)
    yolo.add_callback("on_train_epoch_start", disable_oom_retry)
    yolo.add_callback("on_train_batch_end", check_loss)
    yolo.add_callback("on_fit_epoch_end", report_epoch)
    if args.smoke_first_epoch:
        yolo.add_callback("on_fit_epoch_end", partial(finish_first_epoch_smoke, batch=args.batch))

    # The generic AMP check downloads a model. Seven-channel AMP was verified in E04/E08.
    check_amp = trainer.check_amp
    trainer.check_amp = lambda model: True
    try:
        yolo.train(
            data=str(data_file), epochs=2 if args.smoke else args.epochs, imgsz=args.imgsz, batch=args.batch,
            nbs=NBS, workers=WORKERS, device=DEVICE, project=str(TRAIN_PROJECT), name=args.name, exist_ok=True,
            seed=0, close_mosaic=1 if args.smoke else CLOSE_MOSAIC,  # the smoke must rebuild the workers once
            plots=False, amp=True, fraction=0.1 if args.smoke else 1.0, val=not args.full,
        )
    finally:
        trainer.check_amp = check_amp


if __name__ == "__main__":
    main()
