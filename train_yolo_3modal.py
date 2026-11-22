import argparse
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
from math import ceil
from pathlib import Path, PureWindowsPath
import random
import re

import torch
import yaml

from ultralytics import YOLO
from ultralytics.data.utils import IMG_FORMATS, img2label_paths
from ultralytics.engine import trainer
from ultralytics.utils import DATASETS_DIR, YAML

from multimodal_config import DATA_CONFIG, DEVICE, MODEL_CONFIG, RUN_NAME, TRAIN_PROJECT


EXPERIMENTS = {
    "e03": ("rgbdt-e03-150epoch-nbs64-w4-seed0-20261121", 150, 64, 1024),
    "e04": ("rgbdt-e04-100epoch-nbs16-w4-seed0-20261121", 100, 16, 1024),
    "e08": ("rgbdt-e08-imgsz1280-100epoch-nbs16-w4-seed0", 100, 16, 1280),
    "e08-b4": ("rgbdt-e08-imgsz1280-100epoch-b4-nbs16-w4-seed0", 100, 16, 1280),
}


def prepare_train_val_split(data_file: Path, train_ratio: float = 0.7, seed: int = 0) -> Path:
    """Create deterministic train/validation lists from the labeled training source."""
    config = YAML.load(data_file)
    root = Path(config.get("path") or data_file.parent)
    if not root.exists() and not root.is_absolute():
        root = DATASETS_DIR / root

    sources = config["train"]
    sources = sources if isinstance(sources, list) else [sources]
    image_files = []
    for source in sources:
        source_path = Path(source)
        if not source_path.is_absolute():
            source_path = (root / source_path).resolve()
        if not source_path.exists() and str(source).startswith("../"):
            source_path = (root / str(source)[3:]).resolve()
        if source_path.is_dir():
            image_files.extend(
                path.resolve()
                for path in source_path.rglob("*")
                if path.is_file() and path.suffix[1:].lower() in IMG_FORMATS
            )
        elif source_path.is_file() and source_path.suffix.lower() == ".txt":
            for line in source_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                image_path = Path(line)
                if not image_path.is_absolute():
                    image_path = (source_path.parent / image_path).resolve()
                image_files.append(image_path)
        elif source_path.is_file() and source_path.suffix[1:].lower() in IMG_FORMATS:
            image_files.append(source_path.resolve())

    image_files = sorted(set(image_files))
    if len(image_files) < 2:
        raise ValueError(f"At least two labeled training images are required, found {len(image_files)}.")

    random.Random(seed).shuffle(image_files)
    split_index = min(max(round(len(image_files) * train_ratio), 1), len(image_files) - 1)
    split_dir = data_file.parent / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    train_list = split_dir / "multimodal_train_70.txt"
    val_list = split_dir / "multimodal_val_30.txt"
    train_list.write_text("\n".join(path.as_posix() for path in image_files[:split_index]) + "\n", encoding="utf-8")
    val_list.write_text("\n".join(path.as_posix() for path in image_files[split_index:]) + "\n", encoding="utf-8")

    split_config = dict(config)
    split_config["train"] = train_list.resolve().as_posix()
    split_config["val"] = val_list.resolve().as_posix()
    split_config_path = split_dir / "multimodal_70_30.yaml"
    split_config_path.write_text(yaml.safe_dump(split_config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return split_config_path


def has_training_data(data_file):
    """Skip training when a configured image directory is missing or empty."""
    config = YAML.load(data_file)
    root = Path(config.get("path") or data_file.parent)
    if not root.exists() and not root.is_absolute():
        root = DATASETS_DIR / root

    for split in ("train", "val"):
        sources = config[split]
        sources = sources if isinstance(sources, list) else [sources]
        if not sources:
            print(f"No {split} data configured. Training skipped; exiting normally.")
            return False
        for source in sources:
            if not source:
                print(f"No {split} data configured. Training skipped; exiting normally.")
                return False
            path = (root / source).resolve()
            if not path.exists() and source.startswith("../"):
                path = (root / source[3:]).resolve()
            if not path.exists():
                print(f"Missing {split} data: {path}. Training skipped; exiting normally.")
                return False
            if path.is_dir() and not any(
                file.is_file() and file.suffix[1:].lower() in IMG_FORMATS for file in path.rglob("*")
            ):
                print(f"No images in {split} directory: {path}. Training skipped; exiting normally.")
                return False
            if path.is_file() and path.suffix.lower() == ".txt" and not path.read_text(encoding="utf-8").strip():
                print(f"Empty {split} image list: {path}. Training skipped; exiting normally.")
                return False
    return True


def fixed_baseline_split(split_dir):
    """Use the split verified in P0-1 without regenerating its files."""
    for name, expected in {
        "multimodal_70_30.yaml": "4a26df50eab6979914bc0201bfb698639d76cca5c9055354fefb37f7012baca8",
        "multimodal_train_70.txt": "096e357be43225c1edbc58f7c416571bcbf6f1308baa623392261af446b602e9",
        "multimodal_val_30.txt": "eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa",
    }.items():
        path = split_dir / name
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Fixed Baseline split has changed: {path}")
    return split_dir / "multimodal_70_30.yaml"


def prepare_e08_data(run_dir):
    """Rebase the E04 fixed snapshot to this machine without writing to E04."""
    root = TRAIN_PROJECT.parent.parent
    source = fixed_baseline_split(TRAIN_PROJECT / EXPERIMENTS["e04"][0] / "launch" / "split")
    config = YAML.load(source)
    original_visible = PureWindowsPath(config["train"]).parents[4] / "datasets/Train2000/visible"
    dataset = root / "datasets" / "Train2000"
    snapshots = {}
    for split, expected in (("train", 1400), ("val", 600)):
        filename = PureWindowsPath(config[split]).name
        relative = [
            PureWindowsPath(line).relative_to(original_visible).as_posix()
            for line in (source.parent / filename).read_text(encoding="utf-8").splitlines()
        ]
        if len(relative) != expected or len(set(relative)) != expected:
            raise ValueError(f"Expected {expected} distinct {split} samples")
        images = [(dataset / "visible" / name).as_posix() for name in relative]
        for name, label in zip(relative, img2label_paths(images)):
            visible = dataset / "visible" / name
            for path in (visible, dataset / "infrared" / name, dataset / "depth" / name, Path(label)):
                if not path.is_file() or path.stat().st_size == 0:
                    raise FileNotFoundError(f"Missing or empty E08 input: {path}")
            # The Ultralytics label scan would repair this JPEG in place.
            with visible.open("rb") as image:
                if image.read(2) == b"\xff\xd8":
                    image.seek(-2, 2)
                    if image.read(2) != b"\xff\xd9":
                        raise ValueError(f"JPEG missing end marker: {visible}")
        snapshots[filename] = "\n".join(images) + "\n"
        config[split] = (run_dir / "data" / filename).as_posix()
    config["path"] = root.as_posix()
    config.pop("test", None)
    data_dir = run_dir / "data"
    data_dir.mkdir()
    for filename, contents in snapshots.items():
        (data_dir / filename).write_text(contents, encoding="utf-8")
    data_file = data_dir / source.name
    data_file.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return data_file


def check_e08_start(state, *, batch=8):
    """Check the realized calibration before the first training batch."""
    args, optimizer = state.args, state.optimizer
    iterations = ceil(len(state.train_loader.dataset) / args.nbs) * state.epochs
    warmup_batches = max(round(args.warmup_epochs * len(state.train_loader)), 100)
    groups = {
        group["param_group"]: (group["initial_lr"], group["betas"], group["weight_decay"])
        for group in optimizer.param_groups
    } if isinstance(optimizer, torch.optim.AdamW) else {}
    print(
        f"E08 optimizer={type(optimizer).__name__}, groups={groups}, warmup_epochs={args.warmup_epochs}, "
        f"warmup_momentum={args.warmup_momentum}, warmup_bias_lr={args.warmup_bias_lr}, "
        f"warmup_batches={warmup_batches}, auto_iterations={iterations}, "
        f"batch={state.batch_size}, accumulate={state.accumulate}", flush=True,
    )
    expected = {name: (0.000625, (0.9, 0.999), decay) for name, decay in (
        ("bias", 0.0), ("weight", 0.0005), ("bn", 0.0),
    )}
    if (args.optimizer != "auto" or groups != expected or args.warmup_epochs != 3
            or args.warmup_momentum != 0.8 or args.warmup_bias_lr != 0.0
            or args.nbs != 16 or state.epochs != 100 or state.accumulate != 16 // batch
            or warmup_batches != 3 * (1400 // batch) or iterations != 8800):
        raise RuntimeError("E08 optimizer, accumulation or warmup differs from the expected configuration")
    if (state.device.type != "cuda" or not state.amp or args.imgsz != 1280 or state.batch_size != batch
            or len(state.train_loader.dataset) != 1400 or len(state.test_loader.dataset) != 600
            or sum(len(label["cls"]) for label in state.test_loader.dataset.labels) != 4027
            or sum(param.numel() for param in state.model.parameters()) != 2_600_196):
        raise RuntimeError("E08 CUDA, model, data or batch configuration mismatch")
    print(f"E08 CUDA device: {torch.cuda.get_device_name(state.device)}; train/val: 1400/600", flush=True)
    torch.cuda.reset_peak_memory_stats(state.device)


def disable_e08_oom_retry(state):
    # The trainer considers three exhausted attempts a terminal OOM. Set it after its counter reset.
    if state.epoch == 0:
        state._oom_retries = 3


def check_e08_batch(state):
    if not state.loss.detach().isfinite().item():
        raise FloatingPointError(f"Non-finite E08 training loss at epoch {state.epoch + 1}")


def check_e08_validation(validator):
    if validator.training and not validator.loss.isfinite().all().item():
        raise FloatingPointError("Non-finite E08 validation loss")


def report_e08_b4_epoch(state):
    if not state.validator.training:
        return
    print(
        f"E08 b4 epoch={state.epoch + 1}, elapsed={state.epoch_time:.2f}s, "
        f"batch={state.batch_size}, accumulate={state.accumulate}, "
        f"run_peak_allocated={torch.cuda.max_memory_allocated(state.device) / 2**20:.1f} MiB, "
        f"run_peak_reserved={torch.cuda.max_memory_reserved(state.device) / 2**20:.1f} MiB", flush=True,
    )
    if state.epoch >= state.args.warmup_epochs and state.accumulate != 4:
        raise RuntimeError("E08 batch 4 must accumulate 4 steps after warmup")


def finish_e08_epoch(state, *, smoke):
    if smoke:
        print(
            f"E08 smoke epoch={state.epoch + 1}, elapsed={state.epoch_time:.2f}s, "
            f"peak_allocated={torch.cuda.max_memory_allocated(state.device) / 2**20:.1f} MiB, "
            f"peak_reserved={torch.cuda.max_memory_reserved(state.device) / 2**20:.1f} MiB", flush=True,
        )
        state.stop = True
    elif state.epoch == 39 and state.metrics["metrics/mAP50-95(B)"] < 0.197:
        score = state.metrics["metrics/mAP50-95(B)"]
        print(f"E08 epoch 40 native mAP50-95={score:.6f} < 0.197; review whether to stop.", flush=True)


def main(fixed_100epoch_dir=None, *, experiment=None, run_dir=None, smoke=False):
    """Check local data before constructing the model and starting training."""
    overrides = {}
    imgsz = 1024
    is_e08 = experiment in ("e08", "e08-b4")
    batch = 4 if experiment == "e08-b4" else 8
    if smoke and experiment != "e08":
        raise ValueError("Smoke mode is only available for E08")
    if experiment is not None:
        name, epochs, nbs, imgsz = EXPERIMENTS[experiment]
        if smoke:
            smoke_names = (f"{name}-smoke", f"{name}-smoke-retry1")
            name = run_dir.name if run_dir.name in smoke_names else smoke_names[0]
        run_dir = run_dir.resolve(strict=True)
        if run_dir != TRAIN_PROJECT / name or not run_dir.is_dir():
            raise ValueError(f"Expected the reserved Run directory: {TRAIN_PROJECT / name}")
        if any((run_dir / name).exists() for name in ("args.yaml", "results.csv", "weights")):
            raise FileExistsError(f"Training output already exists: {run_dir}")
        if is_e08:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable for E08")
            model_hash = sha256(MODEL_CONFIG.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
            if model_hash != "e9eadc7549604ecc402a15ec6380dbcc2b646e8d1c98169e5ebd54bb64d5dc88":
                raise ValueError(f"E08 model YAML differs from the E04 baseline: {MODEL_CONFIG}")
            data_file = prepare_e08_data(run_dir)
        else:
            data_file = run_dir / "data" / "multimodal_70_30.yaml"
        if not data_file.is_file():
            raise FileNotFoundError(f"Run data has not passed preflight: {data_file}")
        model = YOLO(str(MODEL_CONFIG))
        if is_e08:
            model.add_callback("on_pretrain_routine_end", partial(check_e08_start, batch=batch))
            model.add_callback("on_train_epoch_start", disable_e08_oom_retry)
            model.add_callback("on_train_batch_end", check_e08_batch)
            model.add_callback("on_val_batch_end", check_e08_validation)
            model.add_callback("on_fit_epoch_end", partial(finish_e08_epoch, smoke=smoke))
        if experiment == "e08-b4":
            model.add_callback("on_fit_epoch_end", report_e08_b4_epoch)
        overrides["nbs"] = nbs
    elif fixed_100epoch_dir is None:
        data_file = prepare_train_val_split(DATA_CONFIG)
        if not has_training_data(data_file):
            return
        model = YOLO(str(MODEL_CONFIG))
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%fZ")
        run_dir = TRAIN_PROJECT / f"{RUN_NAME}-{timestamp}"
        run_dir.mkdir(parents=True, exist_ok=False)
        epochs = 50
    else:
        run_dir = fixed_100epoch_dir.resolve(strict=True)
        if (run_dir.parent != TRAIN_PROJECT.resolve() or not run_dir.is_dir()
                or not re.fullmatch(r"rgbdt-100epoch-w4-seed0-\d{8}-\d{6}-\d{6}Z", run_dir.name)):
            raise ValueError(f"Expected the reserved 100 Epoch Run directory: {run_dir}")
        if any((run_dir / name).exists() for name in ("args.yaml", "results.csv", "weights")):
            raise FileExistsError(f"Training output already exists: {run_dir}")
        data_file = fixed_baseline_split(DATA_CONFIG.parent / "splits")
        if not has_training_data(data_file):
            raise FileNotFoundError(f"Fixed Baseline split is unavailable: {data_file}")
        model = YOLO(str(MODEL_CONFIG))
        epochs = 100
    print(f"Training output: {run_dir}", flush=True)

    # RGBDT AMP forward/backward passed independently. The generic check requires bus.jpg.
    check_amp = trainer.check_amp
    trainer.check_amp = lambda model: True
    try:
        return model.train(
            data=str(data_file),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            workers=4,
            device=DEVICE,
            project=str(TRAIN_PROJECT),
            name=run_dir.name,
            exist_ok=True,
            close_mosaic=10,
            pretrained=False,
            plots=False,
            amp=True,
            **overrides,
        )
    except torch.cuda.OutOfMemoryError:
        if is_e08:
            print(
                f"E08 OOM peak_allocated={torch.cuda.max_memory_allocated() / 2**20:.1f} MiB, "
                f"peak_reserved={torch.cuda.max_memory_reserved() / 2**20:.1f} MiB", flush=True,
            )
        raise
    finally:
        trainer.check_amp = check_amp


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the RGBDT YOLO11n model.")
    parser.add_argument("--fixed-100epoch-dir", type=Path, help="Use the original split and a reserved 100 Epoch Run.")
    parser.add_argument("--experiment", choices=EXPERIMENTS)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Run only the first E08 train/validation epoch")
    args = parser.parse_args()
    if bool(args.experiment) != bool(args.run_dir):
        parser.error("--experiment and --run-dir must be used together")
    if args.experiment and args.fixed_100epoch_dir:
        parser.error("--experiment and --fixed-100epoch-dir are mutually exclusive")
    if args.smoke and args.experiment != "e08":
        parser.error("--smoke requires --experiment e08")
    results = main(args.fixed_100epoch_dir, experiment=args.experiment, run_dir=args.run_dir, smoke=args.smoke)
