import argparse
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import random
import re

import yaml

from ultralytics import YOLO
from ultralytics.data.utils import IMG_FORMATS
from ultralytics.engine import trainer
from ultralytics.utils import DATASETS_DIR, YAML

from multimodal_config import DATA_CONFIG, DEVICE, MODEL_CONFIG, RUN_NAME, TRAIN_PROJECT


EXPERIMENTS = {
    "e03": ("rgbdt-e03-150epoch-nbs64-w4-seed0-20261121", 150, 64),
    "e04": ("rgbdt-e04-100epoch-nbs16-w4-seed0-20261121", 100, 16),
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


def main(fixed_100epoch_dir=None, *, experiment=None, run_dir=None):
    """Check local data before constructing the model and starting training."""
    overrides = {}
    if experiment is not None:
        name, epochs, nbs = EXPERIMENTS[experiment]
        run_dir = run_dir.resolve(strict=True)
        if run_dir != TRAIN_PROJECT / name or not run_dir.is_dir():
            raise ValueError(f"Expected the reserved Run directory: {TRAIN_PROJECT / name}")
        if any((run_dir / name).exists() for name in ("args.yaml", "results.csv", "weights")):
            raise FileExistsError(f"Training output already exists: {run_dir}")
        data_file = run_dir / "data" / "multimodal_70_30.yaml"
        if not data_file.is_file():
            raise FileNotFoundError(f"Run data has not passed preflight: {data_file}")
        model = YOLO(str(MODEL_CONFIG))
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
            imgsz=1024,
            batch=8,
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
    finally:
        trainer.check_amp = check_amp


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the RGBDT YOLO11n model.")
    parser.add_argument("--fixed-100epoch-dir", type=Path, help="Use the original split and a reserved 100 Epoch Run.")
    parser.add_argument("--experiment", choices=EXPERIMENTS)
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    if bool(args.experiment) != bool(args.run_dir):
        parser.error("--experiment and --run-dir must be used together")
    if args.experiment and args.fixed_100epoch_dir:
        parser.error("--experiment and --fixed-100epoch-dir are mutually exclusive")
    results = main(args.fixed_100epoch_dir, experiment=args.experiment, run_dir=args.run_dir)
