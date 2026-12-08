"""Prepare, train, recover, and score the controlled R11 IR-only YOLO11s route."""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import tempfile
from copy import deepcopy
from hashlib import sha256
from math import isfinite
from pathlib import Path, PurePosixPath, PureWindowsPath
from time import perf_counter
from zipfile import ZipFile

from e05_competition_eval import CLASSES
from multimodal_config import ROOT, TRAIN_PROJECT
from r4b_collect_candidates import inputs, save_candidates
from train_bt import atomic_write, check_loss, disable_oom_retry, prepare_data, save_resumable_checkpoint, verify_split


SPLIT = ROOT / ".e02-split"
CONFIG = ROOT / "mmd_r11_ir.json"
WEIGHTS_DEFAULT = ROOT / "weights/pretrained/yolo11s.pt"
WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt"
IR_CACHE_DEFAULT = ROOT / "runs/data/r11-ir-uint8/Train2000"
SCHEMA = "mmd-r11-yolo11s-ir-only-v1"

# These are the BT1 RGB60 requested arguments read from its saved args.yaml. The
# pinned local Ultralytics trainer resolves optimizer:auto to AdamW/lr=.000625/
# momentum=.9 at 5,280 iterations and changes warmup_bias_lr to 0.0.
FIT = {
    "epochs": 60, "imgsz": 1024, "batch": 4, "nbs": 16, "workers": 2,
    "optimizer": "auto", "lr0": 0.01, "lrf": 0.01, "momentum": 0.937,
    "weight_decay": 0.0005, "warmup_epochs": 3.0, "warmup_momentum": 0.8,
    "warmup_bias_lr": 0.1, "cos_lr": False, "amp": True,
    "deterministic": True, "mosaic": 1.0, "close_mosaic": 10,
    "rect": False, "val": True, "patience": 100, "seed": 0,
    "time": None, "plots": False, "save": True, "fraction": 1.0,
}
RESOLVED_OPTIMIZER = {"name": "AdamW", "lr0": 0.000625, "momentum": 0.9,
                     "warmup_bias_lr": 0.0, "iterations": 5280}
IR_SOURCE_METADATA = {
    "formats": {"JPEG": 149, "PNG": 1851}, "sample_precision_bits": {"8": 2000},
    "modes": {"RGB": 2000}, "resolutions": {"640x360": 149, "1920x1080": 1851},
    "decoded_channel_count": 3,
    "decoded_channel_min": [0, 0, 0], "decoded_channel_max": [255, 255, 255],
    "rgb_images_with_three_identical_channels": 121,
}
PREDICT = {"imgsz": 1024, "conf": 0.001, "iou": 0.70, "max_det": 1000,
           "batch": 1, "half": False, "rect": True, "augment": False}


def sha_file(path: Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_record(path: Path, value):
    atomic_write(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def _source_entries(source: Path):
    """Yield (relative path, bytes) for the IR and labels from a dataset directory or ZIP."""
    source = source.resolve(strict=True)
    if source.is_file() and source.suffix.lower() == ".zip":
        with ZipFile(source) as archive:
            names = archive.namelist()
            # Official archive paths are root-relative; tolerate one enclosing Train2000/ directory.
            roots = ("infrared/", "labels/")
            for name in names:
                normalized = name.replace("\\", "/")
                parts = PurePosixPath(normalized).parts
                if len(parts) >= 2 and parts[-2] in {"infrared", "labels"}:
                    rel = "/".join(parts[-2:])
                    if rel.startswith(roots) and not normalized.endswith("/"):
                        yield rel, archive.read(name)
        return
    if not source.is_dir():
        raise ValueError("--source must be a Train2000 directory or its official ZIP")
    for modality in ("infrared", "labels"):
        folder = source / modality
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing source directory: {folder}")
        for path in sorted(folder.iterdir()):
            if path.is_file():
                yield f"{modality}/{path.name}", path.read_bytes()


def _split_names(split_dir: Path):
    verify_split(split_dir)
    lines = {}
    for name, filename in (("train", "multimodal_train_70.txt"), ("val", "multimodal_val_30.txt")):
        lines[name] = [line.strip() for line in (split_dir / filename).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    train = [PureWindowsPath(item).name for item in lines["train"]]
    val = [PureWindowsPath(item).name for item in lines["val"]]
    if len(train) != 1400 or len(set(x.casefold() for x in train)) != 1400:
        raise ValueError("The frozen training manifest must contain 1,400 unique image names")
    if len(val) != 600 or len(set(x.casefold() for x in val)) != 600:
        raise ValueError("The frozen validation manifest must contain 600 unique image names")
    if {x.casefold() for x in train} & {x.casefold() for x in val}:
        raise ValueError("The frozen 1,400/600 split overlaps")
    return lines, train, val


def _dataset_fingerprint(root: Path):
    """Hash every derived image and label, with names and lengths in the manifest digest."""
    digest = sha256()
    counts = {}
    for folder in (root / "visible", root / "labels"):
        files = sorted(p for p in folder.iterdir() if p.is_file())
        counts[folder.name] = len(files)
        for path in files:
            data_hash = sha_file(path)
            digest.update(f"{folder.name}/{path.name}\t{path.stat().st_size}\t{data_hash}\n".encode())
    return {"sha256": digest.hexdigest(), "files": counts}


def jpeg_sample_precision(data: bytes) -> int:
    """Read the JPEG SOF sample precision directly from its source bytes."""
    if not data.startswith(b"\xff\xd8"):
        raise ValueError("IR file is not a JPEG bitstream")
    sof_markers = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
    position = 2
    while position + 4 <= len(data):
        if data[position] != 0xFF:
            position += 1
            continue
        while position < len(data) and data[position] == 0xFF:
            position += 1
        if position >= len(data):
            break
        marker = data[position]
        position += 1
        if marker in {0xD8, 0xD9, 0x01, *range(0xD0, 0xD8)}:
            continue
        if position + 2 > len(data):
            break
        length = int.from_bytes(data[position:position + 2], "big")
        if length < 2 or position + length > len(data):
            break
        if marker in sof_markers:
            if length < 8:
                break
            return int(data[position + 2])
        position += length
    raise ValueError("JPEG IR image has no valid Start Of Frame marker")


def source_sample_format(data: bytes):
    """Return the source container and sample precision from its header."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        if len(data) < 26 or data[12:16] != b"IHDR":
            raise ValueError("IR PNG has an invalid IHDR header")
        return "PNG", int(data[24])
    if data.startswith(b"\xff\xd8"):
        return "JPEG", jpeg_sample_precision(data)
    raise ValueError("IR source is not PNG/JPEG bitstream")


def prepare_ir_dataset(source: Path, output: Path = IR_CACHE_DEFAULT, split_dir: Path = SPLIT):
    """Copy the official 8-bit IR PNG/JPEG data and labels into a YOLO dataset."""
    from PIL import Image, ImageChops

    lines, train_names, val_names = _split_names(split_dir)
    needed = {name.casefold(): name for name in train_names + val_names}
    source_id = sha_file(source) if source.is_file() else None
    if output.exists():
        manifest = output / "r11_ir_dataset.json"
        if not manifest.is_file():
            raise FileExistsError(f"IR cache already exists without its identity record: {output}")
        record = json.loads(manifest.read_text(encoding="utf-8"))
        current = _dataset_fingerprint(output)
        if record.get("dataset", {}).get("sha256") != current["sha256"] or record.get("source_sha256") != source_id:
            raise ValueError("Existing IR cache differs from source or has been modified")
        return record

    output.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=output.name + ".", dir=output.parent))
    try:
        visible, labels = temp / "visible", temp / "labels"
        visible.mkdir(); labels.mkdir()
        found_ir, found_labels = set(), set()
        ir_modes, ir_resolutions, sample_precisions, ir_formats = {}, {}, {}, {}
        channel_count = None
        channel_min, channel_max = None, None
        three_equal = 0
        for rel, data in _source_entries(source):
            folder, name = rel.split("/", 1)
            if folder == "infrared":
                key = name.casefold()
                if key not in needed:
                    continue
                if Path(name).suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    raise ValueError(f"IR source is not PNG/JPEG; no registered conversion exists: {name}")
                file_format, precision = source_sample_format(data)
                ir_formats[file_format] = ir_formats.get(file_format, 0) + 1
                sample_precisions[str(precision)] = sample_precisions.get(str(precision), 0) + 1
                if precision != 8:
                    raise ValueError(f"IR {file_format} has {precision}-bit samples; no registered conversion exists: {name}")
                target = visible / needed[key]
                target.write_bytes(data)
                with Image.open(target) as image:
                    image.verify()
                with Image.open(target) as image:
                    if image.mode not in {"RGB", "L"} or image.format != file_format:
                        raise ValueError(f"Unexpected IR image encoding/mode for {name}: {image.format}/{image.mode}")
                    ir_modes[image.mode] = ir_modes.get(image.mode, 0) + 1
                    resolution = f"{image.width}x{image.height}"
                    ir_resolutions[resolution] = ir_resolutions.get(resolution, 0) + 1
                    extrema = image.getextrema()
                    extrema = (extrema,) if image.mode == "L" else extrema
                    if channel_count is None:
                        channel_count = len(extrema)
                        channel_min, channel_max = [255] * channel_count, [0] * channel_count
                    if len(extrema) != channel_count:
                        raise ValueError(f"IR channel count changes within the frozen data: {name}")
                    for channel, (low, high) in enumerate(extrema):
                        channel_min[channel] = min(channel_min[channel], int(low))
                        channel_max[channel] = max(channel_max[channel], int(high))
                    if image.mode == "RGB" and all(
                            ImageChops.difference(image.getchannel(a), image.getchannel(b)).getbbox() is None
                            for a, b in ((0, 1), (1, 2))):
                        three_equal += 1
                found_ir.add(key)
            elif folder == "labels":
                stem = Path(name).stem.casefold()
                if stem not in {Path(n).stem.casefold() for n in needed.values()}:
                    continue
                target_name = Path(needed[next(k for k in needed if Path(k).stem.casefold() == stem)]).stem + ".txt"
                (labels / target_name).write_bytes(data)
                found_labels.add(stem)
        expected_stems = {Path(n).stem.casefold() for n in needed.values()}
        if found_ir != set(needed) or found_labels != expected_stems:
            raise FileNotFoundError(f"Source misses IR/label files: IR {len(found_ir)}/{len(needed)}, labels {len(found_labels)}/{len(expected_stems)}")
        dataset_identity = _dataset_fingerprint(temp)
        record = {
            "schema": "mmd-r11-ir-source-copy-v1", "source": str(source.resolve()),
            "source_sha256": source_id, "split_sha256": {
                "train": sha_file(split_dir / "multimodal_train_70.txt"),
                "val": sha_file(split_dir / "multimodal_val_30.txt")},
            "images": {"train": len(train_names), "val": len(val_names), "unique": len(needed)},
            "ir_metadata": {"formats": ir_formats, "sample_precision_bits": sample_precisions, "modes": ir_modes,
                            "resolutions": ir_resolutions, "decoded_channel_count": channel_count,
                            "source_channel_order": "RGB; Ultralytics OpenCV loader presents BGR to the RGB-initialized model",
                            "decoded_channel_min": channel_min, "decoded_channel_max": channel_max,
                            "rgb_images_with_three_identical_channels": three_equal},
            "conversion": "none; exact PNG/JPEG byte copy; Ultralytics decodes source to 3-channel model input",
            "dataset": dataset_identity,
        }
        if source_id == "791d84337b8cc2e6428c36db895570cc846f9937cb451cd5ae2ca42527954116":
            if record["ir_metadata"] != IR_SOURCE_METADATA:
                raise ValueError("Official Train2000.zip infrared metadata differs from the registered audit")
        write_record(temp / "r11_ir_dataset.json", record)
        os.replace(temp, output)
        return record
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def validate_config():
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    expected = {"schema": SCHEMA, "initial_weights": "weights/pretrained/yolo11s.pt",
                "initial_weights_sha256": "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5",
                "weights_source": WEIGHTS_URL, "fit": FIT, "resolved_optimizer": RESOLVED_OPTIMIZER,
                "input": "IR only, exact 8-bit source PNG/JPEGs copied to RGB-compatible visible/ paths; no pixel conversion",
                "ir_source_metadata": IR_SOURCE_METADATA,
                "selection": "best.pt by H600 validation fitness; H600 is selection only, never training"}
    if raw != expected:
        raise ValueError("mmd_r11_ir.json differs from the registered IR training contract")
    return sha_file(CONFIG)


def verify_weights(args):
    actual = sha_file(args.weights.resolve(strict=True))
    if actual != args.weights_sha256:
        raise ValueError(f"Initial YOLO11s checkpoint SHA-256 differs: {actual}")
    return actual


def initialize(args):
    validate_config(); verify_weights(args)
    from ultralytics import YOLO
    model = YOLO(str(args.weights))
    heads = [m for m in model.model.modules() if m.__class__.__name__ == "Detect"]
    if (len(heads) != 1 or len(model.names) != 80 or model.model.yaml.get("scale") != "s"
            or model.model.yaml.get("ch", 3) != 3):
        raise ValueError("Expected the original 3-channel, 80-class YOLO11s COCO checkpoint")
    return model


def identity(args, run):
    config_sha = validate_config(); verify_split(SPLIT)
    data = run / "data"
    counts = {name: len((data / f"{name}.txt").read_text(encoding="utf-8").splitlines()) for name in ("train", "val")}
    if counts != {"train": 1400, "val": 600}:
        raise ValueError(f"Expected the frozen 1400/600 partition, got {counts}")
    record = verify_ir_cache(args.dataset)
    cache_hash = record["dataset"]
    return {"protocol": SCHEMA, "run": args.name, "planned_epochs": FIT["epochs"],
            "train_images": counts["train"], "validation_images": counts["val"],
            "dataset": str(args.dataset.resolve(strict=True)), "derived_dataset_sha256": cache_hash["sha256"],
            "initial_weights_sha256": verify_weights(args), "config_sha256": config_sha,
            "source_sha256": sha_file(__file__),
            "data_sha256": {name: sha_file(data / name) for name in ("data.yaml", "train.txt", "val.txt")}}


def verify_ir_cache(dataset: Path):
    record_path = dataset / "r11_ir_dataset.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record.get("ir_metadata") != IR_SOURCE_METADATA:
        raise ValueError("Derived IR cache does not match the audited 8-bit source metadata")
    current = _dataset_fingerprint(dataset)
    if record.get("dataset") != current:
        raise ValueError("Derived IR training data changed after preparation")
    if current["files"] != {"visible": 2000, "labels": 2000}:
        raise ValueError(f"Expected 2,000 prepared IR images and labels, got {current['files']}")
    return record


def inspect_checkpoint(args, run, *, complete=False, repair_log=False):
    import torch
    path = (run / "weights/last.pt").resolve(strict=True)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    ident = identity(args, run); count = ckpt["epoch"] + 1; cfg = ckpt["train_args"]
    expected_args = {**FIT, "data": str((run / "data/data.yaml").resolve()), "save_dir": str(run.resolve())}
    # Ultralytics keeps optimizer:auto and input lr0/momentum in args after
    # resolving the actual optimizer. Check the saved request separately.
    ignored = {"lr0", "momentum", "warmup_bias_lr"}
    if (ckpt.get("r11_ir") != ident or ckpt.get("r11_optimizer") != RESOLVED_OPTIMIZER
            or any(cfg.get(k) != v for k, v in expected_args.items() if k not in ignored)
            or cfg.get("optimizer") != "auto" or int(cfg.get("seed", -1)) != FIT["seed"]
            or Path(cfg["save_dir"]).resolve() != run.resolve()):
        raise ValueError("Checkpoint identity, split, or BT1 training recipe differs")
    if count != FIT["epochs"] if complete else not 1 <= count < FIT["epochs"]:
        raise ValueError("Checkpoint epoch is outside the expected complete/unfinished range")
    optimizer = ckpt.get("optimizer") or {}
    states = optimizer.get("state", {})
    moments = [t for state in states.values() for t in state.values() if isinstance(t, torch.Tensor)]
    ema_tensors = [t for t in ckpt["ema"].state_dict().values() if isinstance(t, torch.Tensor)]
    floats = [t for t in [*moments, *ema_tensors] if t.is_floating_point()]
    if (not states or not optimizer.get("param_groups") or not ckpt.get("scaler") or not moments
            or any(t.dtype != torch.float32 for t in floats)
            or any(not torch.isfinite(t).all().item() for t in floats)):
        raise ValueError("Checkpoint optimizer, scaler, or EMA state is missing, low precision, or non-finite")
    lines = (run / "results.csv").read_bytes().splitlines(keepends=True)
    rows = list(csv.DictReader(line.decode("utf-8") for line in lines[:count + 1]))
    if len(rows) != count or [int(row["epoch"]) for row in rows] != list(range(1, count + 1)):
        raise ValueError("results.csv does not match the committed checkpoint epoch history")
    optimizer_updates = int(ckpt.get("optimizer_updates", 0))
    if (optimizer_updates <= 0 or int(rows[-1].get("r11/optimizer_updates", -1)) != optimizer_updates
            or int(ckpt.get("updates", 0)) < count):
        raise ValueError("Checkpoint optimizer/EMA update counts differ from the committed CSV row")
    elapsed = float(rows[-1]["time"])
    if not isfinite(elapsed) or elapsed < 0:
        raise ValueError("Invalid saved training elapsed time")
    if repair_log and len(lines) > count + 1:
        atomic_write(run / "results.csv", b"".join(lines[:count + 1]))
    return {**ident, "completed_epochs": count, "path": str(path), "checkpoint_sha256": sha_file(path),
            "updates": int(ckpt["updates"]), "optimizer_updates": optimizer_updates,
            "elapsed_seconds": elapsed, "lrs": [group["lr"] for group in optimizer["param_groups"]],
            "scaler_state": ckpt["scaler"],
            "resolved_optimizer": ckpt["r11_optimizer"]}


def _validate_resolved_optimizer(trainer, *, resumed=False):
    optimizer = trainer.optimizer
    if not optimizer.param_groups:
        raise RuntimeError("Ultralytics created no optimizer parameter groups")
    group = optimizer.param_groups[0]
    betas = group.get("betas")
    actual = {"name": type(optimizer).__name__, "lr0": group.get("initial_lr", group.get("lr")) if resumed else group.get("lr"),
              "momentum": betas[0] if betas else group.get("momentum"),
              "warmup_bias_lr": trainer.args.warmup_bias_lr,
              "iterations": int((1400 + max(trainer.batch_size, trainer.args.nbs) - 1)
                                 // max(trainer.batch_size, trainer.args.nbs) * trainer.epochs)}
    if actual != RESOLVED_OPTIMIZER:
        raise RuntimeError(f"Resolved optimizer differs from BT1 RGB60: {actual}")
    return actual


def inspect_best_checkpoint(args, run, completion):
    """Validate the selected EMA checkpoint and return its own epoch and digest."""
    import torch
    path = (run / "weights/best.pt").resolve(strict=True)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("r11_ir") != identity(args, run) or ckpt.get("r11_optimizer") != RESOLVED_OPTIMIZER:
        raise ValueError("best.pt belongs to a different IR route or optimizer")
    epoch = int(ckpt.get("epoch", -1)) + 1
    if not 1 <= epoch <= completion["completed_epochs"]:
        raise ValueError("best.pt epoch is outside the completed last.pt run")
    optimizer = ckpt.get("optimizer") or {}
    moment_tensors = [value for state in optimizer.get("state", {}).values()
                      for value in state.values() if isinstance(value, torch.Tensor)]
    ema_tensors = [value for value in ckpt["ema"].state_dict().values() if isinstance(value, torch.Tensor)]
    floats = [value for value in [*moment_tensors, *ema_tensors] if value.is_floating_point()]
    if (not moment_tensors or not optimizer.get("param_groups") or not ckpt.get("scaler")
            or any(value.dtype != torch.float32 for value in floats)
            or any(not torch.isfinite(value).all().item() for value in floats)):
        raise ValueError("best.pt optimizer, scaler, or EMA state is missing, low precision, or non-finite")
    return {"path": str(path), "checkpoint_sha256": sha_file(path), "best_epoch": epoch}


def fit(args, run):
    import torch
    from ultralytics import YOLO
    from ultralytics.engine import trainer as engine_trainer
    from ultralytics.models.yolo.detect import DetectionTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    saved = inspect_checkpoint(args, run, repair_log=True) if args.resume else None
    if saved:
        model = YOLO(saved["path"]); ident = identity(args, run)
        if args.interrupt_after_epoch and args.interrupt_after_epoch <= saved["completed_epochs"]:
            raise ValueError("Recovery smoke must advance beyond the saved epoch")
    else:
        model = initialize(args)
        run.mkdir(parents=True)
        cache_record = json.loads((args.dataset / "r11_ir_dataset.json").read_text(encoding="utf-8"))
        prepare_data(run, args.dataset.resolve(strict=True), SPLIT, "rgb")
        ident = identity(args, run)
        write_record(run / "r11_ir_provenance.json", {
            **ident, "weights_url": WEIGHTS_URL,
            "pretraining": {"version": model.ckpt.get("version"), "license": model.ckpt.get("license"),
                            "training_data": (model.ckpt.get("train_args") or {}).get("data")},
            "derived_dataset": cache_record, "requested_fit": FIT,
            "resolved_optimizer": RESOLVED_OPTIMIZER,
            "selection": "weights/best.pt by validation fitness on frozen H600; no train/H600 overlap"})

    class Trainer(DetectionTrainer):
        optimizer_updates = 0
        r11_optimizer = None

        def _setup_train(self):
            super()._setup_train()
            self.r11_optimizer = _validate_resolved_optimizer(self, resumed=bool(saved))
            if (not self.scaler.is_enabled() or self.batch_size != 4 or self.epochs != 60
                    or self.args.time is not None or self.args.deterministic is not True):
                raise RuntimeError("AMP, deterministic mode, batch, or 60-epoch schedule mismatch")
            lrs = [group["lr"] for group in self.optimizer.param_groups]
            if saved:
                if (self.start_epoch != saved["completed_epochs"] or self.scheduler.last_epoch != self.start_epoch - 1
                        or self.ema.updates != saved["updates"] or lrs != saved["lrs"] or not self.optimizer.state
                        or self.scaler.state_dict() != saved["scaler_state"]):
                    raise RuntimeError("Resume did not restore optimizer, schedule, EMA, or epoch")
                self.optimizer_updates = saved["optimizer_updates"]
                self.add_callback("on_train_start", lambda state: setattr(
                    state, "train_time_start", state.train_time_start - saved["elapsed_seconds"]))
            self.optimizer.register_step_post_hook(lambda *_: setattr(self, "optimizer_updates", self.optimizer_updates + 1))

        def save_metrics(self, metrics):
            super().save_metrics({**metrics, "r11/optimizer_updates": self.optimizer_updates})

        def save_model(self):
            save_resumable_checkpoint(self, {"r11_ir": ident, "optimizer_updates": self.optimizer_updates,
                                             "r11_optimizer": self.r11_optimizer}, save_best=True)

        def final_eval(self):
            # Keep the committed final last.pt resumable and preserve optimizer/EMA FP32 state.
            pass

    model.add_callback("on_train_epoch_start", disable_oom_retry)
    model.add_callback("on_train_batch_end", check_loss)

    def epoch_end(state):
        print(f"R11 IR epoch={state.epoch + 1}/60 wall={state.epoch_time:.1f}s", flush=True)
        if args.interrupt_after_epoch == state.epoch + 1:
            raise SystemExit(75)
    model.add_callback("on_fit_epoch_end", epoch_end)
    for event in ("on_train_start", "on_train_batch_start", "on_val_batch_start"):
        model.add_callback(event, lambda _state: _stop(args.stop_file))
    old_amp = engine_trainer.check_amp
    engine_trainer.check_amp = lambda _model: True
    try:
        if saved:
            model.train(resume=True, trainer=Trainer)
        else:
            model.train(trainer=Trainer, data=str(run / "data/data.yaml"), project=str(TRAIN_PROJECT),
                        name=args.name, exist_ok=True, device="0", **FIT)
    except torch.cuda.OutOfMemoryError:
        import traceback
        traceback.print_exc()
        raise SystemExit(76)
    finally:
        engine_trainer.check_amp = old_amp
    result = inspect_checkpoint(args, run, complete=True)
    write_record(run / "r11_ir_complete.json", result)


def _stop(path):
    if path and path.is_file():
        raise SystemExit(75)


def _candidate_box(category, xyxy, confidence):
    from e05_competition_eval import Box
    if not all(isfinite(float(x)) for x in (*xyxy, confidence)) or not 0 <= category < len(CLASSES):
        raise ValueError("Invalid candidate box")
    x1, y1, x2, y2 = (min(1., max(0., float(x))) for x in xyxy)
    if x2 <= x1 or y2 <= y1:
        return None
    return Box(category, ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1), float(confidence))


def collect(args, run):
    from ultralytics import YOLO
    from r4b_collect_candidates import digest
    ck = inspect_checkpoint(args, run, complete=not args.smoke_preview)
    if not args.smoke_preview and json.loads((run / "r11_ir_complete.json").read_bytes()) != ck:
        raise ValueError("Completion marker differs from last.pt")
    if args.smoke_preview and ck["completed_epochs"] != 2:
        raise ValueError("Smoke preview requires the epoch-2 recovery checkpoint")
    images, image_hash = inputs("holdout", args.dataset)
    # The derived dataset's visible/ folder contains byte-identical source IR.
    ir_images = images
    selected = ({"path": ck["path"], "checkpoint_sha256": ck["checkpoint_sha256"],
                 "best_epoch": ck["completed_epochs"], "selected_checkpoint": "last.pt"}
                if args.smoke_preview else
                {**inspect_best_checkpoint(args, run, ck), "selected_checkpoint": "best.pt"})
    if args.smoke_preview:
        ir_images = ir_images[:24]
        image_hash = sha256("".join(f"{path.stem}\n" for path in ir_images).encode()).hexdigest()
    cache, report_path = args.output / "candidates.json.gz", args.output / "report.json"
    info = {"protocol": "r11-ir-only-candidates-v1", "candidate_name": args.name,
            "candidate_family": "ir", "training_images": 1400,
            "scope": "holdout", "preview": args.smoke_preview, "images": len(ir_images),
            "image_stems": [path.stem for path in ir_images], "image_list_sha256": image_hash,
            "checkpoint_sha256": selected["checkpoint_sha256"], "checkpoint_epoch": selected["best_epoch"],
            "selected_checkpoint": selected["selected_checkpoint"],
            "last_checkpoint_sha256": ck["checkpoint_sha256"],
            "collector_sha256": sha_file(Path(__file__)),
            "classes": list(CLASSES), "prediction_options": PREDICT}
    if args.output.exists():
        old = json.loads(report_path.read_bytes())
        if any(old.get(k) != v for k, v in info.items()) or digest(cache) != old["candidate_sha256"]:
            raise ValueError("Existing IR candidate export has a different identity or data hash")
        return
    model = YOLO(selected["path"])
    if model.names != dict(enumerate(CLASSES)):
        raise ValueError("IR candidate checkpoint class order differs from the competition labels")
    predictions = {}
    start = perf_counter()
    boxes_seen = 0
    for index, path in enumerate(ir_images, 1):
        _stop(args.stop_file)
        result = model.predict(str(path), device="0", save=False, verbose=False, **PREDICT)[0]
        if Path(result.path).stem != path.stem:
            raise ValueError(f"Prediction path mismatch for {path}")
        height, width = result.orig_shape
        boxes = []
        for cls, xyxy, normalized, conf in zip(result.boxes.cls.tolist(), result.boxes.xyxy.tolist(),
                                                result.boxes.xyxyn.tolist(), result.boxes.conf.tolist()):
            boxes_seen += 1
            expected = [xyxy[0] / width, xyxy[1] / height, xyxy[2] / width, xyxy[3] / height]
            if int(cls) < 0 or int(cls) >= len(CLASSES) or any(
                    not isfinite(float(a)) or abs(float(a) - float(b)) > 1e-5
                    for a, b in zip(expected, normalized)):
                raise ValueError(f"Pixel-to-normalized coordinates failed for {path}")
            candidate = _candidate_box(int(cls), normalized, conf)
            if candidate:
                boxes.append(candidate)
        predictions[path.stem] = boxes
        if index % 100 == 0:
            print(f"R11 IR collect {index}/{len(ir_images)}", flush=True)
    if len(predictions) != len(ir_images):
        raise RuntimeError("Candidate count differs from requested validation image count")
    args.output.mkdir(parents=True, exist_ok=False)
    save_candidates(cache, predictions)
    write_record(report_path, {**info, "candidate_sha256": digest(cache),
                               "seconds": perf_counter() - start, "box_count": boxes_seen})


def score(args):
    from r11_candidate_eval import evaluate
    evaluate(args.candidate_dir, args.output, dataset=args.eval_dataset,
             val_list=args.val_list, candidate_family="ir")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "preflight", "fit", "inspect", "collect", "score"))
    parser.add_argument("--source", type=Path, help="Original Train2000 directory or ZIP used by prepare")
    parser.add_argument("--dataset", type=Path, default=IR_CACHE_DEFAULT,
                        help="Prepared derived IR dataset for fit/inspect/collect")
    parser.add_argument("--eval-dataset", type=Path, default=Path("datasets/Train2000"),
                        help="Original Train2000 root used only by the shared score evaluator")
    parser.add_argument("--split-dir", type=Path, default=SPLIT)
    parser.add_argument("--val-list", type=Path, default=SPLIT / "multimodal_val_30.txt",
                        help="Frozen H600 list used only by the scoring command")
    parser.add_argument("--name", default="r11-ir-yolo11s-1024-b4-60ep")
    parser.add_argument("--weights", type=Path, default=WEIGHTS_DEFAULT)
    parser.add_argument("--weights-sha256", default="85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--interrupt-after-epoch", type=int, choices=(1, 2))
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--complete", action="store_true")
    parser.add_argument("--smoke-preview", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--candidate-dir", type=Path)
    args = parser.parse_args(argv)
    if args.name != Path(args.name).name or args.name in {".", ".."}:
        parser.error("--name must be one directory name")
    run = (TRAIN_PROJECT / args.name).resolve()
    if args.mode == "prepare":
        if not args.source:
            parser.error("prepare requires --source")
        record = prepare_ir_dataset(args.source, args.dataset, args.split_dir)
        print(json.dumps(record, indent=2))
    elif args.mode == "preflight":
        import torch, ultralytics
        config_sha = validate_config(); model = initialize(args)
        cache = verify_ir_cache(args.dataset)
        print(json.dumps({"config_sha256": config_sha, "weights_sha256": verify_weights(args),
                          "classes": len(model.names), "scale": model.model.yaml.get("scale"),
                          "fit": FIT, "resolved_optimizer": RESOLVED_OPTIMIZER,
                          "derived_dataset_sha256": cache["dataset"]["sha256"],
                          "cuda_available": torch.cuda.is_available(), "ultralytics": ultralytics.__file__}))
    elif args.mode == "fit":
        if args.resume and not args.stop_file:
            parser.error("resume requires --stop-file for cooperative interruption")
        fit(args, run)
    elif args.mode == "inspect":
        print("R11_IR_CHECKPOINT " + json.dumps(inspect_checkpoint(args, run, complete=args.complete)))
    elif args.mode == "collect":
        if args.output is None or (args.smoke_preview and args.output is None):
            parser.error("collect requires --output")
        collect(args, run)
    else:
        if not args.candidate_dir or not args.output:
            parser.error("score requires --candidate-dir and --output")
        score(args)


if __name__ == "__main__":
    main()
