"""Train or preflight one R5-A experiment using the shared Fit/Select split."""

import argparse
import csv
from copy import deepcopy
from functools import partial
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import tempfile

from e05_competition_eval import CLASSES
from multimodal_config import DEVICE, ROOT, TRAIN_PROJECT
from train_bt import (
    INPUT_CHANNELS,
    MODALITIES,
    check_loss,
    check_training_window,
    disable_oom_retry,
    finish_fit_smoke,
    inflate_first_conv,
    prepare_data,
    require_full_schedule,
    rebase,
)


CONFIG = ROOT / "mmd_r5a_experiments.json"
P2_YAML = ROOT / "ultralytics/cfg/models/multimodal/rgb-p2-yolo11.yaml"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inspect_resume_checkpoint(path, *, experiment_id, experiment, recipe, config_hash, split_hash):
    """Load and strictly validate an R5-A full-state checkpoint without initializing CUDA."""
    import torch

    path = Path(path).resolve(strict=True)
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # Older supported PyTorch releases
        ckpt = torch.load(path, map_location="cpu")
    if not isinstance(ckpt, dict):
        raise ValueError("checkpoint root is not a mapping")
    meta = ckpt.get("r5a_resume")
    if not isinstance(meta, dict):
        raise ValueError("checkpoint has no R5-A resume metadata")
    expected = {
        "experiment": experiment_id,
        "seed": experiment["seed"],
        "config_sha256": config_hash,
        "manifest_sha256": split_hash,
        "training": recipe,
        "configuration": experiment,
    }
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"checkpoint {key} does not match this run")
    required = ("epoch", "ema", "optimizer", "scaler", "train_args", "updates", "best_fitness", "train_metrics")
    if any(key not in ckpt or ckpt[key] is None for key in required):
        raise ValueError("checkpoint lacks epoch, EMA, optimizer, scaler, or training arguments")
    epoch = ckpt["epoch"]
    if not isinstance(epoch, int) or epoch < 0 or epoch >= recipe["epochs"] - 1:
        raise ValueError("checkpoint is complete or has an invalid epoch")
    args = ckpt["train_args"]
    if not isinstance(args, dict) or args.get("epochs") != recipe["epochs"]:
        raise ValueError("checkpoint does not preserve the original total epoch schedule")
    if not isinstance(ckpt["ema"], torch.nn.Module) or not isinstance(ckpt["optimizer"], dict):
        raise ValueError("checkpoint EMA or optimizer state is invalid")
    if not isinstance(ckpt["optimizer"].get("state"), dict) or not ckpt["optimizer"].get("param_groups"):
        raise ValueError("checkpoint optimizer state is incomplete")
    if not isinstance(ckpt["scaler"], dict):
        raise ValueError("checkpoint AMP scaler state is invalid")
    if not isinstance(ckpt["updates"], int) or ckpt["updates"] < 0:
        raise ValueError("checkpoint EMA update count is invalid")
    metrics = ckpt["train_metrics"]
    if not isinstance(metrics, dict) or not isinstance(metrics.get("fitness"), (int, float)):
        raise ValueError("checkpoint fitness state is missing")
    if not isfinite(float(metrics["fitness"])) or not isinstance(ckpt["best_fitness"], (int, float)):
        raise ValueError("checkpoint fitness state is invalid")
    if not isfinite(float(ckpt["best_fitness"])):
        raise ValueError("checkpoint best_fitness is invalid")
    return {"completed_epochs": epoch + 1, "path": str(path),
            "current_best": ckpt["best_fitness"] == metrics["fitness"],
            "best_fitness": float(ckpt["best_fitness"]), "fitness": float(metrics["fitness"])}


def ensure_resume_best(last_path, *, experiment_id, experiment, recipe, config_hash, split_hash, restore):
    """Repair best.pt after a last-before-best crash, or fail closed if best is incompatible."""
    last_path = Path(last_path)
    best_path = last_path.with_name("best.pt")
    last_info = inspect_resume_checkpoint(last_path, experiment_id=experiment_id, experiment=experiment,
                                          recipe=recipe, config_hash=config_hash, split_hash=split_hash)
    if last_info["current_best"]:
        if restore:
            fd, temporary = tempfile.mkstemp(prefix="best.pt.", suffix=".tmp", dir=best_path.parent)
            try:
                with os.fdopen(fd, "wb") as output, last_path.open("rb") as source:
                    shutil.copyfileobj(source, output)
                    output.flush()
                    os.fsync(output.fileno())
                os.replace(temporary, best_path)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        return
    if not best_path.is_file():
        raise ValueError("last.pt is not the current best and compatible best.pt is missing")
    best_info = inspect_resume_checkpoint(best_path, experiment_id=experiment_id, experiment=experiment,
                                          recipe=recipe, config_hash=config_hash, split_hash=split_hash)
    if (best_info["completed_epochs"] > last_info["completed_epochs"]
            or not best_info["current_best"]
            or best_info["fitness"] != last_info["best_fitness"]
            or best_info["best_fitness"] != last_info["best_fitness"]):
        raise ValueError("best.pt is not compatible with the recovered last.pt")


def validate_resume_data(run_dir, dataset, splits, modality):
    """Verify cached R5-A data inputs without recreating the existing run's data directory."""
    data_dir = run_dir / "data"
    expected_sources = {"fit-source.txt": splits["fit"], "select-source.txt": splits["select"]}
    for filename, lines in expected_sources.items():
        path = run_dir / filename
        if not path.is_file() or path.read_text(encoding="utf-8").splitlines() != lines:
            raise ValueError(f"Resume source list mismatch: {path}")
    expected_lists = {
        "train.txt": [rebase(line, dataset) for line in splits["fit"]],
        "val.txt": [rebase(line, dataset) for line in splits["select"]],
    }
    for filename, lines in expected_lists.items():
        path = data_dir / filename
        if not path.is_file() or path.read_text(encoding="utf-8").splitlines() != lines:
            raise ValueError(f"Resume data list mismatch: {path}")
    config_path = data_dir / "data.yaml"
    if not config_path.is_file():
        raise ValueError(f"Resume data config is missing: {config_path}")
    actual = json.loads(config_path.read_text(encoding="utf-8"))
    expected = {"path": dataset.as_posix(), "train": (data_dir / "train.txt").as_posix(),
                "val": (data_dir / "val.txt").as_posix(), "names": list(CLASSES)}
    if modality != "rgb":
        expected.update(channels=INPUT_CHANNELS[modality], modalities=MODALITIES[modality], rgb_photometric=True)
    if actual != expected:
        raise ValueError("Resume data.yaml differs from current dataset/configuration")
    for lines in expected_lists.values():
        for line in lines:
            image = Path(line)
            for modality_dir in MODALITIES[modality]:
                band_file = image.parents[1] / modality_dir / image.name
                if not band_file.is_file() or band_file.stat().st_size == 0:
                    raise FileNotFoundError(f"Missing or empty {modality_dir} image: {band_file}")
            label = image.parents[1] / "labels" / f"{image.stem}.txt"
            if not label.is_file():
                raise FileNotFoundError(f"Missing label: {label}")
    return config_path


def align_resume_logs(run_dir, completed_epochs):
    """Discard only uncommitted epoch rows that were logged before the checkpoint replacement."""
    csv_path = run_dir / "results.csv"
    if csv_path.exists():
        with csv_path.open(encoding="utf-8", newline="") as source:
            rows = list(csv.reader(source))
        if not rows or rows[0][:1] != ["epoch"]:
            raise ValueError("Cannot align malformed results.csv with resume checkpoint")
        kept = [rows[0]]
        for row in rows[1:]:
            if not row:
                continue
            try:
                epoch = int(float(row[0]))
            except (ValueError, IndexError) as exc:
                raise ValueError("Cannot align malformed results.csv epoch") from exc
            if epoch <= completed_epochs:
                kept.append(row)
        fd, temp = tempfile.mkstemp(prefix="results.csv.", suffix=".tmp", dir=run_dir)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as output:
                csv.writer(output).writerows(kept)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temp, csv_path)
        finally:
            if os.path.exists(temp):
                os.unlink(temp)
    epochs_path = run_dir / "r5a_epochs.jsonl"
    if epochs_path.exists():
        rows = []
        for line in epochs_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if int(row["epoch"]) <= completed_epochs:
                rows.append(json.dumps(row, allow_nan=False))
        temp = epochs_path.with_suffix(".jsonl.tmp")
        temp.write_text("".join(row + "\n" for row in rows), encoding="utf-8")
        os.replace(temp, epochs_path)


def read_split(path):
    raw = path.read_bytes()
    manifest = json.loads(raw)
    if manifest["status"] != "healthy":
        raise ValueError(f"Scene split has not passed its data audit: {path}")
    group_map = manifest["groups"]
    seen, assigned = set(), set()
    for key in ("fit", "select", "evaluate"):
        rows = manifest["splits"][key]
        stems = {PureWindowsPath(row).stem.casefold() for row in rows}
        groups = {group_map[stem] for stem in stems}
        if not rows or len(stems) != len(rows) or seen & stems or assigned & groups:
            raise ValueError(f"Duplicate image or shared scene group in partition {key}")
        seen.update(stems)
        assigned.update(groups)
    if len(seen) != 2000 or seen != set(group_map):
        raise ValueError("Fit/Select/E must partition the complete 2000-image scene map")
    return manifest["splits"], sha256(raw).hexdigest()


def initialize(source, experiment):
    """Prepare a strict 12-class model with an identical shared initialization at the same seed."""
    import torch
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils import YAML

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(experiment["seed"])
        model = DetectionModel(deepcopy(source.yaml), ch=3, nc=len(CLASSES), verbose=False)
        source_state = source.state_dict()
        state = model.state_dict()
        head_index = len(model.model) - 1
        new_class = re.compile(rf"model\.{head_index}\.cv3\.[012]\.2\.(weight|bias)")
        fresh = sorted(key for key in state if new_class.fullmatch(key))
        mismatched = sorted(key for key in state.keys() & source_state.keys()
                            if state[key].shape != source_state[key].shape)
        missing = sorted(state.keys() - source_state.keys())
        unused = sorted(source_state.keys() - state.keys())
        if missing or unused or len(fresh) != 6 or mismatched != fresh:
            raise ValueError(f"Unexpected YOLO11s transfer: missing={missing}, unused={unused}, shapes={mismatched}")
        model.load_state_dict({key: state[key] if key in fresh else source_state[key] for key in state}, strict=True)
        signature = sha256()
        for key, value in model.state_dict().items():
            signature.update(key.encode())
            signature.update(value.detach().contiguous().numpy().tobytes())

        transfer = {"loaded": sorted(state.keys() - set(fresh)), "new_class_outputs": fresh,
                    "missing": missing, "unused": unused, "shape_mismatches": mismatched}
        if experiment["p2"]:
            from r5a_p2 import transfer_yolo11_p2

            target = DetectionModel(YAML.load(P2_YAML), ch=3, nc=len(CLASSES), verbose=False)
            transfer["p2"] = transfer_yolo11_p2(model, target, experiment["seed"])
            model = target
        channels = INPUT_CHANNELS[experiment["modality"]]
        if channels != 3:
            inflate_first_conv(model, channels)
        strides = [int(stride) for stride in model.stride]
        expected = [4, 8, 16, 32] if experiment["p2"] else [8, 16, 32]
        if strides != expected or model.model[0].conv.in_channels != channels:
            raise ValueError(f"Expected {expected} and {channels} input channels, got {strides}")
        return model, {"shared_rgb_initial_sha256": signature.hexdigest(), "strides": strides,
                       "channels": channels, "transfer": transfer}


class RunMeasures:
    """Record optimizer updates, auxiliary-channel norms and sampled assignment counts."""

    def __init__(self, run_dir, modality, inspect_assignments):
        self.run_dir = run_dir
        self.aux = {}
        if modality in ("rgbir", "rgbdt"):
            self.aux["infrared"] = slice(3, 6)
        if modality in ("rgbdepth", "rgbdt"):
            self.aux["depth"] = slice(6, 7) if modality == "rgbdt" else slice(3, 4)
        self.inspect_assignments = inspect_assignments
        self.updates = 0
        self.assignment = {}
        self.gradient_norms = {}

    def start(self, trainer):
        self.state = trainer
        optimizer = trainer.optimizer
        recipe = {
            "optimizer": type(optimizer).__name__,
            "parameter_groups": [{key: group[key] for key in ("param_group", "lr", "initial_lr", "betas", "weight_decay")}
                                 for group in optimizer.param_groups],
            "batch": trainer.batch_size,
            "val_batch": trainer.test_loader.batch_size,
            "post_warmup_accumulate": trainer.accumulate,
            "fit_images": len(trainer.train_loader.dataset),
            "select_images": len(trainer.test_loader.dataset),
            "fit_batches": len(trainer.train_loader),
            "warmup_batches": max(round(trainer.args.warmup_epochs * len(trainer.train_loader)), 100),
        }
        (self.run_dir / "r5a_optimizer.json").write_text(json.dumps(recipe, indent=2), encoding="utf-8")
        stem = trainer.model.model[0].conv.weight
        self.initial_norms = {band: float(stem[:, index].detach().norm()) for band, index in self.aux.items()}
        for model in (trainer.model, trainer.ema.ema):
            model.criterion = model.init_criterion()
            model.criterion.assigner.allow_cpu_fallback = False
        if self.inspect_assignments:
            trainer.model.criterion.assigner.register_forward_hook(self.sample_assignments)
        optimizer.register_step_post_hook(self.optimizer_step)

    def begin_epoch(self, trainer):
        import torch

        torch.cuda.reset_peak_memory_stats(trainer.device)
        self.assignment = {}
        self.gradient_norms = {}

    def optimizer_step(self, _optimizer, _args, _kwargs):
        self.updates += 1
        if self.aux and not self.gradient_norms:
            grad = self.state.model.model[0].conv.weight.grad.detach()
            self.gradient_norms = {band: float(grad[:, index].norm()) for band, index in self.aux.items()}

    def sample_assignments(self, _module, inputs, outputs):
        if not self.state.model.training:
            return
        boxes = inputs[4]
        if boxes.shape[1] <= self.assignment.get("max_targets_in_image", -1):
            return
        _, _, scores, foreground, target_indices = outputs
        anchors = foreground.numel()
        selected = foreground.bool()
        effective_small = 0
        if boxes.shape[1]:
            widths_heights = boxes[..., 2:] - boxes[..., :2]
            small = widths_heights.prod(-1) < 32 ** 2
            effective_small = int((selected & (scores.amax(dim=-1) > 0)
                                   & small.gather(1, target_indices.long())).sum())
        positives = int(selected.sum())
        self.assignment = {
            "max_targets_in_image": boxes.shape[1], "targets_in_batch": int(inputs[5].sum()),
            "positive_anchors": positives, "negative_anchors": anchors - positives,
            "effective_small_positive_anchors": effective_small,
        }

    def finish_epoch(self, trainer):
        import torch

        if not trainer.validator.training:
            return
        if not all(map(isfinite, trainer.metrics.values())):
            raise FloatingPointError(f"Non-finite Select metrics at epoch {trainer.epoch + 1}")
        stem = trainer.model.model[0].conv.weight.detach()
        row = {
            "epoch": trainer.epoch + 1, "fit_epoch_seconds": trainer.epoch_time,
            "gpu_allocated_mib": torch.cuda.memory_allocated(trainer.device) / 2 ** 20,
            "gpu_reserved_mib": torch.cuda.memory_reserved(trainer.device) / 2 ** 20,
            "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated(trainer.device) / 2 ** 20,
            "gpu_peak_reserved_mib": torch.cuda.max_memory_reserved(trainer.device) / 2 ** 20,
            "optimizer_updates": self.updates, "accumulate": trainer.accumulate,
            "learning_rates": trainer.lr, "train_loss": trainer.tloss.tolist(),
            "select_fitness": float(trainer.fitness),
            "initial_auxiliary_norms": self.initial_norms,
            "auxiliary_weight_norms": {band: float(stem[:, index].norm()) for band, index in self.aux.items()},
            "first_step_clipped_gradient_norms": self.gradient_norms,
            "assignment_sample": self.assignment,
        }
        with (self.run_dir / "r5a_epochs.jsonl").open("a", encoding="utf-8") as output:
            output.write(json.dumps(row, allow_nan=False) + "\n")
        print(f"R5A epoch={row['epoch']}/{trainer.epochs}, elapsed={row['fit_epoch_seconds']:.1f}s, "
              f"peak_reserved={row['gpu_peak_reserved_mib']:.0f} MiB, optimizer_updates={self.updates}", flush=True)


def main():
    config_bytes = CONFIG.read_bytes()
    config = json.loads(config_bytes)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=config["experiments"])
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--name", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--smoke-fit-epochs", type=int)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--inspect-checkpoint", type=Path)
    parser.add_argument("--deadline-utc", type=int)
    parser.add_argument("--stop-file", type=Path)
    args = parser.parse_args()
    recipe = config["training"]
    if not re.fullmatch(r"[a-zA-Z0-9-]+", args.name):
        parser.error("--name must be a single run-directory slug")
    if args.smoke_fit_epochs is not None and not 1 <= args.smoke_fit_epochs < recipe["epochs"]:
        parser.error("Smoke must stop after at least one complete Select-validated epoch and before the formal end")
    if args.deadline_utc is not None and (not args.stop_file or args.smoke_fit_epochs or args.preflight):
        parser.error("--deadline-utc requires a formal run with --stop-file")

    experiment = config["experiments"][args.experiment]
    if args.resume_checkpoint and args.inspect_checkpoint:
        parser.error("--resume-checkpoint and --inspect-checkpoint are mutually exclusive")
    if args.inspect_checkpoint and (args.preflight or args.smoke_fit_epochs):
        parser.error("--inspect-checkpoint cannot be combined with preflight or smoke mode")
    if args.resume_checkpoint and (args.preflight or args.smoke_fit_epochs or not args.stop_file):
        parser.error("--resume-checkpoint requires a formal run with stop file")
    try:
        splits, split_hash = read_split(args.manifest)
        weights = args.weights.resolve(strict=True)
        dataset = args.dataset.resolve(strict=True)
    except Exception as exc:
        raise RuntimeError(f"R5A_SHARED_INPUT: {exc}") from exc
    expected_hash = config["initial_checkpoint"]["sha256"]
    try:
        if digest(weights) != expected_hash:
            raise ValueError(f"unexpected pretrained checkpoint SHA256: {weights}")
    except Exception as exc:
        raise RuntimeError(f"R5A_SHARED_INPUT: {exc}") from exc

    config_hash = sha256(config_bytes).hexdigest()
    experiment = config["experiments"][args.experiment]
    if args.inspect_checkpoint:
        try:
            candidate = args.inspect_checkpoint.resolve(strict=True)
            expected = (TRAIN_PROJECT / args.name / "weights" / "last.pt").resolve()
            if candidate != expected:
                raise ValueError("checkpoint must be this run's weights/last.pt")
            result = inspect_resume_checkpoint(args.inspect_checkpoint, experiment_id=args.experiment,
                                               experiment=experiment, recipe=recipe,
                                               config_hash=config_hash, split_hash=split_hash)
            ensure_resume_best(args.inspect_checkpoint, experiment_id=args.experiment, experiment=experiment,
                               recipe=recipe, config_hash=config_hash, split_hash=split_hash, restore=False)
        except Exception as exc:
            print(f"R5A_CHECKPOINT_INVALID: {type(exc).__name__}: {exc}", flush=True)
            raise SystemExit(79)
        print("R5A_CHECKPOINT " + json.dumps(result, separators=(",", ":")), flush=True)
        return

    import torch
    from ultralytics import YOLO
    from ultralytics.engine import trainer
    from ultralytics.models.yolo.detect import DetectionTrainer

    if not args.preflight and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    if args.resume_checkpoint:
        checkpoint = args.resume_checkpoint.resolve(strict=True)
        expected_checkpoint = (TRAIN_PROJECT / args.name / "weights" / "last.pt").resolve()
        if checkpoint != expected_checkpoint:
            raise ValueError("checkpoint must be this run's weights/last.pt")
        info = inspect_resume_checkpoint(checkpoint, experiment_id=args.experiment, experiment=experiment,
                                         recipe=recipe, config_hash=config_hash, split_hash=split_hash)
        ensure_resume_best(checkpoint, experiment_id=args.experiment, experiment=experiment, recipe=recipe,
                           config_hash=config_hash, split_hash=split_hash, restore=True)
        run_dir = TRAIN_PROJECT / args.name
        provenance_path = run_dir / "r5a_provenance.json"
        if not provenance_path.is_file():
            raise ValueError("Resume run has no provenance record")
        record = json.loads(provenance_path.read_text(encoding="utf-8"))
        for key, value in {"experiment": args.experiment, "manifest_sha256": split_hash,
                           "config_sha256": config_hash, "training": recipe,
                           "configuration": experiment}.items():
            if record.get(key) != value:
                raise ValueError(f"Resume run provenance {key} does not match")
        try:
            data_file = validate_resume_data(run_dir, dataset, splits, experiment["modality"])
        except Exception as exc:
            raise RuntimeError(f"R5A_SHARED_INPUT: {exc}") from exc
        align_resume_logs(run_dir, info["completed_epochs"])
        yolo = YOLO(str(checkpoint))
        (run_dir / "r5a_resume_admitted.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    else:
        yolo = YOLO(str(weights))
        yolo.model, init_record = initialize(yolo.model, experiment)
        record = {
            "experiment": args.experiment, "manifest_sha256": split_hash,
            "config_sha256": config_hash, "initial_weights_sha256": expected_hash,
            "initial_weights_url": config["initial_checkpoint"]["url"],
            "torch_version": torch.__version__, "torch_cuda_version": torch.version.cuda,
            "training": recipe, "configuration": experiment,
            "initialization": init_record,
        }

    def prepare(run_dir):
        paths = {}
        for key in ("fit", "select"):
            paths[key] = run_dir / f"{key}-source.txt"
            paths[key].write_text("\n".join(splits[key]) + "\n", encoding="utf-8")
        try:
            return prepare_data(run_dir, dataset, args.manifest.parent, experiment["modality"],
                                train_list=paths["fit"], val_list=paths["select"])
        except Exception as exc:
            raise RuntimeError(f"R5A_SHARED_INPUT: {exc}") from exc

    if args.preflight:
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as path:
            prepare(Path(path))
        print(json.dumps({**record, "fit_images": len(splits["fit"]), "select_images": len(splits["select"])}, indent=2))
        return

    window = (partial(check_training_window, deadline=args.deadline_utc, stop_file=args.stop_file)
              if args.stop_file else None)
    if window is not None:
        window(None)
    run_dir = TRAIN_PROJECT / args.name
    if args.resume_checkpoint:
        if not run_dir.is_dir():
            raise ValueError(f"Resume run directory does not exist: {run_dir}")
    else:
        run_dir.mkdir(parents=True)
    if not args.resume_checkpoint:
        data_file = prepare(run_dir)
    if not args.resume_checkpoint:
        (run_dir / "r5a_provenance.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    measures = RunMeasures(run_dir, experiment["modality"], args.experiment in ("A0", "A1"))

    class R5ATrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            # The model is already initialized at the target shape with strict state mappings.
            return weights

        def save_model(self):
            """Atomically replace only R5-A last/best checkpoints and embed admission metadata."""
            import io
            import torch
            from ultralytics.utils.torch_utils import convert_optimizer_state_dict_to_fp16, unwrap_model

            payload = {
                "epoch": self.epoch, "best_fitness": self.best_fitness, "model": None,
                "ema": deepcopy(unwrap_model(self.ema.ema)).half(), "updates": self.ema.updates,
                "optimizer": convert_optimizer_state_dict_to_fp16(deepcopy(self.optimizer.state_dict())),
                "scaler": self.scaler.state_dict(), "train_args": vars(self.args),
                "train_metrics": {**self.metrics, **{"fitness": self.fitness}},
                "train_results": self.read_results_csv(),
                "r5a_resume": {"experiment": args.experiment, "seed": experiment["seed"],
                               "config_sha256": config_hash, "manifest_sha256": split_hash,
                               "training": recipe, "configuration": experiment},
            }
            buffer = io.BytesIO()
            torch.save(payload, buffer)
            serialized = buffer.getvalue()
            self.wdir.mkdir(parents=True, exist_ok=True)

            def atomic_write(destination):
                fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp", dir=self.wdir)
                try:
                    with os.fdopen(fd, "wb") as output:
                        output.write(serialized)
                        output.flush()
                        os.fsync(output.fileno())
                    os.replace(temporary, destination)
                finally:
                    if os.path.exists(temporary):
                        os.unlink(temporary)

            # last first: if interrupted between replacements, last remains the newest valid resume state.
            atomic_write(self.last)
            if self.best_fitness == self.fitness:
                atomic_write(self.best)

        def final_eval(self):
            """Keep optimizer state in full checkpoints; mark completion only after final validation."""
            from ultralytics.utils import LOGGER, RANK
            model = self.best if self.best.exists() else None
            if model and RANK in {-1, 0}:
                LOGGER.info(f"\nValidating {model}...")
                self.validator.args.plots = self.args.plots
                self.validator.args.compile = False
                self.metrics = self.validator(model=model)
                self.metrics.pop("fitness", None)
                self.run_callbacks("on_fit_epoch_end")

    for event, callback in (
        ("on_pretrain_routine_end", measures.start),
        ("on_train_epoch_start", disable_oom_retry),
        ("on_train_epoch_start", measures.begin_epoch),
        ("on_train_batch_end", check_loss),
        ("on_fit_epoch_end", measures.finish_epoch),
    ):
        yolo.add_callback(event, callback)
    if window is not None:
        for event in ("on_train_start", "on_train_batch_end", "on_val_batch_start", "on_fit_epoch_end"):
            yolo.add_callback(event, window)
    if args.smoke_fit_epochs:
        yolo.add_callback("on_fit_epoch_end",
                          partial(finish_fit_smoke, batch=recipe["batch"], epochs=args.smoke_fit_epochs))
    else:
        yolo.add_callback("on_fit_epoch_end", require_full_schedule)

    # Use the real Fit/Select smoke to validate CUDA AMP without downloading an unrelated model.
    check_amp = trainer.check_amp
    trainer.check_amp = lambda _model: True
    try:
        train_args = {"trainer": R5ATrainer, "data": str(data_file), "device": DEVICE,
                      "project": str(TRAIN_PROJECT), "name": args.name, "exist_ok": True,
                      "seed": experiment["seed"], **recipe}
        if args.resume_checkpoint:
            train_args["resume"] = True
        yolo.train(**train_args)
    except torch.cuda.OutOfMemoryError:
        import traceback

        traceback.print_exc()
        raise SystemExit(76)
    finally:
        trainer.check_amp = check_amp

    completed_epochs = yolo.trainer.epoch + 1
    expected_epochs = args.smoke_fit_epochs or recipe["epochs"]
    if completed_epochs != expected_epochs or not yolo.trainer.scaler.is_enabled():
        raise RuntimeError(f"Expected {expected_epochs} Select-validated AMP epochs, got {completed_epochs}")
    result = {
        "experiment": args.experiment, "manifest_sha256": split_hash, "config_sha256": record["config_sha256"],
        "completed_epochs": completed_epochs, "checkpoint_sha256": digest(run_dir / "weights/best.pt"),
    }
    marker = "r5a_smoke.json" if args.smoke_fit_epochs else "r5a_complete.json"
    (run_dir / marker).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
