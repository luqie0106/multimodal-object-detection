"""Train and export one NMS-free RT-DETR-L route for the frozen MMD split."""

import argparse
import csv
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from time import perf_counter

from e05_competition_eval import Box, CLASSES, read_labels, score_competition, top_predictions
from make_results_zip import check_archive, write_archive
from multimodal_config import ROOT, TRAIN_PROJECT
from r4b_collect_candidates import digest, inputs, save_candidates
from train_bt import atomic_write, check_loss, disable_oom_retry, prepare_data, save_resumable_checkpoint, verify_split


WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/rtdetr-l.pt"
SPLIT = ROOT / ".e02-split"
EPOCHS = 100
SIZE = 640
FIT = {
    "epochs": EPOCHS, "imgsz": SIZE, "batch": 1, "nbs": 16, "workers": 2, "optimizer": "AdamW",
    "lr0": 0.0001, "lrf": 0.1, "cos_lr": False, "warmup_epochs": 3.0, "warmup_bias_lr": 0.0,
    "amp": False, "deterministic": False, "mosaic": 0.0, "close_mosaic": 0, "rect": False,
    "val": False, "patience": 0, "seed": 0, "time": None, "plots": False, "save": True,
}
PREDICT = {"imgsz": SIZE, "conf": 0.001, "max_det": 300, "batch": 1, "half": False, "rect": False}


def write_record(path, value):
    atomic_write(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def stop_requested(path):
    if path is not None and path.is_file():
        print("R7 RT-DETR stopped at a work boundary", flush=True)
        raise SystemExit(75)


def initialize(weights):
    checkpoint = weights.resolve(strict=True)  # Fail locally before importing a loader that could fetch weights.
    from ultralytics import RTDETR
    from ultralytics.nn.modules import RTDETRDecoder

    model = RTDETR(str(checkpoint))
    has_rtdetr_decoder = any(isinstance(layer, RTDETRDecoder) for layer in model.model.modules())
    if not has_rtdetr_decoder or len(model.names) != 80:
        raise ValueError("Expected an official 80-class RT-DETR checkpoint with an RT-DETR decoder")
    return model


def provenance(args, run):
    verify_split(SPLIT)
    data = run / "data"
    counts = {name: len((data / f"{name}.txt").read_text().splitlines()) for name in ("train", "val")}
    if counts != {"train": 1400, "val": 600}:
        raise ValueError(f"Expected the frozen 1400/600 split, got {counts}")
    return {
        "run": args.name, "planned_epochs": EPOCHS, "train_images": 1400, "validation_images": 600,
        "dataset": str(args.dataset.resolve(strict=True)), "initial_weights_sha256": digest(args.weights),
        "split_sha256": {name: digest(data / name) for name in ("data.yaml", "train.txt", "val.txt")},
    }


def inspect_checkpoint(args, run, *, repair_log=False, complete=False):
    import torch

    path = run / "weights/last.pt"
    ckpt = torch.load(path.resolve(strict=True), map_location="cpu", weights_only=False)
    identity = provenance(args, run)
    train_args = ckpt["train_args"]
    completed = ckpt["epoch"] + 1
    if (ckpt["r7_rtdetr"] != identity or any(train_args.get(key) != value for key, value in FIT.items())
            or Path(train_args["save_dir"]).resolve() != run or Path(train_args["data"]).resolve() != run / "data/data.yaml"
            or (completed != EPOCHS if complete else not 1 <= completed < EPOCHS)):
        raise ValueError("RT-DETR checkpoint identity, epoch or recipe differs")
    if (not ckpt["optimizer"]["state"] or not ckpt["optimizer"]["param_groups"]
            or bool(ckpt["scaler"]) != FIT["amp"] or not 0 < ckpt["optimizer_updates"] == ckpt["updates"]
            or not all(t.isfinite().all().item() for t in ckpt["ema"].state_dict().values())):
        raise ValueError("RT-DETR checkpoint optimizer/EMA state is incomplete or non-finite")
    csv_path = run / "results.csv"
    lines = csv_path.read_bytes().splitlines(keepends=True)
    rows = list(csv.DictReader(line.decode("utf-8") for line in lines[:completed + 1]))
    if ([int(row["epoch"]) for row in rows] != list(range(1, completed + 1))
            or int(rows[-1]["rtdetr/updates"]) != ckpt["updates"]):
        raise ValueError("RT-DETR committed epoch log differs from checkpoint")
    elapsed = float(rows[-1]["time"])
    if not isfinite(elapsed) or elapsed < 0:
        raise ValueError("RT-DETR checkpoint has invalid elapsed fit time")
    if repair_log and len(lines) > completed + 1:
        atomic_write(csv_path, b"".join(lines[:completed + 1]))
    return {
        **identity, "completed_epochs": completed, "path": str(path), "checkpoint_sha256": digest(path),
        "updates": ckpt["updates"], "optimizer_updates": ckpt["optimizer_updates"], "elapsed_seconds": elapsed,
        "lrs": [group["lr"] for group in ckpt["optimizer"]["param_groups"]],
    }


def fit(args, run):
    import torch
    from ultralytics import RTDETR
    from ultralytics.models.rtdetr.train import RTDETRTrainer

    stop_requested(args.stop_file)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if args.resume:
        saved = inspect_checkpoint(args, run, repair_log=True)
        identity = provenance(args, run)
        model = RTDETR(saved["path"])
        if args.interrupt_after_epoch and args.interrupt_after_epoch <= saved["completed_epochs"]:
            raise ValueError("Recovery smoke must advance beyond the saved epoch")
    else:
        saved = None
        model = initialize(args.weights)
        run.mkdir(parents=True)
        prepare_data(run, args.dataset.resolve(strict=True), SPLIT, "rgb")
        identity = provenance(args, run)
        write_record(run / "r7_rtdetr_provenance.json", {
            **identity, "weights_url": WEIGHTS_URL, "pretraining": "COCO", "fit": FIT,
            "checkpoint_license": model.ckpt.get("license"), "checkpoint_version": model.ckpt.get("version"),
            "selection": "last.pt at registered epoch 100",
        })

    class CandidateTrainer(RTDETRTrainer):
        def _setup_train(self):
            super()._setup_train()
            lrs = [group["lr"] for group in self.optimizer.param_groups]
            if self.scaler.is_enabled() != FIT["amp"] or self.batch_size != FIT["batch"] or self.epochs != EPOCHS or self.args.time is not None:
                raise RuntimeError("RT-DETR must use the registered AMP mode, batch and untimed schedule")
            if saved:
                if (self.start_epoch != saved["completed_epochs"] or self.scheduler.last_epoch != self.start_epoch - 1
                        or self.ema.updates != saved["updates"] or lrs != saved["lrs"] or not self.optimizer.state):
                    raise RuntimeError("RT-DETR resume did not restore optimizer, LR schedule, epoch and EMA")
                self.add_callback("on_train_start", self.restore_elapsed)
            print("R7_RTDETR_START " + json.dumps({"start_epoch": self.start_epoch + 1, "updates": self.ema.updates,
                                                   "planned_epochs": self.epochs, "lrs": lrs}), flush=True)

        def restore_elapsed(self, trainer):
            trainer.train_time_start -= saved["elapsed_seconds"]

        def save_metrics(self, metrics):
            super().save_metrics({**metrics, "rtdetr/updates": self.ema.updates})

        def save_model(self):
            # EMA updates are counted per optimizer.step() call; with AMP the scaler may skip a step, so this equals
            # attempted (not applied) optimizer steps. The recipe, not this count, is what resume must reproduce.
            save_resumable_checkpoint(self, {"r7_rtdetr": identity, "optimizer_updates": self.ema.updates})

        def final_eval(self):
            """The final training epoch already validates on H600. Keep the chosen last.pt intact."""

    def end_epoch(trainer):
        epoch = trainer.epoch + 1
        print(f"R7 RT-DETR epoch={epoch}/{EPOCHS} wall={trainer.epoch_time:.1f}s "
              f"peak_reserved={torch.cuda.max_memory_reserved(trainer.device) / 2**20:.0f} MiB", flush=True)
        if epoch == args.interrupt_after_epoch:
            raise SystemExit(75)
        if epoch < EPOCHS:
            stop_requested(args.stop_file)
            if trainer.stop:
                raise RuntimeError("RT-DETR stopped before the registered schedule finished")

    model.add_callback("on_train_epoch_start", disable_oom_retry)
    model.add_callback("on_train_batch_end", check_loss)
    for event in ("on_train_start", "on_train_batch_start", "on_val_batch_start"):
        model.add_callback(event, lambda _: stop_requested(args.stop_file))
    model.add_callback("on_fit_epoch_end", end_epoch)
    engine_trainer = original_check_amp = None
    if FIT["amp"]:
        # The generic AMP probe downloads a model and fails offline; AMP is verified by the registered Smoke instead.
        from ultralytics.engine import trainer as engine_trainer

        original_check_amp = engine_trainer.check_amp
        engine_trainer.check_amp = lambda _model: True
    try:
        if saved:
            model.train(trainer=CandidateTrainer, resume=True)
        else:
            model.train(trainer=CandidateTrainer, data=str(run / "data/data.yaml"), project=str(TRAIN_PROJECT),
                        name=args.name, exist_ok=True, device="0", **FIT)
    except torch.cuda.OutOfMemoryError:
        import traceback

        traceback.print_exc()
        raise SystemExit(76)
    finally:
        if engine_trainer is not None:
            engine_trainer.check_amp = original_check_amp
    completed = inspect_checkpoint(args, run, complete=True)
    write_record(run / "r7_rtdetr_complete.json", completed)


def candidate_box(category, xyxy, confidence):
    """Clip scale-filled RT-DETR corners in original normalized coordinates."""
    if not all(map(isfinite, (*xyxy, confidence))) or not 0 <= confidence <= 1 or not 0 <= category < len(CLASSES):
        raise ValueError("Invalid RT-DETR query output")
    x1, y1, x2, y2 = (min(1.0, max(0.0, x)) for x in xyxy)
    if x2 > x1 and y2 > y1:
        return Box(category, ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1), confidence)


def collect(args, run):
    from ultralytics import RTDETR

    checkpoint = inspect_checkpoint(args, run, complete=not args.smoke_preview)
    if not args.smoke_preview:
        done = json.loads((run / "r7_rtdetr_complete.json").read_bytes())
        if done != checkpoint:
            raise ValueError("Completed RT-DETR checkpoint differs from the completion marker")
    elif checkpoint["completed_epochs"] != 2:
        raise ValueError("Smoke preview requires the resumed epoch-2 checkpoint")
    dataset = args.dataset if args.scope == "holdout" else args.test_dataset
    images, image_hash = inputs(args.scope, dataset)
    if args.smoke_preview:
        images = images[::25]
        image_hash = sha256("".join(f"{image.relative_to(dataset).as_posix()}\n" for image in images).encode()).hexdigest()
    cache = args.output / "candidates.json.gz"
    archive = args.output / "results.zip"
    report_path = args.output / "report.json"
    identity = {
        "protocol": "r7-rtdetr-candidates-v1", "scope": args.scope, "preview": args.smoke_preview,
        "images": len(images), "image_stems": [image.stem for image in images], "image_list_sha256": image_hash,
        "checkpoint_sha256": checkpoint["checkpoint_sha256"], "collector_sha256": digest(Path(__file__)),
        "classes": list(CLASSES), "prediction_options": PREDICT, "nms": False,
    }
    if args.output.exists():
        existing = json.loads(report_path.read_bytes())
        if (any(existing.get(key) != value for key, value in identity.items())
                or digest(cache) != existing["candidate_sha256"] or digest(archive) != existing["archive_sha256"]):
            raise ValueError(f"Existing RT-DETR export differs from the requested route: {args.output}")
        print(f"Verified and reused RT-DETR export: {args.output}", flush=True)
        return
    model = RTDETR(checkpoint["path"])
    if model.names != dict(enumerate(CLASSES)):
        raise ValueError("RT-DETR checkpoint class IDs differ from the 12 official classes")
    start = perf_counter()
    predictions = {}
    for index, image in enumerate(images, 1):
        stop_requested(args.stop_file)
        result = model.predict(str(image), device="0", save=False, verbose=False, **PREDICT)[0]
        if Path(result.path).stem != image.stem:
            raise ValueError(f"RT-DETR returned a mismatched result for {image}")
        predictions[image.stem] = [box for category, coords, conf in zip(
            result.boxes.cls.tolist(), result.boxes.xyxyn.tolist(), result.boxes.conf.tolist()
        ) if (box := candidate_box(int(category), coords, conf)) is not None]
        if index % 100 == 0:
            print(f"R7 RT-DETR export {index}/{len(images)}", flush=True)
    if not any(predictions.values()):
        raise ValueError("RT-DETR returned no valid candidates across this image set")
    args.output.mkdir(parents=True, exist_ok=False)
    save_candidates(cache, predictions)
    write_archive({stem: top_predictions(boxes) for stem, boxes in predictions.items()}, archive)
    submitted = check_archive(archive, predictions)
    report = {
        **identity,
        "candidate_sha256": digest(cache), "archive_sha256": digest(archive),
        "seconds": perf_counter() - start,
    }
    if args.scope == "holdout" and not args.smoke_preview:
        truth = {stem: read_labels(dataset / "labels" / f"{stem}.txt")[0] for stem in predictions}
        report["competition_score"] = score_competition(truth, submitted)
        print(f"RT-DETR H600 mAP50-95={report['competition_score']['mAP50-95']:.6f}", flush=True)
    write_record(report_path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "fit", "inspect", "collect"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/Train2000"))
    parser.add_argument("--test-dataset", type=Path, default=Path("datasets/Test1000"))
    parser.add_argument("--weights", type=Path, default=Path("weights/pretrained/rtdetr-l.pt"))
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--interrupt-after-epoch", type=int, choices=(1, 2))
    parser.add_argument("--scope", choices=("holdout", "test"), default="holdout")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke-preview", action="store_true")
    args = parser.parse_args()
    if args.name != Path(args.name).name or args.name in (".", ".."):
        parser.error("--name must be one run-directory name")
    if args.mode == "collect" and (args.output is None or (args.smoke_preview and args.scope != "holdout")):
        parser.error("Collect requires --output; smoke preview uses H600 only")
    run = (TRAIN_PROJECT / args.name).resolve()
    if args.mode == "preflight":
        import scipy
        import torch
        import ultralytics

        model = initialize(args.weights)
        print(json.dumps({"weights_url": WEIGHTS_URL, "weights_sha256": digest(args.weights),
                          "weights_version": model.ckpt.get("version"), "weights_license": model.ckpt.get("license"),
                          "model_classes": len(model.names), "torch": torch.__version__, "scipy": scipy.__version__,
                          "ultralytics": ultralytics.__file__, "cuda": torch.cuda.is_available()}), flush=True)
    elif args.mode == "inspect":
        try:
            print("R7_RTDETR_CHECKPOINT " + json.dumps(inspect_checkpoint(args, run)), flush=True)
        except Exception as error:
            import sys

            print(f"RT-DETR checkpoint invalid: {error}", file=sys.stderr, flush=True)
            raise SystemExit(79) from error
    elif args.mode == "fit":
        fit(args, run)
    else:
        collect(args, run)


if __name__ == "__main__":
    main()
