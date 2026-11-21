"""Short, read-only Windows benchmark for RGBDT YOLO training data loading."""

import argparse
from copy import deepcopy
from datetime import datetime
import json
import os
from pathlib import Path
import statistics
import sys
import time

import torch
import yaml
from PIL import Image

from multimodal_config import ROOT
from ultralytics.data import dataset as dataset_module
from ultralytics.data.build import build_dataloader
from ultralytics.data.utils import IMG_FORMATS, get_hash, img2label_paths, load_dataset_cache_file
from ultralytics.engine.trainer import ModelEMA
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.utils import DEFAULT_CFG_DICT
from ultralytics.utils.torch_utils import autocast


FORMAL_RUN = ROOT / "runs/rgbdt/rgbdt-50epoch"
DATA_CONFIG = ROOT / "ultralytics/cfg/datasets/splits/multimodal_70_30.yaml"
IMAGE_SIZE = 1024
BATCH_SIZE = 8
BASELINE_TRAIN_SECONDS = 383


def validate_label_cache(split_data):
    """Record whether the existing label cache matches the training split."""
    train_list = Path(split_data["train"])
    images = sorted(
        line.replace("/", os.sep)
        for line in train_list.read_text(encoding="utf-8").splitlines()
        if line and Path(line).suffix[1:].lower() in IMG_FORMATS
    )
    if len(images) != 1400:
        raise RuntimeError(f"Expected the existing 1,400-image training split, found {len(images)}")
    labels = img2label_paths(images)
    cache_path = Path(labels[0]).parent.with_suffix(".cache")
    try:
        cache = load_dataset_cache_file(cache_path)
        matches = cache.get("version") == dataset_module.DATASET_CACHE_VERSION and cache.get("hash") == get_hash(labels + images)
        cached_count = cache.get("results", (0, 0, 0, 0, 0))[-1]
    except (OSError, ValueError, EOFError, KeyError):
        matches, cached_count = False, 0
    attrs = cache_path.stat()
    return cache_path, attrs.st_mtime_ns, attrs.st_size, matches, cached_count


def percentile(values, fraction):
    ordered = sorted(values)
    index = min(round((len(ordered) - 1) * fraction), len(ordered) - 1)
    return ordered[index]


def benchmark_setting(trainer, workers, warmup, measured, cache_path, cache_scan_results):
    cache_before = (cache_path.stat().st_mtime_ns, cache_path.stat().st_size)
    torch.cuda.reset_peak_memory_stats()
    trainer.args.workers = workers
    dataset = trainer.build_dataset(trainer.data["train"], mode="train", batch=BATCH_SIZE)
    if len(dataset) != 1400:
        raise RuntimeError(f"Expected 1,400 training samples, found {len(dataset)}")
    scan_result = cache_scan_results.get(str(cache_path).casefold())
    if scan_result and (scan_result[3] != 0 or scan_result[4] != 1400):
        raise RuntimeError(f"Read-only training label scan found corrupt or missing images: {scan_result}")
    loader = build_dataloader(dataset, batch=BATCH_SIZE, workers=workers, shuffle=True, rank=-1)
    trainer.train_loader = loader
    iterator = iter(loader)
    wait_times = []
    compute_wall_times = []
    gpu_times = []
    decode_count = 0
    decode_seconds = 0.0
    warmup_decode_count = 0
    warmup_decode_seconds = 0.0
    original_imread = None

    if workers == 0:
        import cv2

        original_imread = cv2.imread

        def timed_imread(*args, **kwargs):
            nonlocal decode_count, decode_seconds
            started = time.perf_counter()
            try:
                return original_imread(*args, **kwargs)
            finally:
                decode_count += 1
                decode_seconds += time.perf_counter() - started

        cv2.imread = timed_imread

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    total_steps = warmup + measured
    print(f"workers={workers}: dataset ready, warming up {warmup} batches", flush=True)
    try:
        for step in range(total_steps):
            torch.cuda.synchronize()
            wait_start = time.perf_counter()
            batch = next(iterator)
            wait_time = time.perf_counter() - wait_start

            compute_start = time.perf_counter()
            start_event.record()
            batch = trainer.preprocess_batch(batch)
            with autocast(enabled=True):
                loss, _ = trainer.model(batch)
                loss = loss.sum()
            trainer.scaler.scale(loss).backward()
            trainer.optimizer_step()
            end_event.record()
            torch.cuda.synchronize()
            compute_wall = time.perf_counter() - compute_start
            gpu_time = start_event.elapsed_time(end_event) / 1000.0

            if step >= warmup:
                wait_times.append(wait_time)
                compute_wall_times.append(compute_wall)
                gpu_times.append(gpu_time)
            elif step + 1 == warmup:
                warmup_decode_count = decode_count
                warmup_decode_seconds = decode_seconds
            if (step + 1) % 5 == 0 or step + 1 == total_steps:
                print(f"workers={workers}: batch {step + 1}/{total_steps}", flush=True)
    finally:
        if original_imread is not None:
            cv2.imread = original_imread
        del trainer.train_loader
        del iterator
        del loader
        del dataset
        trainer.train_loader = None
        try:
            torch.cuda.synchronize()
        except torch.cuda.OutOfMemoryError:
            trainer.optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()

    if (cache_path.stat().st_mtime_ns, cache_path.stat().st_size) != cache_before:
        raise RuntimeError("The dataset label cache changed during the benchmark")

    wait_total = sum(wait_times)
    compute_total = sum(compute_wall_times)
    step_total = wait_total + compute_total
    return {
        "workers": workers,
        "warmup_batches": warmup,
        "measured_batches": measured,
        "loader_wait_median_ms": statistics.median(wait_times) * 1000,
        "loader_wait_mean_ms": statistics.mean(wait_times) * 1000,
        "compute_wall_median_ms": statistics.median(compute_wall_times) * 1000,
        "compute_wall_mean_ms": statistics.mean(compute_wall_times) * 1000,
        "cuda_event_median_ms": statistics.median(gpu_times) * 1000,
        "cuda_event_mean_ms": statistics.mean(gpu_times) * 1000,
        "data_wait_percent": wait_total / step_total * 100,
        "estimated_batch_seconds": step_total / measured,
        "estimated_train_epoch_seconds": step_total / measured * 175,
        "estimated_seconds_saved_vs_observed_epoch": BASELINE_TRAIN_SECONDS - step_total / measured * 175,
        "decode_calls": decode_count - warmup_decode_count if workers == 0 else None,
        "decode_seconds": decode_seconds - warmup_decode_seconds if workers == 0 else None,
        "peak_cuda_memory_mib": torch.cuda.max_memory_allocated() / 1024**2,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--steps", type=int, default=18)
    args = parser.parse_args()
    if args.warmup < 1 or args.steps < 8:
        parser.error("Use at least one warmup and eight measured batches")
    if not torch.cuda.is_available():
        raise RuntimeError("The Windows CUDA device is unavailable")

    formal_args = yaml.safe_load((FORMAL_RUN / "args.yaml").read_text(encoding="utf-8"))
    split_data = yaml.safe_load(DATA_CONFIG.read_text(encoding="utf-8"))
    cache_path, cache_mtime, cache_size, cache_matches, cached_count = validate_label_cache(split_data)
    print(
        f"Existing label cache matches 1,400-image train split: {cache_matches} "
        f"(cached entries: {cached_count}); the benchmark keeps any refreshed cache in memory.",
        flush=True,
    )
    args_override = {key: value for key, value in formal_args.items() if key in DEFAULT_CFG_DICT}
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    args_override.update(
        data=str(DATA_CONFIG),
        model=str(ROOT / "ultralytics/cfg/models/multimodal/rgbdt-fusion-yolo11.yaml"),
        project=str(ROOT / "runs/diagnostics/workers"),
        name=stamp,
        save_dir=None,
        exist_ok=False,
        epochs=50,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        workers=0,
        amp=True,
        pretrained=False,
        device="0",
        fraction=1.0,
        cache=False,
        plots=False,
    )
    trainer = DetectionTrainer(overrides=args_override)
    trainer.model = trainer.get_model(cfg=trainer.args.model, weights=None, verbose=False).to(trainer.device)
    trainer.set_model_attributes()
    trainer.model.train()
    trainer.batch_size = BATCH_SIZE
    trainer.stride = max(int(trainer.model.stride.max()), 32)
    trainer.scaler = torch.amp.GradScaler("cuda", enabled=True)
    trainer.ema = ModelEMA(trainer.model)
    trainer.optimizer = trainer.build_optimizer(
        trainer.model,
        name=trainer.args.optimizer,
        lr=trainer.args.lr0,
        momentum=trainer.args.momentum,
        decay=trainer.args.weight_decay,
        iterations=175 * 50,
    )
    trainer.optimizer.zero_grad()

    original_cache_writer = dataset_module.save_dataset_cache_file
    original_cache_loader = dataset_module.load_dataset_cache_file
    original_pil_save = Image.Image.save
    memory_caches = {}
    cache_scan_results = {}

    def load_memory_cache(path):
        key = str(Path(path).resolve()).casefold()
        if key in memory_caches:
            return deepcopy(memory_caches[key])
        return original_cache_loader(path)

    def keep_cache_in_memory(_prefix, path, cache, version):
        key = str(Path(path).resolve()).casefold()
        cache["version"] = version
        memory_caches[key] = deepcopy(cache)
        cache_scan_results[key] = tuple(cache["results"])

    def guarded_pil_save(image, fp, *save_args, **save_kwargs):
        if isinstance(fp, (str, os.PathLike)) and Path(fp).resolve().is_relative_to(ROOT / "datasets"):
            raise RuntimeError(f"Benchmark blocked an attempted dataset image rewrite: {fp}")
        return original_pil_save(image, fp, *save_args, **save_kwargs)

    dataset_module.save_dataset_cache_file = keep_cache_in_memory
    dataset_module.load_dataset_cache_file = load_memory_cache
    Image.Image.save = guarded_pil_save
    try:
        results = []
        for workers in (0, 2, 4):
            result = benchmark_setting(trainer, workers, args.warmup, args.steps, cache_path, cache_scan_results)
            results.append(result)
            output = Path(trainer.save_dir) / "worker-benchmark.json"
            output.write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(json.dumps(result, indent=2), flush=True)

        by_workers = {result["workers"]: result for result in results}
        if by_workers[4]["estimated_batch_seconds"] < by_workers[2]["estimated_batch_seconds"] * 0.90:
            print("workers=4 is at least 10% faster than workers=2; measuring workers=8", flush=True)
            try:
                result = benchmark_setting(trainer, 8, args.warmup, args.steps, cache_path, cache_scan_results)
            except torch.cuda.OutOfMemoryError:
                result = {"workers": 8, "error": "CUDA out of memory during the short benchmark"}
                results.append(result)
                output = Path(trainer.save_dir) / "worker-benchmark.json"
                output.write_text(json.dumps(results, indent=2), encoding="utf-8")
                print(json.dumps(result), flush=True)
                print("Stopping further worker tests after CUDA out of memory.", flush=True)
            else:
                results.append(result)
                output = Path(trainer.save_dir) / "worker-benchmark.json"
                output.write_text(json.dumps(results, indent=2), encoding="utf-8")
                print(json.dumps(result, indent=2), flush=True)
    finally:
        dataset_module.save_dataset_cache_file = original_cache_writer
        dataset_module.load_dataset_cache_file = original_cache_loader
        Image.Image.save = original_pil_save

    if (cache_path.stat().st_mtime_ns, cache_path.stat().st_size) != (cache_mtime, cache_size):
        raise RuntimeError(f"Dataset label cache changed during the benchmark: {cache_path}")

    output = Path(trainer.save_dir) / "worker-benchmark.json"
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Results saved to {output}", flush=True)
    print("Observed formal epoch-1 training time: 383 seconds, validation: 83 seconds", flush=True)


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    main()
