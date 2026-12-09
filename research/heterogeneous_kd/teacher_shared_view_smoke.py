#!/usr/bin/env python3
"""Two-image shared-view teacher response smoke for exact preprocessing parity."""
from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import types

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

ROOT = Path("/home/luqie/projects/mmd")
N_IMAGES = 2
MAX_WALL_SECONDS = 14.0
MAX_CUDA_EVENT_SECONDS = 15.0
EXPECTED_NAMES = ["shuming_1344_00000167.png", "003299.png"]
CLASSES = ["person", "boat", "animal", "seat", "sign", "bicycle", "car",
           "ball", "light", "garbage can", "uav", "tricycle"]
LT_CKPT_SHA = "348aa4ad93ef6cababcab583367060dfc5017ace8be4068b5df5f9a26389dcfe"
C4_CKPT_SHA = "ce9127da2f044c1d6c0602391f1267d1abe604c5b0be99f141c9cb838175d12c"
LT_RUNTIME_SHA = "2b9dff0264ad87b6ddac2d6e5fb560d0105b34346481743ff9ee5c3cb5d371b8"
C4_RUNTIME_SHA = "007175240c0d2949bc8a9450002f6ced6f0a960212ead71a886bd04b06a746d7"
C4_CONFIG_SHA = "326e0cb7df6681793b999a47211ff915eb7a5a757f491bbc13a8f2e8040eb11d"
C4_ARCHIVE_SHA = "dd55f0a9f15cae0d72c0a65ac0a370ef652099b51fd52beba477c664c68223b5"
TRAIN_MANIFEST_SHA = "c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694"


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def resource_preflight() -> dict:
    values = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(("MemAvailable:", "SwapFree:")):
            fields = line.split()
            values[fields[0].rstrip(":").lower() + "_kib"] = int(fields[1])
    psi = Path("/proc/pressure/memory").read_text().strip().splitlines()
    some = next(line for line in psi if line.startswith("some "))
    avg10 = float(next(x.split("=", 1)[1] for x in some.split() if x.startswith("avg10=")))
    if values.get("memavailable_kib", 0) < 6 * 1024 * 1024 or avg10 > 1.0:
        raise RuntimeError(f"Host memory admission failed: {values}, {psi}")
    return {"meminfo": values, "memory_psi": psi,
            "mem_available_min_kib": 6 * 1024 * 1024, "psi_avg10_max": 1.0}


def fixed_train_images() -> tuple[list[dict], Path, str]:
    manifest_path = ROOT / "runs/data/mmd-r11-coco/train.json"
    if sha_file(manifest_path) != TRAIN_MANIFEST_SHA:
        raise ValueError("Frozen Train1400 manifest SHA mismatch")
    data = json.loads(manifest_path.read_text())
    images = data.get("images", [])
    if len(images) != 1400:
        raise ValueError(f"Expected Train1400, found {len(images)} image records")
    selected = images[:N_IMAGES]
    names = [item["file_name"] for item in selected]
    if names != EXPECTED_NAMES:
        raise ValueError(f"Frozen first-two manifest order changed: {names}")
    image_root = ROOT / "datasets/Train2000/visible"
    for name in names:
        if not (image_root / name).is_file():
            raise FileNotFoundError(image_root / name)
    return selected, image_root, sha_file(manifest_path)


def make_shared_views(images: list[dict], image_root: Path) -> tuple[list[dict], object]:
    import numpy as np
    import torch
    from PIL import Image
    import torchvision.transforms.functional as F
    from torchvision.transforms import InterpolationMode

    views = []
    rgb_uint8 = []
    unit_float = []
    for item in images:
        path = image_root / item["file_name"]
        raw_hash = sha_file(path)
        with Image.open(path) as source:
            dimensions = list(source.size)
            resized = F.resize(source.convert("RGB"), [1024, 1024],
                               interpolation=InterpolationMode.BILINEAR)
            rgb = np.asarray(resized, dtype=np.uint8).copy()
        canonical_hash = sha_bytes(rgb.tobytes(order="C"))
        unit_hwc = rgb.astype(np.float32) / np.float32(255.0)
        chw = np.ascontiguousarray(unit_hwc.transpose(2, 0, 1))
        unit_hash = sha_bytes(chw.tobytes(order="C"))
        rgb_uint8.append(rgb)
        unit_float.append(torch.from_numpy(chw))
        views.append({"image_name": item["file_name"], "original_dimensions": dimensions,
                      "original_image_sha256": raw_hash,
                      "canonical_rgb_uint8_sha256": canonical_hash,
                      "unit_rgb_chw_f32_sha256": unit_hash})
    return views, (np.stack(rgb_uint8), torch.stack(unit_float))


def save_response_cache(out: Path, teacher: str, views: list[dict], rgb_uint8,
                        logits, probabilities, boxes) -> dict:
    import numpy as np
    model_dir = out / teacher
    model_dir.mkdir(parents=True, exist_ok=False)
    path = model_dir / f"{teacher.lower()}_train2_responses.npz"
    ordinals = np.broadcast_to(np.arange(300, dtype=np.int16), (N_IMAGES, 300)).copy()
    with path.open("wb") as stream:
        np.savez_compressed(stream,
                            class_logits=np.stack(logits).astype(np.float32),
                            class_probabilities=np.stack(probabilities).astype(np.float32),
                            boxes_cxcywh=np.stack(boxes).astype(np.float32),
                            query_id=ordinals,
                            image_names=np.asarray([v["image_name"] for v in views], dtype="U128"),
                            canonical_rgb_sha256=np.asarray(
                                [v["canonical_rgb_uint8_sha256"] for v in views], dtype="U64"))
    with np.load(path, allow_pickle=False) as saved:
        if not np.isfinite(saved["class_logits"]).all():
            raise RuntimeError(f"Nonfinite logits saved in {path}")
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha_file(path),
            "tensor_shapes": {"class_logits": [N_IMAGES, 300, 12],
                              "class_probabilities": [N_IMAGES, 300, 12],
                              "boxes_cxcywh": [N_IMAGES, 300, 4],
                              "query_id": [N_IMAGES, 300]},
            "class_order": CLASSES,
            "query_id_contract": "ordinal 0..299 in raw model output order"}


def run_lt(out: Path, views: list[dict], rgb_uint8, unit_cpu, unit_cuda,
           total_start: float) -> dict:
    import numpy as np
    import torch
    from lightly_train._task_models.task_model_helpers import load_model

    checkpoint = Path("/mnt/mmdtraining/r45-large-1616-01/formal/native/exported_models/exported_last.pt")
    runtime = ROOT / "research/r45/runtime.py"
    if sha_file(checkpoint) != LT_CKPT_SHA or sha_file(runtime) != LT_RUNTIME_SHA:
        raise ValueError("LT checkpoint or pinned export runtime SHA mismatch")
    model_start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    model = load_model(str(checkpoint), device="cuda").eval()
    if list(model.classes.values()) != CLASSES:
        raise ValueError("LT class order mismatch")
    norm = model.image_normalize
    mean = torch.tensor(norm["mean"], device="cuda")[:, None, None]
    std = torch.tensor(norm["std"], device="cuda")[:, None, None]
    logits, probabilities, boxes, device_ms = [], [], [], []
    with torch.inference_mode():
        for index, view in enumerate(views):
            if time.monotonic() - total_start >= MAX_WALL_SECONDS:
                raise TimeoutError("Shared-view 14-second total wall cap reached before LT completed")
            if sha_bytes(rgb_uint8[index].tobytes(order="C")) != view["canonical_rgb_uint8_sha256"]:
                raise RuntimeError("LT canonical RGB uint8 hash changed")
            if sha_bytes(unit_cpu[index].numpy().tobytes(order="C")) != view["unit_rgb_chw_f32_sha256"]:
                raise RuntimeError("LT pre-normalization unit tensor hash changed")
            tensor = ((unit_cuda[index] - mean) / std)[None]
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            raw = model(tensor)
            if tuple(raw.logits.shape) != (1, 300, 12) or tuple(raw.boxes.shape) != (1, 300, 4):
                raise RuntimeError("LT raw output shape mismatch")
            if not torch.isfinite(raw.logits).all() or not torch.isfinite(raw.boxes).all():
                raise RuntimeError("LT output nonfinite")
            probability = raw.logits.sigmoid()
            end_event.record(); torch.cuda.synchronize()
            device_ms.append(float(start_event.elapsed_time(end_event)))
            logits.append(raw.logits[0].float().cpu().numpy())
            probabilities.append(probability[0].float().cpu().numpy())
            boxes.append(raw.boxes[0].float().cpu().numpy())
    cache = save_response_cache(out, "LT", views, rgb_uint8, logits, probabilities, boxes)
    result = {"teacher": "LT-DETR ConvNeXt Large fixed Final72",
              "checkpoint_sha256": LT_CKPT_SHA, "runtime_sha256": LT_RUNTIME_SHA,
              "precision": "FP32", "input_normalization": "model.image_normalize mean/std",
              "load_and_export_wall_seconds": time.monotonic() - model_start,
              "cuda_forward_event_seconds": sum(device_ms) / 1000.0,
              "per_image_cuda_ms": device_ms,
              "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
              "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
              "response_contract": "raw.logits before sigmoid plus sigmoid probabilities and raw cxcywh boxes",
              "separate_quality_or_fdr_saved": False, "cache": cache}
    del model, mean, std
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    return result


def install_unused_c4_import_shims() -> dict:
    calls = {"faster_coco_eval": 0, "calflops": 0}

    def fail_loud(name):
        def fail(*_args, **_kwargs):
            calls[name] += 1
            raise RuntimeError(f"unused {name} shim called")
        return fail

    if importlib.util.find_spec("faster_coco_eval") is None:
        import pycocotools.mask
        from pycocotools.coco import COCO as PyCOCO
        from pycocotools.cocoeval import COCOeval as PyCOCOeval

        class UnusedCOCO(PyCOCO):
            def __init__(self, *args, **kwargs):
                fail_loud("faster_coco_eval")(*args, **kwargs)

        class UnusedCOCOeval(PyCOCOeval):
            def __init__(self, *args, **kwargs):
                fail_loud("faster_coco_eval")(*args, **kwargs)

        module = types.ModuleType("faster_coco_eval")
        module.__path__ = []
        module.COCO = UnusedCOCO
        module.COCOeval_faster = UnusedCOCOeval
        module.init_as_pycocotools = lambda: None
        core = types.ModuleType("faster_coco_eval.core")
        core.__path__ = []
        core.mask = pycocotools.mask
        sys.modules.update({"faster_coco_eval": module,
                            "faster_coco_eval.core": core,
                            "faster_coco_eval.core.mask": pycocotools.mask})
    if importlib.util.find_spec("calflops") is None:
        module = types.ModuleType("calflops")
        module.calculate_flops = fail_loud("calflops")
        sys.modules["calflops"] = module
    return calls


def run_c4(out: Path, views: list[dict], rgb_uint8, unit_cpu, unit_cuda,
           total_start: float) -> dict:
    import numpy as np
    import torch
    shim_calls = install_unused_c4_import_shims()
    sys.path.insert(0, str(ROOT))
    from research.r43_production.native_runtime import load_model

    source = ROOT / "runs/ops/r43-production/source/DEIM"
    config = ROOT / "runs/incoming/r43-c4/train/effective_config.yml"
    checkpoint = ROOT / "runs/incoming/r43-c4/train/epoch100.pth"
    archive = ROOT / "runs/ops/r43-production/DEIM-09d35d53d39ee3145a1e61e3a989b28b9468d1dd.zip"
    frozen = json.loads((ROOT / "research/r43_production/recipes.json").read_text())
    if (sha_file(checkpoint) != C4_CKPT_SHA or sha_file(config) != C4_CONFIG_SHA
            or sha_file(archive) != C4_ARCHIVE_SHA or sha_file(ROOT / "research/r43_production/native_runtime.py") != C4_RUNTIME_SHA):
        raise ValueError("C4 pinned checkpoint/config/archive/runtime SHA mismatch")
    if time.monotonic() - total_start >= MAX_WALL_SECONDS:
        raise TimeoutError("Shared-view total wall cap reached before C4 checkpoint load")
    model_start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    model, post, loaded_ema_sha = load_model(source, config, checkpoint, frozen["checkpoint"])
    logits, probabilities, boxes, device_ms = [], [], [], []
    with torch.inference_mode():
        for index, view in enumerate(views):
            if time.monotonic() - total_start >= MAX_WALL_SECONDS:
                raise TimeoutError("Shared-view 14-second total wall cap reached before C4 completed")
            if sha_bytes(rgb_uint8[index].tobytes(order="C")) != view["canonical_rgb_uint8_sha256"]:
                raise RuntimeError("C4 canonical RGB uint8 hash changed")
            if sha_bytes(unit_cpu[index].numpy().tobytes(order="C")) != view["unit_rgb_chw_f32_sha256"]:
                raise RuntimeError("C4 pre-normalization unit tensor hash changed")
            tensor = unit_cuda[index][None]
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            raw = model(tensor)
            if tuple(raw["pred_logits"].shape) != (1, 300, 12) or tuple(raw["pred_boxes"].shape) != (1, 300, 4):
                raise RuntimeError("C4 raw output shape mismatch")
            if not torch.isfinite(raw["pred_logits"]).all() or not torch.isfinite(raw["pred_boxes"]).all():
                raise RuntimeError("C4 output nonfinite")
            probability = raw["pred_logits"].sigmoid()
            end_event.record(); torch.cuda.synchronize()
            device_ms.append(float(start_event.elapsed_time(end_event)))
            logits.append(raw["pred_logits"][0].float().cpu().numpy())
            probabilities.append(probability[0].float().cpu().numpy())
            boxes.append(raw["pred_boxes"][0].float().cpu().numpy())
    cache = save_response_cache(out, "C4", views, rgb_uint8, logits, probabilities, boxes)
    result = {"teacher": "DEIM-D-FINE-X HGNetv2-B5 Final100 EMA",
              "checkpoint_sha256": C4_CKPT_SHA, "loaded_ema_sha256": loaded_ema_sha,
              "config_sha256": C4_CONFIG_SHA, "source_archive_sha256": C4_ARCHIVE_SHA,
              "runtime_sha256": C4_RUNTIME_SHA, "precision": "FP32",
              "input_normalization": "unit-range RGB; no channel normalization",
              "load_and_export_wall_seconds": time.monotonic() - model_start,
              "cuda_forward_event_seconds": sum(device_ms) / 1000.0,
              "per_image_cuda_ms": device_ms,
              "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
              "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
              "response_contract": "configured pred_logits output including its LQE path, sigmoid probabilities and raw cxcywh boxes",
              "separate_quality_or_fdr_saved": False,
              "unused_compatibility_shim_calls": shim_calls, "cache": cache}
    del model, post
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    if shim_calls != {"faster_coco_eval": 0, "calflops": 0}:
        raise RuntimeError(f"Unused C4 import shim unexpectedly called: {shim_calls}")
    return result


def main() -> int:
    import argparse
    import numpy as np
    import torch
    import torchvision

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Refusing to overwrite shared-view output: {args.out}")
    args.out.mkdir(parents=True)
    selected, image_root, manifest_sha = fixed_train_images()
    views, (rgb_uint8, unit_cpu) = make_shared_views(selected, image_root)
    canonical_path = args.out / "canonical_rgb_uint8.npy"
    with canonical_path.open("wb") as stream:
        np.save(stream, rgb_uint8, allow_pickle=False)
    canonical_file_sha = sha_file(canonical_path)
    torch.set_num_threads(1)
    memory = resource_preflight()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.cuda.set_device(0)
    free, total = torch.cuda.mem_get_info()
    if free < 6 * 1024**3:
        raise RuntimeError(f"GPU busy/insufficient free memory: {free / 2**20:.1f} MiB free")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    unit_cuda = unit_cpu.to("cuda")
    total_start = time.monotonic()
    lt = run_lt(args.out, views, rgb_uint8, unit_cpu, unit_cuda, total_start)
    c4 = run_c4(args.out, views, rgb_uint8, unit_cpu, unit_cuda, total_start)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - total_start
    event_total = lt["cuda_forward_event_seconds"] + c4["cuda_forward_event_seconds"]
    if elapsed > MAX_WALL_SECONDS or event_total > MAX_CUDA_EVENT_SECONDS:
        raise RuntimeError(f"Shared-view budget exceeded: wall={elapsed:.3f}s cuda_event={event_total:.3f}s")
    report = {"schema": "mmd-teacher-shared-view-train2-v1",
              "status": "complete", "images": N_IMAGES,
              "input_contract": "PIL RGB decode -> torchvision functional bilinear square resize 1024 -> uint8 RGB; same materialized arrays and unit-float tensor reused by both models",
              "student_native_parity": "Student loader parity is not tested here; compare canonical uint8/unit tensor hashes with its CPU transform before using these caches for KD.",
              "manifest": {"path": str(ROOT / "runs/data/mmd-r11-coco/train.json"),
                           "sha256": manifest_sha, "images": 1400,
                           "selected_manifest_order": [v["image_name"] for v in views]},
              "canonical_views": {"path": str(canonical_path), "sha256": canonical_file_sha,
                                  "shape": list(rgb_uint8.shape), "dtype": str(rgb_uint8.dtype),
                                  "views": views},
              "labels_used": False, "h600_or_test_reads": False,
              "resource_preflight": memory,
              "gpu": {"name": torch.cuda.get_device_name(0),
                      "free_before_mib": free / 2**20, "total_mib": total / 2**20},
              "environment": {"python": sys.version.split()[0], "torch": torch.__version__,
                              "torchvision": torchvision.__version__,
                              "lightly_train": metadata.version("lightly-train")},
              "budget": {"wall_cap_seconds": MAX_WALL_SECONDS,
                         "cuda_event_cap_seconds": MAX_CUDA_EVENT_SECONDS,
                         "wall_elapsed_seconds": elapsed,
                         "cuda_forward_event_seconds_total": event_total},
              "teachers": [lt, c4]}
    atomic_json(args.out / "report.json", report)
    print(json.dumps({"status": "complete", "images": N_IMAGES,
                      "wall_seconds": elapsed, "cuda_event_seconds": event_total,
                      "report": str(args.out / "report.json")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
