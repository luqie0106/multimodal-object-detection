#!/usr/bin/env python3
"""Bounded, inference-only 8-image response-cache cost smoke for LT and C4."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import os
from pathlib import Path
import resource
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
N_IMAGES = 8
MAX_TOTAL_SECONDS = 120.0
EXPECTED_FIRST8 = [
    "shuming_1344_00000167.png", "003299.png", "shuming_1116_00000046.png",
    "001075.png", "002996.png", "000013_023_00000001.png",
    "000013_040_suppl_00000333.png", "000003_035_00000001.png",
]
CLASSES = ["person", "boat", "animal", "seat", "sign", "bicycle", "car",
           "ball", "light", "garbage can", "uav", "tricycle"]
C4_CKPT_SHA = "ce9127da2f044c1d6c0602391f1267d1abe604c5b0be99f141c9cb838175d12c"
LT_CKPT_SHA = "348aa4ad93ef6cababcab583367060dfc5017ace8be4068b5df5f9a26389dcfe"
EXPORT_SHA = {
    "C4": "007175240c0d2949bc8a9450002f6ced6f0a960212ead71a886bd04b06a746d7",
    "LT": "2b9dff0264ad87b6ddac2d6e5fb560d0105b34346481743ff9ee5c3cb5d371b8",
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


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
    return {"meminfo": values, "memory_psi": psi, "mem_available_min_kib": 6 * 1024 * 1024,
            "psi_avg10_max": 1.0}


def fixed_train_images() -> tuple[list[dict], Path, str]:
    source = ROOT / "runs/data/mmd-r11-coco/train.json"
    data = json.loads(source.read_text())
    images = data.get("images", [])
    if len(images) != 1400:
        raise ValueError(f"Expected fixed Train1400 manifest, got {len(images)} images")
    selected = images[:N_IMAGES]
    names = [item["file_name"] for item in selected]
    if names != EXPECTED_FIRST8:
        raise ValueError(f"Frozen first-eight Train1400 order changed: {names}")
    image_root = ROOT / "datasets/Train2000/visible"
    for name in names:
        if not (image_root / name).is_file():
            raise FileNotFoundError(image_root / name)
    # Annotation objects may be present in COCO JSON, but are not returned,
    # hashed, passed to a model, or used by this inference-only smoke.
    return selected, image_root, sha(source)


def install_unused_c4_import_shims() -> dict:
    """Satisfy verified eager imports; fail loudly if evaluator/profiler is used."""
    calls = {"faster_coco_eval": 0, "calflops": 0}

    def unavailable(name):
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
                unavailable("faster_coco_eval")(*args, **kwargs)

        class UnusedCOCOeval(PyCOCOeval):
            def __init__(self, *args, **kwargs):
                unavailable("faster_coco_eval")(*args, **kwargs)

        module = types.ModuleType("faster_coco_eval")
        module.__path__ = []
        module.COCO = UnusedCOCO
        module.COCOeval_faster = UnusedCOCOeval
        # Upstream calls this at import time; actual evaluator construction
        # remains fail-loud above and must not occur in an inference smoke.
        module.init_as_pycocotools = lambda: None
        core = types.ModuleType("faster_coco_eval.core")
        core.__path__ = []
        core.mask = pycocotools.mask
        sys.modules.update({"faster_coco_eval": module,
                            "faster_coco_eval.core": core,
                            "faster_coco_eval.core.mask": pycocotools.mask})

    if importlib.util.find_spec("calflops") is None:
        module = types.ModuleType("calflops")
        module.calculate_flops = unavailable("calflops")
        sys.modules["calflops"] = module
    return {"shim_calls": calls,
            "reason": "C4 source eagerly imports unused evaluator/profiler modules; aliases are fail-loud if called"}


def save_cache(out: Path, teacher: str, rows: dict) -> dict:
    import numpy as np
    path = out / f"{teacher.lower()}_train8_responses.npz"
    if path.exists():
        raise FileExistsError(path)
    ids = np.broadcast_to(np.arange(300, dtype=np.int16), (N_IMAGES, 300)).copy()
    with path.open("wb") as stream:
        np.savez_compressed(stream,
                            class_logits=rows["logits"].astype(np.float32),
                            class_probabilities=rows["probabilities"].astype(np.float32),
                            boxes_cxcywh=rows["boxes"].astype(np.float32),
                            query_id=ids,
                            image_names=np.asarray(rows["image_names"], dtype="U128"))
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path),
            "tensor_shapes": {k: list(v.shape) for k, v in rows.items() if hasattr(v, "shape")},
            "query_id_contract": "ordinal 0..299 from the raw model output order"}


def run_lt(out: Path, images: list[dict], image_root: Path, total_start: float,
           max_seconds: float) -> dict:
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from lightly_train._task_models.task_model_helpers import load_model

    checkpoint = Path("/mnt/mmdtraining/r45-large-1616-01/formal/native/exported_models/exported_last.pt")
    if sha(checkpoint) != LT_CKPT_SHA:
        raise ValueError("LT Final72 checkpoint SHA mismatch")
    source_sha = sha(ROOT / "research/r45/runtime.py")
    if source_sha != EXPORT_SHA["LT"]:
        raise ValueError("R45 pinned runtime source SHA changed")
    torch.set_num_threads(1)
    norm_start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    model = load_model(str(checkpoint), device="cuda").eval()
    if list(model.classes.values()) != CLASSES:
        raise ValueError("LT class order mismatch")
    norm = model.image_normalize
    mean = torch.tensor(norm["mean"], device="cuda")[:, None, None]
    std = torch.tensor(norm["std"], device="cuda")[:, None, None]
    load_seconds = time.monotonic() - norm_start
    logits, probs, boxes, names, image_hashes, dimensions, device_ms = [], [], [], [], [], [], []
    with torch.inference_mode():
        for item in images:
            if time.monotonic() - total_start >= max_seconds:
                raise TimeoutError("Total 120-second smoke budget reached before LT sample completed")
            path = image_root / item["file_name"]
            raw_bytes = path.read_bytes()
            image_hashes.append(hashlib.sha256(raw_bytes).hexdigest())
            with Image.open(path) as source_image:
                dimensions.append(list(source_image.size))
                arr = np.asarray(source_image.convert("RGB"))
            arr = cv2.resize(arr, (1024, 1024), interpolation=cv2.INTER_LINEAR)
            x = torch.from_numpy(arr.copy()).to("cuda").permute(2, 0, 1).float() / 255
            tensor = ((x - mean) / std)[None]
            start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start_event.record()
            raw = model(tensor)
            if tuple(raw.boxes.shape) != (1, 300, 4) or tuple(raw.logits.shape) != (1, 300, 12):
                raise RuntimeError(f"LT raw output shape mismatch: {tuple(raw.logits.shape)} {tuple(raw.boxes.shape)}")
            if not torch.isfinite(raw.logits).all() or not torch.isfinite(raw.boxes).all():
                raise RuntimeError("LT raw output nonfinite")
            probability = raw.logits.sigmoid()
            end_event.record()
            torch.cuda.synchronize()
            device_ms.append(float(start_event.elapsed_time(end_event)))
            if time.monotonic() - total_start > max_seconds:
                raise TimeoutError("LT teacher exceeded the fixed smoke budget")
            logits.append(raw.logits[0].float().cpu().numpy())
            probs.append(probability[0].float().cpu().numpy())
            boxes.append(raw.boxes[0].float().cpu().numpy())
            names.append(item["file_name"])
    out_rows = {"logits": np.stack(logits), "probabilities": np.stack(probs),
                "boxes": np.stack(boxes), "image_names": names}
    cache = save_cache(out, "LT", out_rows)
    result = {"checkpoint": str(checkpoint), "checkpoint_sha256": LT_CKPT_SHA,
              "export_source": "research/r45/runtime.py::export raw.forward path",
              "export_source_sha256": source_sha, "model": "LT-DETR ConvNeXt Large fixed Final72",
              "images": len(images), "input_size": [1024, 1024], "precision": "FP32",
              "preprocess": "RGB, OpenCV INTER_LINEAR square 1024, model.image_normalize mean/std",
              "classes": CLASSES, "score_tensor": "raw.logits before sigmoid; probabilities are sigmoid(raw.logits)",
              "separate_quality_head_saved": False, "fdr_distribution_saved": False,
              "load_and_export_wall_seconds": time.monotonic() - norm_start,
              "cuda_forward_event_seconds": sum(device_ms) / 1000.0,
              "per_image_cuda_ms": device_ms,
              "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
              "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
              "image_names": names, "image_dimensions": dimensions,
              "image_sha256": image_hashes, "cache": cache,
              "labels_used": False, "train_supervision_created": False}
    del model, mean, std
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    return result


def run_c4(out: Path, images: list[dict], image_root: Path, total_start: float,
           max_seconds: float) -> dict:
    import numpy as np
    import torch
    import torchvision.transforms.functional as F
    from PIL import Image

    shim = install_unused_c4_import_shims()
    sys.path.insert(0, str(ROOT))
    from research.r43_production.native_runtime import load_model
    source = ROOT / "runs/ops/r43-production/source/DEIM"
    config = ROOT / "runs/incoming/r43-c4/train/effective_config.yml"
    checkpoint = ROOT / "runs/incoming/r43-c4/train/epoch100.pth"
    frozen = json.loads((ROOT / "research/r43_production/recipes.json").read_text())
    record = frozen["checkpoint"]
    if sha(ROOT / "runs/ops/r43-production/DEIM-09d35d53d39ee3145a1e61e3a989b28b9468d1dd.zip") != \
            "dd55f0a9f15cae0d72c0a65ac0a370ef652099b51fd52beba477c664c68223b5":
        raise ValueError("Pinned C4 DEIM source archive SHA mismatch")
    if sha(config) != "326e0cb7df6681793b999a47211ff915eb7a5a757f491bbc13a8f2e8040eb11d":
        raise ValueError("C4 effective config SHA mismatch")
    if sha(ROOT / "research/r43_production/native_runtime.py") != EXPORT_SHA["C4"]:
        raise ValueError("C4 native runtime source SHA mismatch")
    if sha(checkpoint) != C4_CKPT_SHA:
        raise ValueError("C4 Final100 checkpoint SHA mismatch")
    torch.set_num_threads(1)
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    model, post, loaded_ema_sha = load_model(source, config, checkpoint, record)
    logits, probs, boxes, names, image_hashes, dimensions, device_ms = [], [], [], [], [], [], []
    with torch.inference_mode():
        for item in images:
            if time.monotonic() - total_start >= max_seconds:
                raise TimeoutError("Total 120-second smoke budget reached before C4 sample completed")
            path = image_root / item["file_name"]
            image_hashes.append(sha(path))
            with Image.open(path) as source_image:
                image = source_image.convert("RGB")
                width, height = image.size
                dimensions.append([width, height])
                tensor = F.to_tensor(F.resize(image, [1024, 1024])).unsqueeze(0).cuda()
            start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start_event.record()
            raw = model(tensor)
            if tuple(raw["pred_logits"].shape) != (1, 300, 12) or tuple(raw["pred_boxes"].shape) != (1, 300, 4):
                raise RuntimeError("C4 raw output shape mismatch")
            if not torch.isfinite(raw["pred_logits"]).all() or not torch.isfinite(raw["pred_boxes"]).all():
                raise RuntimeError("C4 raw output nonfinite")
            probability = raw["pred_logits"].sigmoid()
            end_event.record()
            torch.cuda.synchronize()
            device_ms.append(float(start_event.elapsed_time(end_event)))
            if time.monotonic() - total_start > max_seconds:
                raise TimeoutError("C4 teacher exceeded the fixed smoke budget")
            logits.append(raw["pred_logits"][0].float().cpu().numpy())
            probs.append(probability[0].float().cpu().numpy())
            boxes.append(raw["pred_boxes"][0].float().cpu().numpy())
            names.append(item["file_name"])
    rows = {"logits": np.stack(logits), "probabilities": np.stack(probs),
            "boxes": np.stack(boxes), "image_names": names}
    cache = save_cache(out, "C4", rows)
    result = {"checkpoint": str(checkpoint), "checkpoint_sha256": C4_CKPT_SHA,
              "loaded_ema_sha256": loaded_ema_sha,
              "export_source": "research/r43_production/native_runtime.py::load_model with original RGB1024 preprocessing",
              "export_source_sha256": EXPORT_SHA["C4"], "source_archive_sha256": "dd55f0a9f15cae0d72c0a65ac0a370ef652099b51fd52beba477c664c68223b5",
              "config_sha256": "326e0cb7df6681793b999a47211ff915eb7a5a757f491bbc13a8f2e8040eb11d",
              "model": "DEIM-D-FINE-X HGNetv2-B5 Final100 EMA",
              "images": len(images), "input_size": [1024, 1024], "precision": "FP32",
              "preprocess": "RGB[0,1]; torchvision PIL bilinear square1024; no normalize",
              "classes": CLASSES,
              "score_tensor": "configured model pred_logits (final model output includes configured LQE path); probabilities are sigmoid(pred_logits)",
              "separate_quality_head_saved": False, "fdr_distribution_saved": False,
              "compatibility_shims": shim,
              "load_and_export_wall_seconds": time.monotonic() - start,
              "cuda_forward_event_seconds": sum(device_ms) / 1000.0,
              "per_image_cuda_ms": device_ms,
              "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
              "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
              "image_names": names, "image_dimensions": dimensions,
              "image_sha256": image_hashes, "cache": cache,
              "labels_used": False, "train_supervision_created": False}
    del model, post
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    if shim["shim_calls"] != {"faster_coco_eval": 0, "calflops": 0}:
        raise RuntimeError(f"Unused compatibility shim unexpectedly called: {shim}")
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", choices=("lt", "c4"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-seconds", type=float, default=MAX_TOTAL_SECONDS)
    args = ap.parse_args()
    if args.out.exists() or args.max_seconds <= 0 or args.max_seconds > MAX_TOTAL_SECONDS:
        raise RuntimeError("New output dir required; budget must be 0 < max-seconds <= 120")
    args.out.mkdir(parents=True)
    resource = resource_preflight()
    manifest_path = ROOT / "runs/data/mmd-r11-coco/train.json"
    selected, image_root, manifest_sha = fixed_train_images()
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.cuda.set_device(0)
    free, total = torch.cuda.mem_get_info()
    if free < 6 * 1024**3:
        raise RuntimeError(f"GPU busy/insufficient free memory: {free / 2**20:.1f} MiB free")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    start = time.monotonic()
    if args.teacher == "lt":
        result = run_lt(args.out, selected, image_root, start, args.max_seconds)
    else:
        result = run_c4(args.out, selected, image_root, start, args.max_seconds)
    if time.monotonic() - start > args.max_seconds:
        raise TimeoutError("Global GPU smoke budget exceeded")
    result["train_manifest"] = {"path": str(manifest_path), "sha256": manifest_sha,
                                "images": 1400, "selected_first8_manifest_order": [x["file_name"] for x in selected]}
    result["resource_preflight"] = resource
    import torchvision
    result["environment"] = {"python": sys.version.split()[0], "torch": torch.__version__,
                             "torchvision": torchvision.__version__,
                             "lightly_train": metadata.version("lightly-train")}
    result["gpu"] = {"name": torch.cuda.get_device_name(0), "free_before_mib": free / 2**20,
                     "total_mib": total / 2**20}
    result["global_elapsed_seconds_including_checkpoint_load"] = time.monotonic() - start
    result["budget_max_seconds"] = args.max_seconds
    result["training_labels_used"] = False
    result["h600_or_test_reads"] = False
    atomic_json(args.out / "report.json", result)
    print(json.dumps({"teacher": args.teacher, "images": len(selected),
                      "elapsed_seconds": result["global_elapsed_seconds_including_checkpoint_load"],
                      "cache_bytes": result["cache"]["bytes"], "status": "complete"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
