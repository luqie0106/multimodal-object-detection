"""Bounded CPU-only C4 square/rectangle inference admission on fixed H600 images.

This is an engineering probe only. It reads no labels, writes no training
state, and never changes the frozen checkpoint. The square pass uses the
original C4 implementation; the rectangle pass applies an in-memory,
square-preserving row-major positional-embedding extension and rebuilds only
the encoder position cache and decoder anchor buffers for 768x1344.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import socket
import statistics
import subprocess
import sys
import threading
import time
import traceback
import types


CHECKPOINT_SHA256 = "ce9127da2f044c1d6c0602391f1267d1abe604c5b0be99f141c9cb838175d12c"
LOADED_EMA_SHA256 = "a9c0bdfaa3d76d4059d7c967170564d7d56239aa1ea55ea3a2e8be627a4964ea"
C4_CANDIDATES_SHA256 = "875e5e7a9f569e150c9606fedb6a87e922781157d28b7b8150b2d7eb4d183e08"
SOURCE_ARCHIVE_SHA256 = "dd55f0a9f15cae0d72c0a65ac0a370ef652099b51fd52beba477c664c68223b5"
H600_MANIFEST_SHA256 = "eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa"
EXPECTED_SQUARE = (1024, 1024)  # H, W
RECTANGLE = (768, 1344)  # H, W; 1,032,192 pixels
MAX_RSS_KIB = 3 * 1024 * 1024
MAX_WALL_SECONDS = 25 * 60
R45_UPDATES = Path("/mnt/mmdtraining/r45-large-1616-01/formal/updates.jsonl")
MIN_MEM_AVAILABLE_KIB = 7 * 1024 * 1024 // 2


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def loaded_state_sha(model, ema_state) -> str:
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        source = ema_state[name].detach().cpu().contiguous()
        target = tensor.detach().cpu().contiguous()
        if target.dtype != source.dtype or target.shape != source.shape or not torch.equal(target, source):
            raise RuntimeError(f"Loaded C4 tensor differs from EMA: {name}")
        if target.is_floating_point() and target.dtype != torch.float32:
            raise RuntimeError(f"C4 checkpoint contains non-FP32 floating tensor: {name}")
        digest.update(name.encode("utf-8"))
        digest.update(target.numpy().tobytes())
    return digest.hexdigest()


def fixed_position_extension(w: int, h: int, embed_dim: int, temperature: float = 10000.0):
    """Row-major rectangular encoding that preserves the pinned square map.

    The pinned helper makes a `(w, h)` mesh with `indexing='ij'`, then flattens
    it, while features flatten `(h, w)` in row-major order. For square inputs
    the tensor length is valid but x/y coordinates are transposed. Keep that
    exact square convention, and extend it to rectangles by making the output
    grid `(h, w)` before flattening. Thus all 1024-square encodings remain
    elementwise identical to the frozen native implementation.
    """
    grid_y = torch.arange(int(h), dtype=torch.float32)
    grid_x = torch.arange(int(w), dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(grid_y, grid_x, indexing="ij")
    if embed_dim % 4:
        raise ValueError("position embedding dimension must be divisible by four")
    pos_dim = embed_dim // 4
    omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
    omega = 1.0 / (temperature ** omega)
    # Preserve the pinned square's channel order: first channel group follows
    # row index and second follows column index, exactly as the original ij map.
    out_w = grid_y.flatten()[..., None] @ omega[None]
    out_h = grid_x.flatten()[..., None] @ omega[None]
    return torch.cat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None]


def install_rect_position_extension(encoder) -> dict:
    original = encoder.build_2d_sincos_position_embedding
    dim = int(encoder.hidden_dim)
    temp = float(encoder.pe_temperature)
    reference = original(64, 64, dim, temp)
    extended = fixed_position_extension(64, 64, dim, temp)
    if not torch.equal(reference, extended):
        raise RuntimeError("Rectangular positional extension changes the frozen 1024-square encoding")
    encoder.__class__.build_2d_sincos_position_embedding = staticmethod(fixed_position_extension)
    return {
        "patch_scope": "in-memory only; C4 source files and checkpoint untouched",
        "original_square_encoding_exact": True,
        "rectangular_order": "feature H-major/W-minor row-major",
        "square_axis_convention_preserved": True,
    }


def selected_h600_names(root: Path) -> tuple[list[str], str]:
    sys.path.insert(0, str(root))
    import r32_route2_export as export

    names = export.h600_names()
    if len(names) != 600:
        raise RuntimeError(f"Expected 600 fixed H600 image names, got {len(names)}")
    indices = [round(i * (len(names) - 1) / 15) for i in range(16)]
    selected = [names[index] for index in indices]
    if len(set(selected)) != 16:
        raise RuntimeError("Fixed 16-image sampling produced duplicate names")
    return selected, export.HOLDOUT


def active_r45_train() -> list[dict]:
    active = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
        except (OSError, PermissionError):
            continue
        if "linux_runtime.py train --size large" in cmdline and "r45-large-1616-01" in cmdline:
            active.append({"pid": int(entry.name), "cmdline": cmdline.strip()})
    return active


def native_rows(post, width: int, height: int) -> list[list[float | int]]:
    from math import isfinite

    if width <= 0 or height <= 0 or not (len(post["boxes"]) == len(post["labels"]) == len(post["scores"]) <= 300):
        raise ValueError("Invalid C4 postprocessed result")
    rows = []
    for box, label, score in zip(post["boxes"], post["labels"], post["scores"]):
        if int(label) != label:
            raise ValueError("Non-integer C4 class label")
        label, score = int(label), float(score)
        if label not in range(12) or not 0 <= score <= 1:
            raise ValueError("C4 class or confidence outside contract")
        coords = [float(x) for x in box]
        if not all(isfinite(x) for x in coords + [score]):
            raise ValueError("Non-finite C4 candidate")
        x1, y1, x2, y2 = [min(1.0, max(0.0, x / scale)) for x, scale in zip(coords, (width, height, width, height))]
        if x2 > x1 and y2 > y1:
            rows.append([label, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, score])
    return rows


def row_comparison(actual: list, reference: list) -> dict:
    if len(actual) != len(reference):
        return {"actual_rows": len(actual), "reference_rows": len(reference), "same_length": False}
    class_matches = sum(int(a[0]) == int(b[0]) for a, b in zip(actual, reference))
    deltas = [[abs(float(a[k]) - float(b[k])) for k in range(1, 6)] for a, b in zip(actual, reference)]
    maxima = [max((d[k] for d in deltas), default=0.0) for k in range(5)]
    means = [sum(d[k] for d in deltas) / max(len(deltas), 1) for k in range(5)]
    return {
        "actual_rows": len(actual), "reference_rows": len(reference), "same_length": True,
        "same_rank_class_rows": class_matches,
        "rank_class_agreement": class_matches / max(len(actual), 1),
        "max_abs_delta_cxcywh_score": maxima,
        "mean_abs_delta_cxcywh_score": means,
        "comparison_scope": "CPU FP32 output against the already-frozen GPU C4 H600 cache; cross-device numeric comparison only",
    }


def write_json_gzip(path: Path, value) -> None:
    payload = json.dumps(value, allow_nan=False, separators=(",", ":")).encode("utf-8")
    path.write_bytes(gzip.compress(payload, mtime=0))


def tensor(image, size_hw, F, torch):
    height, width = size_hw
    value = F.to_tensor(F.resize(image.convert("RGB"), [height, width])).unsqueeze(0)
    if value.shape != (1, 3, height, width) or value.dtype != torch.float32 or not torch.isfinite(value).all():
        raise RuntimeError(f"Bad resized image tensor: {tuple(value.shape)}, {value.dtype}")
    return value


def one_forward(model, postprocessor, image, size_hw, torch, tvf):
    width, height = image.size
    input_tensor = tensor(image, size_hw, tvf, torch)
    started = time.perf_counter()
    with torch.inference_mode():
        outputs = model(input_tensor)
        if outputs.get("pred_logits", None) is None or outputs.get("pred_boxes", None) is None:
            raise RuntimeError("C4 forward lacks detector outputs")
        if tuple(outputs["pred_logits"].shape) != (1, 300, 12) or tuple(outputs["pred_boxes"].shape) != (1, 300, 4):
            raise RuntimeError("C4 detector output contract changed")
        if not all(torch.isfinite(outputs[k]).all() for k in ("pred_logits", "pred_boxes")):
            raise RuntimeError("C4 detector outputs are non-finite")
        # Keep the exact C4 production runtime's original-image target-size order.
        result = postprocessor(outputs, torch.tensor([[width, height]], dtype=torch.int64))[0]
    return native_rows({key: value.cpu().tolist() for key, value in result.items()}, width, height), time.perf_counter() - started, tuple(input_tensor.shape)


def rss_kib() -> int:
    with Path("/proc/self/status").open() as stream:
        for line in stream:
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    return 0


def mem_available_kib() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1])
    raise RuntimeError("MemAvailable missing from /proc/meminfo")


def r45_update_rows(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 64_000))
        lines = stream.read().splitlines()
    rows = []
    for line in lines:
        try:
            value = json.loads(line)
        except (ValueError, UnicodeError):
            continue
        if isinstance(value, dict) and "step" in value and "seconds_since_previous_update" in value:
            rows.append(value)
    return rows[-32:]


def run(args) -> dict:
    global torch
    root = args.root.resolve(strict=True)
    if not sys.platform.startswith("linux") or socket.gethostname() != "luqie-TX-linux":
        raise RuntimeError("C4 rectangle admission is restricted to Tianxuan Linux")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES empty before starting the CPU-only probe")
    affinity = sorted(os.sched_getaffinity(0))
    if affinity not in ([6], [7], [6, 7]):
        raise RuntimeError(f"Expected taskset CPU affinity [6], [7], or [6,7], got {affinity}")
    if os.getpriority(os.PRIO_PROCESS, 0) != 19:
        raise RuntimeError("Expected nice 19")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
        if os.environ.get(key) != "1":
            raise RuntimeError(f"Expected {key}=1")

    checkpoint = root / "runs/incoming/r43-c4/train/epoch100.pth"
    config_path = root / "runs/incoming/r43-c4/train/effective_config.yml"
    source = root / "runs/ops/r43-production/source/DEIM"
    archive = root / "runs/ops/r43-production/DEIM-09d35d53d39ee3145a1e61e3a989b28b9468d1dd.zip"
    cache_path = root / "runs/incoming/r43-c4/endpoint/candidates.json.gz"
    report_path = root / "runs/incoming/r43-c4/endpoint/report.json"
    for path in (checkpoint, config_path, source / "engine/__init__.py", archive, cache_path, report_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if sha256(checkpoint) != CHECKPOINT_SHA256 or sha256(archive) != SOURCE_ARCHIVE_SHA256 or sha256(cache_path) != C4_CANDIDATES_SHA256:
        raise RuntimeError("Pinned C4 checkpoint/source/candidate cache SHA mismatch")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("images") != 600 or report.get("checkpoint_sha256") != CHECKPOINT_SHA256:
        raise RuntimeError("Frozen C4 H600 cache receipt identity mismatch")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    initial_updates = r45_update_rows(R45_UPDATES)
    if len(initial_updates) < 8:
        raise RuntimeError("Insufficient R45 update history to set a protected baseline")
    baseline_seconds = statistics.median(float(row["seconds_since_previous_update"]) for row in initial_updates[-16:])
    baseline_step = int(initial_updates[-1]["step"])
    git_commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    receipt = {
        "schema": "mmd-spatial-rect-c4-cpu-admission-v1", "experiment_id": "spatial-rect-c4-fixed16-cpu",
        "status": "running", "started_unix": time.time(), "host": socket.gethostname(), "git_commit": git_commit,
        "device": "cpu", "cuda_visible_devices": "", "checkpoint": str(checkpoint),
        "checkpoint_sha256": CHECKPOINT_SHA256, "config": str(config_path), "config_sha256": sha256(config_path),
        "source": str(source), "source_archive_sha256": SOURCE_ARCHIVE_SHA256,
        "frozen_square_cache": str(cache_path), "frozen_square_cache_sha256": C4_CANDIDATES_SHA256,
        "h600_manifest_sha256_expected": H600_MANIFEST_SHA256,
        "controls": {"batch": 1, "precision": "FP32", "square_hw": list(EXPECTED_SQUARE), "rectangle_hw": list(RECTANGLE),
                     "square_pixels": 1048576, "rectangle_pixels": 1032192, "pixel_delta_percent": -1.5625,
                     "resize": "torchvision.transforms.functional.resize defaults; same implementation as native_runtime.py; output [H,W]",
                     "prediction_rows": "native query-class top300; threshold=0; no NMS; original-coordinate postprocessing"},
        "limits": {"cpu_affinity": affinity, "nice": os.getpriority(os.PRIO_PROCESS, 0),
                   "numeric_threads": 1, "max_rss_mib": MAX_RSS_KIB / 1024, "max_wall_seconds": MAX_WALL_SECONDS,
                   "host_mem_available_min_mib": MIN_MEM_AVAILABLE_KIB / 1024,
                   "r45_update_baseline_seconds": baseline_seconds,
                   "r45_update_stop_ratio": 1.05, "r45_baseline_step": baseline_step},
    }
    (output / "launch.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")

    guard_stop = threading.Event()

    def guard_resources():
        try:
            while not guard_stop.wait(5.0):
                rss = max(rss_kib(), int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
                elapsed = time.perf_counter() - started
                available = mem_available_kib()
                updates = r45_update_rows(R45_UPDATES)
                recent_median = statistics.median(float(row["seconds_since_previous_update"]) for row in updates[-8:]) if len(updates) >= 8 else float("inf")
                step = int(updates[-1]["step"]) if updates else -1
                reason = ("rss_limit" if rss > MAX_RSS_KIB else
                          "host_mem_available_below_3_5_gib" if available < MIN_MEM_AVAILABLE_KIB else
                          "r45_update_median_above_105pct_baseline" if recent_median > baseline_seconds * 1.05 else
                          "r45_training_left_train_stage" if not active_r45_train() else
                          "wall_limit" if elapsed > MAX_WALL_SECONDS else None)
                if reason:
                    (output / "stopped.json").write_text(json.dumps({
                        "reason": reason, "elapsed_seconds": elapsed, "rss_mib": rss / 1024,
                        "mem_available_mib": available / 1024, "r45_step": step,
                        "r45_update_median_seconds": recent_median, "r45_baseline_seconds": baseline_seconds,
                        "finished_unix": time.time(), "exit_code": 75,
                    }, indent=2) + "\n", encoding="utf-8")
                    (output / "exit_code.txt").write_text("75\n", encoding="ascii")
                    os._exit(75)
        except BaseException as exc:
            (output / "guard_error.json").write_text(json.dumps({
                "reason": "resource_guard_exception", "error": repr(exc),
                "traceback": traceback.format_exc(), "finished_unix": time.time(), "exit_code": 75,
            }, indent=2) + "\n", encoding="utf-8")
            (output / "exit_code.txt").write_text("75\n", encoding="ascii")
            os._exit(75)

    threading.Thread(target=guard_resources, name="spatial-rect-resource-guard", daemon=True).start()

    sys.path.insert(0, str(root))
    from research.rpsb.preflight import install_unused_evaluator_alias
    runtime_compatibility = install_unused_evaluator_alias(output)
    sys.path.insert(0, str(source.resolve()))
    optional_compatibility = {
        "unused_profiler_stubbed": False, "unused_voc_parser_stubbed": False,
        "profiler_invoked": False, "voc_parser_invoked": False,
        "timm": "absent but imported only inside unused TimmModel.__init__; C4 config constructs HGNetv2-B5",
    }
    if importlib.util.find_spec("calflops") is None:
        calflops_stub = types.ModuleType("calflops")

        def unused_calflops(*_args, **_kwargs):
            raise RuntimeError("Optional FLOPs profiler was invoked during detector inference")

        calflops_stub.calculate_flops = unused_calflops
        sys.modules["calflops"] = calflops_stub
        optional_compatibility["unused_profiler_stubbed"] = True
    if importlib.util.find_spec("defusedxml") is None:
        defusedxml_stub = types.ModuleType("defusedxml")
        defusedxml_stub.__path__ = []
        element_tree_stub = types.ModuleType("defusedxml.ElementTree")

        def unused_voc_parse(*_args, **_kwargs):
            raise RuntimeError("Optional VOC dataset XML parser was invoked during C4 inference")

        element_tree_stub.parse = unused_voc_parse
        sys.modules["defusedxml"] = defusedxml_stub
        sys.modules["defusedxml.ElementTree"] = element_tree_stub
        optional_compatibility["unused_voc_parser_stubbed"] = True
    (output / "optional_import_compat.json").write_text(
        json.dumps(optional_compatibility, indent=2) + "\n", encoding="utf-8")
    from PIL import Image
    import torch
    import torchvision
    import torchvision.transforms.functional as tvf

    if torch.cuda.is_available() or torch.cuda.is_initialized():
        raise RuntimeError("CPU probe unexpectedly sees or initialized CUDA")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.mkldnn.enabled = True
    if torchvision.__version__.split("+")[0] == "0.22.1":
        import r12_deim_transforms
        r12_deim_transforms.install()
    elif torchvision.__version__.split("+")[0] != "0.16.2":
        raise RuntimeError(f"Unsupported C4 runtime torchvision {torchvision.__version__}")

    from engine.core import YAMLConfig
    effective = json.loads(config_path.read_text(encoding="utf-8"))
    cfg = YAMLConfig(str(config_path))
    cfg.yaml_cfg = copy.deepcopy(effective)
    for key in list(cfg.__dict__):
        if not key.startswith("_") and key in effective:
            setattr(cfg, key, copy.deepcopy(effective[key]))
    cfg.tuning = cfg.resume = None
    if effective.get("eval_spatial_size") != list(EXPECTED_SQUARE) or effective.get("num_classes") != 12:
        raise RuntimeError("Frozen C4 effective config is not the original RGB1024 contract")
    if effective.get("model") != "DEIM" or effective.get("DEIM") != {"backbone": "HGNetv2", "encoder": "HybridEncoder", "decoder": "DFINETransformer"}:
        raise RuntimeError("Frozen C4 model architecture identity changed")
    if effective.get("HGNetv2", {}).get("name") != "B5" or effective.get("HGNetv2", {}).get("pretrained") is not False:
        raise RuntimeError("Frozen C4 backbone identity or pretrained flag changed")
    model = cfg.model.cpu().eval()
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    checkpoint_last_epoch = int(state.get("last_epoch", 99))
    ema_updates = int(state.get("ema", {}).get("updates", -1))
    ema_state = state.get("ema", {}).get("module")
    if not isinstance(ema_state, dict):
        raise RuntimeError("C4 checkpoint has no EMA module state")
    loaded = model.load_state_dict(ema_state, strict=True)
    if loaded.missing_keys or loaded.unexpected_keys:
        raise RuntimeError("C4 frozen EMA did not strict-load")
    loaded_sha = loaded_state_sha(model, ema_state)
    if loaded_sha != LOADED_EMA_SHA256:
        raise RuntimeError("Loaded C4 EMA tensor identity mismatch")
    del state, ema_state
    import gc
    gc.collect()

    postprocessor = cfg.postprocessor.cpu().eval()
    if postprocessor.num_classes != 12 or postprocessor.num_top_queries != 300 or postprocessor.deploy_mode or \
            not postprocessor.use_focal_loss or postprocessor.remap_mscoco_category:
        raise RuntimeError("C4 native postprocessor contract changed")
    selected, manifest_sha = selected_h600_names(root)
    if manifest_sha != H600_MANIFEST_SHA256:
        raise RuntimeError("H600 fixed image manifest SHA mismatch")
    reference = json.loads(gzip.open(cache_path, "rt", encoding="utf-8").read())
    if len(reference) != 600:
        raise RuntimeError("Frozen C4 cache does not contain 600 H600 images")

    samples = []
    for name in selected:
        path = root / "datasets/Train2000/visible" / name
        if not path.is_file():
            raise FileNotFoundError(path)
        with Image.open(path) as image:
            image.load()
            width, height = image.size
            if width <= 0 or height <= 0:
                raise RuntimeError(f"Fixed C4 image has invalid original size {width}x{height}: {name}")
            samples.append({"name": name, "rgb_sha256": sha256(path), "original_wh": [width, height]})

    square_name = samples[0]["name"]
    square_path = root / "datasets/Train2000/visible" / square_name
    with Image.open(square_path) as image:
        image.load()
        square_rows, square_s, square_tensor_shape = one_forward(model, postprocessor, image, EXPECTED_SQUARE, torch, tvf)
    if Path(square_name).stem not in reference:
        raise RuntimeError(f"Frozen square C4 cache lacks {square_name}")
    square_match = row_comparison(square_rows, reference[Path(square_name).stem])
    samples[0]["square"] = {"input_shape": list(square_tensor_shape), "seconds": square_s,
                             "rows": square_rows, "cache_comparison": square_match}
    write_json_gzip(output / "square_source.json.gz", {"name": square_name, "square": samples[0]["square"]})

    square_position_cache = {
        str(index): getattr(model.encoder, f"pos_embed{index}").detach().clone()
        for index in model.encoder.use_encoder_idx
    }
    square_anchors = model.decoder.anchors.detach().clone()
    square_valid_mask = model.decoder.valid_mask.detach().clone()
    position_patch = install_rect_position_extension(model.encoder)

    rebuilt_square_anchors, rebuilt_square_valid_mask = model.decoder._generate_anchors()
    if rebuilt_square_anchors.shape == square_anchors.shape and rebuilt_square_valid_mask.shape == square_valid_mask.shape:
        finite_anchor_pairs = torch.isfinite(rebuilt_square_anchors) & torch.isfinite(square_anchors)
        anchor_delta = (rebuilt_square_anchors[finite_anchor_pairs] - square_anchors[finite_anchor_pairs]).abs()
        square_anchor_rebuild = {
            "shape_matches": True,
            "loaded_anchors_shape": list(square_anchors.shape),
            "rebuilt_anchors_shape": list(rebuilt_square_anchors.shape),
            "valid_mask_equal": bool(torch.equal(square_valid_mask, rebuilt_square_valid_mask)),
            "valid_mask_changed_values": int((square_valid_mask != rebuilt_square_valid_mask).sum()),
            "finite_anchor_pairs": int(finite_anchor_pairs.sum()),
            "max_abs_finite_anchor_delta": float(anchor_delta.max()) if anchor_delta.numel() else 0.0,
        }
    else:
        square_anchor_rebuild = {
            "shape_matches": False, "loaded_anchors_shape": list(square_anchors.shape),
            "rebuilt_anchors_shape": list(rebuilt_square_anchors.shape),
            "loaded_valid_mask_shape": list(square_valid_mask.shape),
            "rebuilt_valid_mask_shape": list(rebuilt_square_valid_mask.shape),
        }

    # Verify the in-memory adapter itself against the untouched square source
    # on the same CPU and loaded weights. Keep the checkpoint's square decoder
    # buffers intact; they are part of the native frozen square execution.
    model.encoder.eval_spatial_size = list(EXPECTED_SQUARE)
    model.encoder._reset_parameters()
    for index in model.encoder.use_encoder_idx:
        if not torch.equal(square_position_cache[str(index)], getattr(model.encoder, f"pos_embed{index}")):
            raise RuntimeError(f"Square encoder cache changed after the position extension at feature {index}")
    if not torch.equal(square_anchors, model.decoder.anchors) or not torch.equal(square_valid_mask, model.decoder.valid_mask):
        raise RuntimeError("The square adapter path overwrote loaded C4 decoder buffers")
    with Image.open(square_path) as image:
        image.load()
        adapted_rows, adapted_seconds, adapted_shape = one_forward(model, postprocessor, image, EXPECTED_SQUARE, torch, tvf)
    square_exact = len(adapted_rows) == len(square_rows) and all(
        all(float(a[k]) == float(b[k]) for k in range(6))
        for a, b in zip(adapted_rows, square_rows))
    square_adapter_comparison = row_comparison(adapted_rows, square_rows)
    if not square_exact:
        raise RuntimeError(f"Same-backend square source/adapter output differs: {square_adapter_comparison}")
    samples[0]["adapted_square"] = {"input_shape": list(adapted_shape), "seconds": adapted_seconds,
                                    "exact_same_backend_match": True, "comparison": square_adapter_comparison,
                                    "rows": adapted_rows}
    write_json_gzip(output / "adapted_square.json.gz",
                    {"name": square_name, "adapted_square": samples[0]["adapted_square"]})

    height, width = RECTANGLE
    if any(height % stride or width % stride for stride in (8, 16, 32)):
        raise RuntimeError("Rectangle dimensions must be divisible by all C4 feature strides")
    model.encoder.eval_spatial_size = list(RECTANGLE)
    model.encoder._reset_parameters()
    model.decoder.eval_spatial_size = list(RECTANGLE)
    model.decoder.anchors, model.decoder.valid_mask = model.decoder._generate_anchors()
    expected_shapes = [[height // stride, width // stride] for stride in model.decoder.feat_strides]
    anchor_count = sum(h * w for h, w in expected_shapes)
    encoder_positions = {}
    for index in model.encoder.use_encoder_idx:
        stride = model.encoder.feat_strides[index]
        position = getattr(model.encoder, f"pos_embed{index}")
        expected_tokens = (height // stride) * (width // stride)
        if position.shape != (1, expected_tokens, model.encoder.hidden_dim):
            raise RuntimeError(f"Encoder position cache shape differs at feature index {index}: {tuple(position.shape)}")
        encoder_positions[str(index)] = list(position.shape)
    if model.decoder.anchors.shape[1] != anchor_count or model.decoder.valid_mask.shape[1] != anchor_count:
        raise RuntimeError("Rectangular decoder anchors/valid mask do not match feature shapes")
    progress = {
        "status": "rectangle_inference_running", "image_count": len(samples),
        "position_extension": position_patch, "square_anchor_rebuild_diagnostic": square_anchor_rebuild,
        "rectangle_hw": list(RECTANGLE), "feature_shapes_h_w": expected_shapes,
        "decoder_anchor_shape": list(model.decoder.anchors.shape),
        "decoder_valid_mask_shape": list(model.decoder.valid_mask.shape),
    }
    (output / "progress.json").write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
    # Reopen each image only for the rectangle pass, retaining the same fixed list and weights.
    rectangle_journal = output / "rectangle_rows.jsonl"
    rectangle_journal.write_text("", encoding="utf-8")
    for row in samples:
        path = root / "datasets/Train2000/visible" / row["name"]
        with Image.open(path) as image:
            image.load()
            rows, seconds, input_shape = one_forward(model, postprocessor, image, RECTANGLE, torch, tvf)
        row["rectangle"] = {"input_shape": list(input_shape), "seconds": seconds, "rows": rows}
        with rectangle_journal.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"name": row["name"], "rgb_sha256": row["rgb_sha256"],
                                     "original_wh": row["original_wh"], "rectangle": row["rectangle"]},
                                    allow_nan=False, separators=(",", ":")) + "\n")
            stream.flush()

    process_seconds = time.perf_counter() - started
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if peak_rss > MAX_RSS_KIB:
        raise RuntimeError(f"Peak RSS {peak_rss / 1024:.1f} MiB exceeded the 3072 MiB limit")
    if process_seconds > MAX_WALL_SECONDS:
        raise RuntimeError(f"Wall time {process_seconds:.1f}s exceeded {MAX_WALL_SECONDS}s")
    write_json_gzip(output / "rectangle.json.gz",
                    [{"name": row["name"], "rgb_sha256": row["rgb_sha256"], "original_wh": row["original_wh"], "rectangle": row["rectangle"]}
                     for row in samples])
    write_json_gzip(output / "square.json.gz", {"name": square_name,
                    "square": samples[0]["square"], "adapted_square": samples[0]["adapted_square"]})
    rect_seconds = [row["rectangle"]["seconds"] for row in samples]
    receipt.update({
        "status": "complete", "passed": True, "finished_unix": time.time(),
        "loaded_ema_sha256": loaded_sha, "checkpoint_last_epoch": checkpoint_last_epoch,
        "ema_updates": ema_updates,
        "runtime_compatibility": runtime_compatibility,
        "optional_import_compatibility": optional_compatibility,
        "image_count": len(samples), "image_manifest_sha256": manifest_sha, "selected_names": selected,
        "square": {"count": 1, "same_backend_source_vs_adapter_exact": square_exact,
                   "native_seconds": square_s, "adapted_seconds": adapted_seconds,
                   "frozen_cache_comparison": square_match,
                   "adapter_comparison": square_adapter_comparison},
        "square_anchor_rebuild_diagnostic": square_anchor_rebuild,
        "rectangle": {"hw": list(RECTANGLE), "feature_shapes_h_w": expected_shapes, "anchor_count": anchor_count,
                      "mean_seconds_per_image": sum(rect_seconds)/len(rect_seconds), "position_extension": position_patch,
                      "encoder_position_shapes": encoder_positions,
                      "decoder_anchor_shape": list(model.decoder.anchors.shape),
                      "decoder_valid_mask_shape": list(model.decoder.valid_mask.shape)},
        "resources": {"cpu_threads": torch.get_num_threads(), "cpu_affinity": sorted(os.sched_getaffinity(0)),
                      "nice": os.getpriority(os.PRIO_PROCESS, 0), "peak_rss_mib": peak_rss / 1024,
                      "wall_seconds": process_seconds, "peak_cuda_allocated_bytes": 0, "peak_cuda_reserved_bytes": 0},
        "artifacts": {"square_source_predictions": "square_source.json.gz", "adapted_square_predictions": "adapted_square.json.gz",
                      "square_predictions": "square.json.gz", "rectangle_predictions": "rectangle.json.gz",
                      "rectangle_per_image_journal": "rectangle_rows.jsonl"},
        "limitations": ["16 fixed H600 training-split images; no labels or AP scoring", "CPU FP32 vs historical GPU cache is cross-device; row parity is diagnostic",
                        "Rectangular positional extension preserves the square source encoding exactly but changes its spatial ordering only for rectangles",
                        "No full H600, strong-pool fusion, training, or production replacement was performed"],
        "process_seconds": process_seconds, "exit_code": 0,
    })
    guard_stop.set()
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "exit_code.txt").write_text("0\n", encoding="ascii")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        receipt = run(args)
        print(json.dumps({"status": receipt["status"], "images": receipt["image_count"],
                          "output": str(args.output), "seconds": receipt["process_seconds"]}, allow_nan=False), flush=True)
    except BaseException as exc:
        output = args.output.resolve()
        if output.exists():
            failure = {"status": "failed", "finished_unix": time.time(), "exit_code": 1,
                       "error": repr(exc), "traceback": traceback.format_exc()}
            (output / "failure.json").write_text(json.dumps(failure, indent=2) + "\n", encoding="utf-8")
            (output / "exit_code.txt").write_text("1\n", encoding="ascii")
        raise


if __name__ == "__main__":
    main()
