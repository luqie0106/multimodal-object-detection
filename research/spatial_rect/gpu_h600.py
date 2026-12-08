"""GPU C4 square vs equal-pixel rectangle (768x1344) paired inference on the full signed H600 manifest.

Engineering + candidate export only: no labels, no AP, no training, no Test1000. Reuses the helpers admitted by
cpu_admission.py (square-preserving row-major positional extension, native top300 postprocessing) so the rectangle
path is the one that passed the CPU admission. Both passes run on the SAME GPU, FP32, TF32 off, batch 1, so the paired
comparison is same-backend; the square pass is also compared with the frozen historical cache as a cross-device
diagnostic. Outputs {stem: [[cls,cx,cy,w,h,score], ...]} in the frozen candidate-cache format.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import importlib.util
import json
import os
import resource
import socket
import subprocess
import sys
import time
import traceback
import types
from pathlib import Path

PARITY_TOL = 1e-6  # same-GPU square source vs adapter: fixed before the run; CPU admission required exact equality


def write_gz(path: Path, value) -> None:
    path.write_bytes(gzip.compress(json.dumps(value, allow_nan=False, separators=(",", ":")).encode(), mtime=0))


def run(a: argparse.Namespace) -> dict:
    root = a.root.resolve(strict=True)
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "research/spatial_rect"))
    import cpu_admission as ca  # stdlib-only at import time

    if not sys.platform.startswith("linux") or socket.gethostname() != "luqie-TX-linux":
        raise RuntimeError("C4 GPU H600 run is restricted to Tianxuan Linux")
    checkpoint = root / "runs/incoming/r43-c4/train/epoch100.pth"
    config_path = root / "runs/incoming/r43-c4/train/effective_config.yml"
    source = root / "runs/ops/r43-production/source/DEIM"
    archive = root / "runs/ops/r43-production/DEIM-09d35d53d39ee3145a1e61e3a989b28b9468d1dd.zip"
    cache_path = root / "runs/incoming/r43-c4/endpoint/candidates.json.gz"
    for p in (checkpoint, config_path, source / "engine/__init__.py", archive, cache_path):
        if not p.is_file():
            raise FileNotFoundError(p)
    if (ca.sha256(checkpoint) != ca.CHECKPOINT_SHA256 or ca.sha256(archive) != ca.SOURCE_ARCHIVE_SHA256
            or ca.sha256(cache_path) != ca.C4_CANDIDATES_SHA256):
        raise RuntimeError("Pinned C4 checkpoint/source/candidate cache SHA mismatch")

    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    git_commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

    from research.rpsb.preflight import install_unused_evaluator_alias
    runtime_compat = install_unused_evaluator_alias(out)
    sys.path.insert(0, str(source.resolve()))
    stubs = {}
    if importlib.util.find_spec("calflops") is None:
        m = types.ModuleType("calflops")

        def _no_flops(*_a, **_k):
            raise RuntimeError("Optional FLOPs profiler was invoked during detector inference")

        m.calculate_flops = _no_flops
        sys.modules["calflops"] = m
        stubs["calflops"] = True
    if importlib.util.find_spec("defusedxml") is None:
        m = types.ModuleType("defusedxml")
        m.__path__ = []
        et = types.ModuleType("defusedxml.ElementTree")

        def _no_voc(*_a, **_k):
            raise RuntimeError("Optional VOC parser was invoked during C4 inference")

        et.parse = _no_voc
        sys.modules["defusedxml"] = m
        sys.modules["defusedxml.ElementTree"] = et
        stubs["defusedxml"] = True

    from PIL import Image
    import torch
    import torchvision
    import torchvision.transforms.functional as tvf

    ca.torch = torch  # cpu_admission helpers reference a module-level torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    free_mib, total_mib = (v / 2**20 for v in torch.cuda.mem_get_info())
    if free_mib < 3072:
        raise RuntimeError(f"Only {free_mib:.0f} MiB VRAM free; refusing to start (needs >=3072)")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if torchvision.__version__.split("+")[0] == "0.22.1":
        import r12_deim_transforms
        r12_deim_transforms.install()
    elif torchvision.__version__.split("+")[0] != "0.16.2":
        raise RuntimeError(f"Unsupported torchvision {torchvision.__version__}")

    from engine.core import YAMLConfig
    effective = json.loads(config_path.read_text(encoding="utf-8"))
    cfg = YAMLConfig(str(config_path))
    cfg.yaml_cfg = copy.deepcopy(effective)
    for key in list(cfg.__dict__):
        if not key.startswith("_") and key in effective:
            setattr(cfg, key, copy.deepcopy(effective[key]))
    cfg.tuning = cfg.resume = None
    if effective.get("eval_spatial_size") != list(ca.EXPECTED_SQUARE) or effective.get("num_classes") != 12:
        raise RuntimeError("Frozen C4 effective config is not the original RGB1024 contract")
    if effective.get("model") != "DEIM" or effective.get("HGNetv2", {}).get("name") != "B5":
        raise RuntimeError("Frozen C4 architecture identity changed")
    model = cfg.model.cpu().eval()
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    ema_state = state["ema"]["module"]
    loaded = model.load_state_dict(ema_state, strict=True)
    if loaded.missing_keys or loaded.unexpected_keys:
        raise RuntimeError("C4 frozen EMA did not strict-load")
    loaded_sha = ca.loaded_state_sha(model, ema_state)
    if loaded_sha != ca.LOADED_EMA_SHA256:
        raise RuntimeError("Loaded C4 EMA tensor identity mismatch")
    del state, ema_state
    post = cfg.postprocessor.eval()
    if post.num_classes != 12 or post.num_top_queries != 300 or post.deploy_mode or not post.use_focal_loss \
            or post.remap_mscoco_category:
        raise RuntimeError("C4 native postprocessor contract changed")
    dev = torch.device("cuda")
    model, post = model.to(dev), post.to(dev)

    import r32_route2_export as export
    names = export.h600_names()
    if export.HOLDOUT != ca.H600_MANIFEST_SHA256 or len(names) != 600:
        raise RuntimeError("H600 manifest identity mismatch")
    if a.limit:
        names = names[:a.limit]
    reference = json.loads(gzip.open(cache_path, "rt", encoding="utf-8").read())
    root_img = root / "datasets/Train2000/visible"
    for n in names:
        if not (root_img / n).is_file():
            raise FileNotFoundError(root_img / n)

    def forward(image, size_hw):
        width, height = image.size
        x = ca.tensor(image, size_hw, tvf, torch).to(dev)
        with torch.inference_mode():
            o = model(x)
            if tuple(o["pred_logits"].shape) != (1, 300, 12) or tuple(o["pred_boxes"].shape) != (1, 300, 4):
                raise RuntimeError("C4 output contract changed")
            if not all(torch.isfinite(o[k]).all() for k in ("pred_logits", "pred_boxes")):
                raise RuntimeError("C4 outputs are non-finite")
            r = post(o, torch.tensor([[width, height]], dtype=torch.int64, device=dev))[0]
        torch.cuda.synchronize()
        return ca.native_rows({k: v.cpu().tolist() for k, v in r.items()}, width, height)

    def sweep(size_hw, tag, subset=None):
        rows, secs = {}, []
        todo = subset or names
        for i, n in enumerate(todo):
            with Image.open(root_img / n) as im:
                im.load()
                t = time.perf_counter()
                rows[Path(n).stem] = forward(im, size_hw)
                secs.append(time.perf_counter() - t)
            if (i + 1) % 50 == 0 or i + 1 == len(todo):
                (out / "progress.json").write_text(json.dumps({
                    "stage": tag, "done": i + 1, "of": len(todo), "elapsed": time.perf_counter() - started,
                    "peak_cuda_alloc_mib": torch.cuda.max_memory_allocated() / 2**20}) + "\n")
        return rows, secs

    # A. original square path, untouched model
    square, sq_secs = sweep(ca.EXPECTED_SQUARE, "square_source")
    write_gz(out / "square_gpu.json.gz", square)
    cross = [ca.row_comparison(square[Path(n).stem], reference[Path(n).stem]) for n in names]
    same_len = [c for c in cross if c["same_length"]]
    cross_summary = {
        "images": len(cross), "same_length": len(same_len),
        "mean_rank_class_agreement": sum(c["rank_class_agreement"] for c in same_len) / max(len(same_len), 1),
        "max_abs_delta_cxcywh_score": [max(c["max_abs_delta_cxcywh_score"][k] for c in same_len) for k in range(5)] if same_len else None,
        "scope": "same-GPU square vs frozen historical cache; cross-device diagnostic only"}

    # B. adapter must leave the square path unchanged on this GPU
    pos_snapshot = {str(i): getattr(model.encoder, f"pos_embed{i}").detach().clone() for i in model.encoder.use_encoder_idx}
    anchors0, mask0 = model.decoder.anchors.detach().clone(), model.decoder.valid_mask.detach().clone()
    patch = ca.install_rect_position_extension(model.encoder)
    model.encoder.eval_spatial_size = list(ca.EXPECTED_SQUARE)
    model.encoder._reset_parameters()
    for i in model.encoder.use_encoder_idx:
        if not torch.equal(pos_snapshot[str(i)], getattr(model.encoder, f"pos_embed{i}")):
            raise RuntimeError(f"Square encoder cache changed by the adapter at feature {i}")
    if not torch.equal(anchors0, model.decoder.anchors) or not torch.equal(mask0, model.decoder.valid_mask):
        raise RuntimeError("Adapter overwrote the loaded square decoder buffers")
    parity_names = names[:min(16, len(names))]
    adapted, _ = sweep(ca.EXPECTED_SQUARE, "square_adapter_parity", parity_names)
    parity_max = 0.0
    parity_exact = True
    for n in parity_names:
        s = Path(n).stem
        if len(adapted[s]) != len(square[s]):
            raise RuntimeError(f"Adapter changed row count on {n}")
        for x, y in zip(adapted[s], square[s]):
            parity_exact &= all(float(x[k]) == float(y[k]) for k in range(6))
            parity_max = max(parity_max, max(abs(float(x[k]) - float(y[k])) for k in range(1, 6)))
            if int(x[0]) != int(y[0]):
                raise RuntimeError(f"Adapter changed a class label on {n}")
    if parity_max > PARITY_TOL:
        raise RuntimeError(f"Same-GPU square source/adapter max delta {parity_max:.3e} exceeds {PARITY_TOL}")

    # C. rectangle: encoder positions + decoder anchors rebuilt for 768x1344 (H,W)
    height, width = ca.RECTANGLE
    model.encoder.eval_spatial_size = list(ca.RECTANGLE)
    model.encoder._reset_parameters()
    model.decoder.eval_spatial_size = list(ca.RECTANGLE)
    anchors, mask = model.decoder._generate_anchors()
    model.decoder.anchors, model.decoder.valid_mask = anchors.to(dev), mask.to(dev)
    shapes = [[height // s, width // s] for s in model.decoder.feat_strides]
    count = sum(h * w for h, w in shapes)
    if model.decoder.anchors.shape[1] != count or model.decoder.valid_mask.shape[1] != count:
        raise RuntimeError("Rectangular anchors do not match feature shapes")
    for i in model.encoder.use_encoder_idx:
        stride = model.encoder.feat_strides[i]
        if getattr(model.encoder, f"pos_embed{i}").shape != (1, (height // stride) * (width // stride), model.encoder.hidden_dim):
            raise RuntimeError(f"Rectangular position cache shape wrong at feature {i}")
    torch.cuda.reset_peak_memory_stats()
    rect, rect_secs = sweep(ca.RECTANGLE, "rectangle")
    write_gz(out / "rect_gpu.json.gz", rect)

    total = time.perf_counter() - started
    receipt = {
        "schema": "mmd-spatial-rect-c4-gpu-h600-v1", "status": "complete", "passed": True, "exit_code": 0,
        "git_commit": git_commit, "host": socket.gethostname(), "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "torchvision": torchvision.__version__, "fp32": True, "tf32": False, "batch": 1,
        "images": len(names), "limit": a.limit, "h600_manifest_sha256": export.HOLDOUT,
        "checkpoint_sha256": ca.CHECKPOINT_SHA256, "loaded_ema_sha256": loaded_sha,
        "frozen_cache_sha256": ca.C4_CANDIDATES_SHA256, "square_hw": list(ca.EXPECTED_SQUARE),
        "rectangle_hw": list(ca.RECTANGLE), "feature_shapes_h_w": shapes, "anchor_count": count,
        "position_extension": patch, "adapter_parity": {"images": len(parity_names), "exact": parity_exact,
                                                       "max_abs_delta": parity_max, "tolerance": PARITY_TOL},
        "square_vs_frozen_cache": cross_summary,
        "rows": {"square": sum(map(len, square.values())), "rect": sum(map(len, rect.values()))},
        "seconds_per_image": {"square": sum(sq_secs) / len(sq_secs), "rect": sum(rect_secs) / len(rect_secs)},
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved() / 2**20, "vram_free_at_start_mib": free_mib,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, "wall_seconds": total,
        "runtime_compatibility": runtime_compat, "optional_stubs": stubs,
        "artifacts": {"square": "square_gpu.json.gz", "rect": "rect_gpu.json.gz"},
        "limitations": ["no labels/AP in this stage", "square control is the same-GPU run, not the frozen cache",
                        "rectangle uses the in-memory position/anchor adapter admitted on CPU (attempt05)"]}
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    return receipt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0, help="smoke: first N manifest images")
    a = p.parse_args()
    try:
        r = run(a)
        print(json.dumps({"status": r["status"], "images": r["images"], "wall_seconds": r["wall_seconds"]}), flush=True)
    except BaseException as exc:
        out = a.output.resolve()
        if out.exists():
            (out / "failure.json").write_text(json.dumps({"status": "failed", "error": repr(exc),
                                                         "traceback": traceback.format_exc()}, indent=2) + "\n")
        raise


if __name__ == "__main__":
    main()
