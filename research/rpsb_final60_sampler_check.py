"""Tiny CPU-only numeric check of the RPSB sampler coordinate convention.

This is an operator check, not a model-accuracy, training, or learned-alignment test.
It runs the production EffectiveScaleFusion implementation with controlled weights.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import socket
import time
from pathlib import Path

import torch

ROOT = Path(os.environ.get("MMD_ROOT", Path(__file__).resolve().parents[1])).resolve()


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def set_offset(module, dx_cells: float, dy_cells: float) -> None:
    raw_x = math.atanh(dx_cells / module.limit)
    raw_y = math.atanh(dy_cells / module.limit)
    with torch.no_grad():
        module.offset.weight.zero_()
        module.offset.bias.copy_(torch.tensor([raw_x, raw_y] * module.points))
        module.weight.weight.zero_()
        module.weight.bias.zero_()
        module.rgb_red.weight.zero_()
        module.rgb_red.bias.zero_()
        module.gate.weight.zero_()
        module.gate.bias.fill_(2.0)
        module.proj.weight.fill_(1.0)
        module.proj.bias.zero_()


def shifted_impulse(stride: int, dx: int, dy: int) -> dict:
    from research.rpsb.model import EffectiveScaleFusion

    side = 1024 // stride
    module = EffectiveScaleFusion(1, 1, stride, 80, points=4, mid=1).cpu().eval()
    set_offset(module, dx, dy)
    center = side // 2
    ir = torch.zeros(1, 1, side, side)
    ir[0, 0, center + dy, center + dx] = 1.0
    rgb = torch.zeros_like(ir)
    valid = torch.ones(1, 1, side, side)
    with torch.inference_mode():
        out = module(rgb, ir, valid)
    value = float(out[0, 0, center, center])
    expected = 1.0 / (1.0 + math.exp(-2.0))
    if not math.isclose(value, expected, rel_tol=0.0, abs_tol=2e-6):
        raise AssertionError(f"stride={stride} dx={dx} dy={dy}: {value} != {expected}")
    return {"stride": stride, "input_px": stride, "offset_feature_cells_xy": [dx, dy],
            "single_impulse_output": value, "expected_sigmoid_gate": expected, "pass": True}


def boundary_checks() -> dict:
    from research.rpsb.model import EffectiveScaleFusion

    module = EffectiveScaleFusion(1, 1, 8, 80, points=4, mid=1).cpu().eval()
    side = 128
    rgb = torch.full((1, 1, side, side), 0.125)
    ir = torch.zeros_like(rgb)
    valid = torch.ones_like(rgb)
    # Exact top-left endpoint with align_corners=True and zero offset.
    ir[0, 0, 0, 0] = 1.0
    set_offset(module, 0.0, 0.0)
    with torch.inference_mode():
        endpoint = float(module(rgb, ir, valid)[0, 0, 0, 0])
    expected_endpoint = 0.125 + 1.0 / (1.0 + math.exp(-2.0))
    if not math.isclose(endpoint, expected_endpoint, rel_tol=0.0, abs_tol=2e-6):
        raise AssertionError(f"corner endpoint: {endpoint} != {expected_endpoint}")

    # A point one cell outside has zero sampled validity; test with nonzero bias.
    set_offset(module, -1.0, -1.0)
    with torch.no_grad():
        module.proj.bias.fill_(0.25)
    with torch.inference_mode():
        outside = float(module(rgb, ir, valid)[0, 0, 0, 0])
    if not math.isclose(outside, 0.125, rel_tol=0.0, abs_tol=2e-6):
        raise AssertionError(f"outside sample leaked residual: {outside}")

    # At an in-bounds location with validity zero, nonzero feature and bias
    # must also contribute nothing.
    set_offset(module, 0.0, 0.0)
    valid.zero_()
    with torch.no_grad():
        module.proj.bias.fill_(0.25)
    with torch.inference_mode():
        invalid_inside = float(module(rgb, ir, valid)[0, 0, 0, 0])
    if not math.isclose(invalid_inside, 0.125, rel_tol=0.0, abs_tol=2e-6):
        raise AssertionError(f"invalid in-bounds sample leaked residual: {invalid_inside}")

    # At x=-0.5, half of the bilinear stencil is valid. With zero features,
    # the validity-weighted projection bias contributes exactly bias * 0.5.
    ir.zero_()
    valid.fill_(1.0)
    set_offset(module, -0.5, 0.0)
    with torch.no_grad():
        module.proj.bias.fill_(0.25)
    with torch.inference_mode():
        partial = float(module(rgb, ir, valid)[0, 0, 0, 0])
    expected_partial = 0.125 + 1.0 / (1.0 + math.exp(-2.0)) * 0.25 * 0.5
    if not math.isclose(partial, expected_partial, rel_tol=0.0, abs_tol=2e-6):
        raise AssertionError(f"partial valid bias: {partial} != {expected_partial}")
    return {"align_corners_top_left_endpoint": {"observed": endpoint, "expected": expected_endpoint},
            "fully_outside_nonzero_bias": {"observed": outside, "expected": 0.125},
            "inside_invalid_nonzero_feature_and_bias": {"observed": invalid_inside, "expected": 0.125},
            "half_valid_projection_bias": {"observed": partial, "expected": expected_partial},
            "pass": True}


def main() -> None:
    started = time.monotonic()
    torch.set_num_threads(1)
    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA was initialized; this check must remain CPU-only")
    rows = [shifted_impulse(s, dx, dy) for s in (8, 16, 32)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
    receipt = {
        "schema": "mmd-rpsb-sampler-cpu-check-v1",
        "device": "cpu",
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "cpu_threads": torch.get_num_threads(),
        "elapsed_seconds": time.monotonic() - started,
        "cuda_initialized": torch.cuda.is_initialized(),
        "torch_version": torch.__version__,
        "script_sha256": os.environ.get("SAMPLER_CHECK_SCRIPT_SHA256", "not-provided"),
        "model_source_sha256": sha(ROOT / "research/rpsb/model.py"),
        "operator": "EffectiveScaleFusion.forward from research/rpsb/model.py",
        "single_impulse_cases": rows,
        "boundary_and_mask_bias": boundary_checks(),
        "interpretation": "Operator coordinate, padding and effective-mask bias semantics passed; no learned-offset or accuracy claim.",
    }
    print(json.dumps(receipt, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
