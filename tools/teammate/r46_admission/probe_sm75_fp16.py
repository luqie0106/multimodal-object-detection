#!/usr/bin/env python3
"""First-stage CUDA/FP16 operator admission probe for ECDet-X / EdgeCrafter.

Run on the target host with --source-root pointing at code/ecdetseg. This script
does not load a dataset or checkpoint. Every probe is an actual forward/backward
pass; a missing native deformable-attention implementation is a hard failure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import traceback
from pathlib import Path
from typing import Any


def _run(name, fn, report, torch, device):
    row = {"name": name, "ok": False}
    try:
        torch.cuda.reset_peak_memory_stats(device)
        with torch.autocast("cuda", dtype=torch.float16):
            autocast_enabled = torch.is_autocast_enabled("cuda")
            autocast_dtype = str(torch.get_autocast_dtype("cuda"))
            out = fn()
        if isinstance(out, (tuple, list)):
            tensors = [x for x in out if torch.is_tensor(x)]
            loss = sum(x.float().square().mean() for x in tensors)
        else:
            tensors = [out] if torch.is_tensor(out) else []
            loss = out.float().square().mean() if tensors else None
        if loss is None or not torch.isfinite(loss).item():
            raise ValueError("probe did not produce a finite tensor loss")
        loss.backward()
        torch.cuda.synchronize(device)
        row.update(ok=True, output_dtypes=[str(x.dtype) for x in tensors],
                   output_shapes=[list(x.shape) for x in tensors],
                   outputs_require_grad=[bool(x.requires_grad) for x in tensors],
                   loss_dtype=str(loss.dtype),
                   loss_grad_fn=type(loss.grad_fn).__name__ if loss.grad_fn is not None else None,
                   autocast_enabled=autocast_enabled,
                   autocast_dtype=autocast_dtype,
                   backward_completed=True,
                   peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)))
        report["ops"].append(row)
        return True
    except Exception as exc:
        row.update(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        report["ops"].append(row)
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-root", required=True, type=Path,
                    help="Remote checkout's code/ecdetseg directory")
    ap.add_argument("--output", type=Path, default=Path("sm75_fp16_admission.json"))
    args = ap.parse_args()
    report: dict[str, Any] = {
        "probe": "R46 ECDet-X first-stage SM75 CUDA + FP16 admission",
        "source_root": str(args.source_root), "expected": {"compute_capability": "7.5", "torch": "2.6.x"},
        "ops": [], "errors": [], "passed": False,
    }
    try:
        root = args.source_root.resolve(strict=True)
        if not root.is_dir():
            raise NotADirectoryError(root)
        relevant = [root / "engine" / "edgecrafter" / "decoder.py",
                    root / "engine" / "edgecrafter" / "utils.py"]
        for p in relevant:
            if not p.is_file():
                raise FileNotFoundError(p)
        report["source_files"] = {}
        report["expected"]["repository_commit"] = "d8752b75c9beaecfcdd0e5cd207bae3b6946ae23"
        expected_blobs = {
            "decoder.py": "4c961d8e219d1f811e7070fce0a069f7156335b6",
            "utils.py": "d8a5e736664d2868d68a8b0214cde846b8975631",
        }
        actual_blobs = {}
        for p in relevant:
            data = p.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
            actual_blobs[p.name] = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        report["source_blob_sha1_lf_normalized"] = actual_blobs
        report["source_blob_verification"] = {
            name: {"expected": digest, "actual": actual_blobs.get(name), "match": actual_blobs.get(name) == digest}
            for name, digest in expected_blobs.items()
        }
        if any(actual_blobs.get(name) != digest for name, digest in expected_blobs.items()):
            raise RuntimeError(f"source file Git blob mismatch after CRLF-to-LF normalization: {report['source_blob_verification']}")
        attention_files = [p for p in root.rglob("*.py")
                           if "ecvit" in str(p).lower() or "attention" in p.name.lower()]
        for p in [*relevant, *attention_files]:
            if p.is_file():
                report["source_files"][str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        import torch
        import torch.nn.functional as F
        sys.path.insert(0, str(root))
        from engine.edgecrafter.decoder import MSDeformableAttention
        from engine.edgecrafter.utils import deformable_attention_core_func
        report["runtime"] = {"python": sys.version, "platform": platform.platform(),
                             "torch": torch.__version__, "cuda_build": torch.version.cuda,
                             "cuda_available": torch.cuda.is_available()}
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        device = torch.device("cuda")
        prop = torch.cuda.get_device_properties(device)
        report["runtime"].update(device=prop.name, compute_capability=f"{prop.major}.{prop.minor}",
                                 total_memory_bytes=prop.total_memory, wheel_arches=torch.cuda.get_arch_list(),
                                 native_bf16=torch.cuda.is_bf16_supported(including_emulation=False))
        if (prop.major, prop.minor) != (7, 5) or "2080 Ti" not in prop.name:
            raise RuntimeError(f"expected SM 7.5, got {prop.major}.{prop.minor} ({prop.name})")
        if not torch.__version__.split("+")[0].startswith("2.6."):
            raise RuntimeError(f"expected PyTorch 2.6.x, got {torch.__version__}")
        dev = device

        def linear():
            x = torch.randn(2, 64, 256, device=dev, requires_grad=True)
            m = torch.nn.Linear(256, 256, device=dev)
            return m(x)

        def layernorm():
            x = torch.randn(2, 64, 256, device=dev, requires_grad=True)
            return torch.nn.LayerNorm(256, device=dev)(x)

        def softmax():
            x = torch.randn(2, 8, 64, 64, device=dev, requires_grad=True)
            return F.softmax(x, dim=-1)

        def grid_sample():
            x = torch.randn(2, 32, 32, 32, device=dev, dtype=torch.float16, requires_grad=True)
            grid = (torch.rand(2, 24, 24, 2, device=dev, dtype=torch.float16, requires_grad=True) * 2 - 1)
            return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

        def interpolate():
            x = torch.randn(2, 32, 32, 32, device=dev, requires_grad=True)
            return F.interpolate(x, size=(48, 48), mode="bilinear", align_corners=False)

        def multihead_attention():
            module = torch.nn.MultiheadAttention(256, 8, batch_first=True, device=dev)
            x = torch.randn(2, 64, 256, device=dev, requires_grad=True)
            return module(x, x, x, need_weights=False)[0]

        def scaled_dot_product():
            inputs = [torch.randn(1, 6, 128, 64, device=dev, dtype=torch.float16, requires_grad=True)
                      for _ in range(3)]
            return F.scaled_dot_product_attention(*inputs)

        ok = True
        for name, fn in (("linear_matmul", linear), ("layer_norm", layernorm),
                         ("softmax", softmax), ("grid_sample", grid_sample),
                         ("interpolate_bilinear", interpolate), ("scaled_dot_product_attention", scaled_dot_product),
                         ("torch_multihead_attention", multihead_attention)):
            ok = _run(name, fn, report, torch, dev) and ok

        shapes = [(8, 8), (4, 4)]

        def deform():
            b, q, heads, dim, points = 1, 32, 4, 16, 4
            value = torch.randn(b, 80, heads, dim, device=dev, dtype=torch.float16, requires_grad=True)
            locations = torch.rand(b, q, heads, 2, points, 2, device=dev, dtype=torch.float16, requires_grad=True)
            weights = torch.rand(b, q, heads, 2, points, device=dev, dtype=torch.float16, requires_grad=True)
            weights = weights / weights.sum(dim=(-1, -2), keepdim=True)
            return deformable_attention_core_func(value, shapes, locations, weights)

        def full_deformable_attention():
            module = MSDeformableAttention(embed_dim=64, num_heads=4, num_levels=2, num_points=[3, 6]).to(dev)
            query = torch.randn(1, 32, 64, device=dev, dtype=torch.float16, requires_grad=True)
            memory = torch.randn(1, 4, 16, 80, device=dev, dtype=torch.float16, requires_grad=True)
            per_level_values = memory.split([64, 16], dim=-1)
            refs = torch.rand(1, 32, 1, 4, device=dev, dtype=torch.float16, requires_grad=True)
            return module(query, refs, per_level_values, shapes)

        ok = _run("native_ms_deformable_attention", deform, report, torch, dev) and ok
        ok = _run("decoder_MSDeformableAttention", full_deformable_attention, report, torch, dev) and ok
        report["passed"] = bool(ok and all(x["ok"] for x in report["ops"]))
    except Exception as exc:
        report["errors"].append({"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"passed": report["passed"], "json": str(args.output.resolve()),
                          "ops": report["ops"], "errors": report["errors"]},
                         ensure_ascii=False, indent=2), file=sys.stderr)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
