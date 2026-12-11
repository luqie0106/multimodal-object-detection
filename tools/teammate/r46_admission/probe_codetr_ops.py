#!/usr/bin/env python3
"""Bounded CUDA operator probe for the pinned legacy Co-DETR runtime.

No dataset, checkpoint, or detector is loaded. The primary test calls MMCV's
compiled MultiScaleDeformableAttnFunction directly and runs real backward passes
with FP32 and explicit FP16 inputs. It also exercises the real attention module
with FP16 inputs from an autocast linear layer and the FP32 attention adapter.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import traceback
from pathlib import Path
from typing import Any, Callable


EXPECTED = {
    "python": "3.7.11",
    "torch": "1.11.0+cu113",
    "torchvision": "0.12.0+cu113",
    "torch_cuda": "11.3",
    "mmcv": "1.5.0",
    "mmdet": "2.25.3",
    "compute_capability": "7.5",
}


def safe_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_json(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def run_tensor_op(name: str, fn: Callable, report: dict, torch, device) -> bool:
    row = {"name": name, "ok": False}
    try:
        torch.cuda.reset_peak_memory_stats(device)
        tensors, loss, observations = fn()
        if loss is None or not torch.isfinite(loss).all().item():
            raise FloatingPointError("operator returned a missing or non-finite scalar loss")
        loss.backward()
        torch.cuda.synchronize(device)
        grad_rows = []
        for label, tensor in tensors:
            grad = tensor.grad
            grad_rows.append({
                "input": label,
                "grad_present": grad is not None,
                "grad_finite": bool(grad is not None and torch.isfinite(grad).all().item()),
                "grad_nonzero": bool(grad is not None and torch.count_nonzero(grad).item() > 0),
                "grad_norm_l2": float(grad.detach().float().norm().item()) if grad is not None else None,
            })
        if any(not row["grad_present"] or not row["grad_finite"] for row in grad_rows):
            raise FloatingPointError("at least one expected differentiable input has missing/non-finite gradient")
        row.update({"ok": True, **observations, "gradients": grad_rows,
                    "loss": float(loss.detach().float().item()),
                    "loss_dtype": str(loss.dtype), "loss_grad_fn": type(loss.grad_fn).__name__,
                    "backward_completed": True,
                    "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                    "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device))})
    except Exception as exc:
        row.update({"error": "%s: %s" % (type(exc).__name__, exc),
                    "traceback": traceback.format_exc()})
    report["ops"].append(safe_json(row))
    print(json.dumps(safe_json(row), ensure_ascii=False, allow_nan=False), flush=True)
    return bool(row["ok"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-json", type=Path, required=True,
                        help="Write a machine-readable result receipt")
    parser.add_argument("--cpu-version-only", action="store_true",
                        help="Check pinned Python/package versions without probing CUDA operators")
    args = parser.parse_args()
    report: dict[str, Any] = {
        "probe": "R46 Co-DETR legacy MMDetection/MMCV native operator admission",
        "expected": EXPECTED.copy(), "ops": [], "errors": [], "passed": False,
        "dataset_accessed": False, "checkpoint_loaded": False, "model_training": False,
    }
    try:
        import torch
        import torchvision
        import mmcv
        import mmdet

        runtime = {"python": platform.python_version(), "platform": platform.platform(),
                   "torch": torch.__version__, "torchvision": torchvision.__version__,
                   "torch_cuda": torch.version.cuda, "mmcv": mmcv.__version__,
                   "mmdet": mmdet.__version__}
        report["runtime"] = runtime
        mismatches = {key: {"expected": expected, "actual": runtime.get(key)}
                      for key, expected in EXPECTED.items()
                      if key != "compute_capability" and runtime.get(key) != expected}
        if mismatches:
            raise RuntimeError("pinned legacy runtime mismatch: %s" % mismatches)
        if args.cpu_version_only:
            report["scope"] = "CPU package-version check only; no CUDA/native operator probe"
            report["passed"] = True
        else:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable in the pinned Torch runtime")
            device = torch.device("cuda:0")
            prop = torch.cuda.get_device_properties(device)
            capability = "%d.%d" % (prop.major, prop.minor)
            runtime.update({"device": prop.name, "compute_capability": capability,
                            "total_memory_bytes": int(prop.total_memory),
                            "torch_cuda_arch_list": torch.cuda.get_arch_list()})
            if capability != EXPECTED["compute_capability"]:
                raise RuntimeError("expected an SM75 GPU, got %s (%s)" % (capability, prop.name))

            # Importing mmcv._ext confirms the binary extension is present;
            # successful calls below verify the actual CUDA symbols execute.
            import mmcv._ext as mmcv_ext
            from mmcv.cnn.bricks.transformer import build_attention
            from mmcv.ops.multi_scale_deform_attn import MultiScaleDeformableAttnFunction
            from mmcv.ops import roi_align, nms
            from codetr_fp32_attention import FP32MultiScaleDeformableAttention
            report["runtime"]["mmcv_extension"] = str(getattr(mmcv_ext, "__file__", "unknown"))

            b, queries, heads, head_dim, levels, points = 2, 32, 4, 8, 2, 4
            spatial_shapes = torch.tensor([[8, 8], [4, 4]], dtype=torch.long, device=device)
            level_start_index = torch.tensor([0, 64], dtype=torch.long, device=device)
            total_values = 80

            def deform_inputs(dtype):
                value = torch.randn((b, total_values, heads, head_dim), device=device,
                                    dtype=dtype, requires_grad=True)
                locations = torch.rand((b, queries, heads, levels, points, 2), device=device,
                                       dtype=dtype, requires_grad=True)
                attention_logits = torch.randn((b, queries, heads, levels, points), device=device,
                                               dtype=dtype, requires_grad=True)
                weights = attention_logits.flatten(-2).softmax(-1).view_as(attention_logits)
                return value, locations, attention_logits, weights

            def deform_case(dtype, use_amp=False):
                value, locations, logits, weights = deform_inputs(dtype)
                if use_amp:
                    with torch.cuda.amp.autocast(enabled=True, dtype=torch.float16):
                        amp_enabled = torch.is_autocast_enabled()
                        output = MultiScaleDeformableAttnFunction.apply(
                            value, spatial_shapes, level_start_index, locations, weights, 64)
                else:
                    output = MultiScaleDeformableAttnFunction.apply(
                        value, spatial_shapes, level_start_index, locations, weights, 64)
                    amp_enabled = False
                observations = {"input_dtypes": {"value": str(value.dtype),
                    "sampling_locations": str(locations.dtype), "attention_weights": str(weights.dtype)},
                    "output_dtype": str(output.dtype), "output_shape": list(output.shape),
                    "autocast_context_requested": use_amp,
                    "autocast_enabled_inside_context": amp_enabled}
                return [("value", value), ("sampling_locations", locations),
                        ("attention_logits", logits)], output.float().square().mean(), observations

            ok = True
            ok = run_tensor_op("mmcv_multiscale_deformable_attention_fp32",
                               lambda: deform_case(torch.float32), report, torch, device) and ok
            native_fp16 = run_tensor_op("mmcv_multiscale_deformable_attention_fp16_explicit",
                                        lambda: deform_case(torch.float16), report, torch, device)
            report["native_deform_attention_fp16_supported"] = native_fp16
            if not native_fp16:
                native_error = report["ops"][-1].get("error", "")
                expected = "ms_deform_attn_forward_cuda" in native_error and "not implemented for 'Half'" in native_error
                report["ops"][-1]["expected_unsupported_dtype"] = expected
                ok = expected and ok
            ok = run_tensor_op("mmcv_multiscale_deformable_attention_amp_dtype",
                               lambda: deform_case(torch.float32, use_amp=True), report, torch, device) and ok

            def module_case():
                attention = build_attention(dict(
                    type=FP32MultiScaleDeformableAttention.__name__, embed_dims=32,
                    num_heads=heads, num_levels=levels, num_points=points,
                    dropout=0, batch_first=True,
                )).to(device)
                projection = torch.nn.Linear(32, 32).to(device)
                query_input = torch.randn((b, queries, 32), device=device, requires_grad=True)
                value_input = torch.randn((b, total_values, 32), device=device, requires_grad=True)
                references = torch.rand((b, queries, levels, 2), device=device)
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    query = projection(query_input)
                    value = projection(value_input)
                    output = attention(query, value=value, reference_points=references,
                                       spatial_shapes=spatial_shapes, level_start_index=level_start_index)
                if query.dtype != torch.float16 or value.dtype != torch.float16 or output.dtype != torch.float16:
                    raise TypeError("The attention adapter did not preserve the surrounding FP16 AMP path.")
                observations = {"query_dtype": str(query.dtype), "value_dtype": str(value.dtype),
                                "projection_weight_dtype": str(attention.value_proj.weight.dtype),
                                "output_dtype": str(output.dtype), "output_shape": list(output.shape)}
                inputs = [("query_input", query_input), ("value_input", value_input),
                          ("surrounding_projection", projection.weight),
                          ("attention_value_projection", attention.value_proj.weight),
                          ("attention_sampling_offsets", attention.sampling_offsets.weight)]
                return inputs, output.float().square().mean(), observations

            ok = run_tensor_op("mmcv_attention_module_torch_amp_fp32_adapter", module_case,
                               report, torch, device) and ok

            def roi_case():
                feature = torch.randn((1, 4, 16, 16), device=device, requires_grad=True)
                rois = torch.tensor([[0, 1.0, 1.0, 12.0, 12.0]], device=device)
                output = roi_align(feature, rois, 3, 1.0, 2, "avg", True)
                observations = {"input_dtype": str(feature.dtype), "output_dtype": str(output.dtype),
                                "output_shape": list(output.shape), "aligned": True,
                                "sampling_ratio": 2}
                return [("feature", feature)], output.square().mean(), observations

            ok = run_tensor_op("mmcv_roi_align_fp32", roi_case, report, torch, device) and ok

            def nms_case():
                boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 9.0, 9.0],
                                      [20.0, 20.0, 30.0, 30.0]], device=device)
                scores = torch.tensor([0.9, 0.8, 0.7], device=device)
                detections, keep = nms(boxes, scores, 0.5)
                observations = {"input_dtype": str(boxes.dtype), "output_dtype": str(detections.dtype),
                                "detections_shape": list(detections.shape), "keep": keep.tolist()}
                return [], detections.float().square().mean(), observations

            # NMS is intentionally forward-only and has no differentiable input.
            def run_nms():
                return nms_case()
            nms_result = None
            try:
                torch.cuda.reset_peak_memory_stats(device)
                _, nms_loss, nms_obs = run_nms()
                if nms_loss is None or not torch.isfinite(nms_loss).item():
                    raise FloatingPointError("NMS returned non-finite detections")
                torch.cuda.synchronize(device)
                nms_result = {"name": "mmcv_nms_fp32", "ok": True, **nms_obs,
                              "forward_completed": True,
                              "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device))}
            except Exception as exc:
                nms_result = {"name": "mmcv_nms_fp32", "ok": False,
                              "error": "%s: %s" % (type(exc).__name__, exc),
                              "traceback": traceback.format_exc()}
                ok = False
            report["ops"].append(nms_result)
            print(json.dumps(safe_json(nms_result), ensure_ascii=False, allow_nan=False), flush=True)
            report["scope"] = "SM75 native-op probe only; no dataset, checkpoint, or detector training"
            report["passed"] = bool(ok)
    except Exception as exc:
        report["errors"].append({"error": "%s: %s" % (type(exc).__name__, exc),
                                 "traceback": traceback.format_exc()})
    finally:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(safe_json(report), ensure_ascii=False,
                                               indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({"passed": report["passed"], "receipt": str(args.output_json.resolve()),
                          "runtime": report.get("runtime"), "ops": report["ops"],
                          "errors": report["errors"]}, ensure_ascii=False,
                         allow_nan=False), file=sys.stderr, flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
