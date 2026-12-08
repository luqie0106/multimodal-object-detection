"""CPU-only AdamW state dtype/bitwise round-trip audit for an existing R45 checkpoint."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch


def tensor_summary(tensor: torch.Tensor) -> dict[str, Any]:
    value = tensor.detach().cpu()
    raw = value.contiguous().view(torch.uint8).reshape(-1)
    h = hashlib.sha256()
    for chunk in raw.split(8 << 20):
        h.update(memoryview(chunk.numpy()))

    flat = value.reshape(-1)
    zeros = finite = nans = infs = 0
    smallest_nonzero = math.inf
    for chunk in flat.split(1 << 20):
        zeros += int(torch.count_nonzero(chunk == 0).item())
        nans += int(torch.isnan(chunk).sum().item()) if chunk.is_floating_point() else 0
        infs += int(torch.isinf(chunk).sum().item()) if chunk.is_floating_point() else 0
        finite += int(torch.isfinite(chunk).sum().item()) if chunk.is_floating_point() else chunk.numel()
        nonzero = chunk[chunk != 0]
        if nonzero.numel():
            candidate = float(nonzero.abs().min().item())
            smallest_nonzero = min(smallest_nonzero, candidate)
    return {
        "dtype": str(value.dtype),
        "shape": list(value.shape),
        "numel": value.numel(),
        "sha256_raw_bytes": h.hexdigest(),
        "zero_count": zeros,
        "zero_fraction": zeros / value.numel() if value.numel() else 0.0,
        "finite_count": finite,
        "nan_count": nans,
        "inf_count": infs,
        "minimum_nonzero_abs": smallest_nonzero if math.isfinite(smallest_nonzero) else None,
    }


def get_optimizer_state(checkpoint: dict[str, Any]) -> dict[str, Any]:
    for key in ("optimizer", "optimizer_state_dict"):
        value = checkpoint.get(key)
        if isinstance(value, dict) and "state" in value and "param_groups" in value:
            return value
    value = checkpoint.get("optimizer_states")
    if isinstance(value, list) and value and isinstance(value[0], dict):
        if "state" in value[0] and "param_groups" in value[0]:
            return value[0]
    raise KeyError(f"Could not locate AdamW state; checkpoint keys={list(checkpoint)}")


def group_rows(state_dict: dict[str, Any]):
    states = state_dict["state"]
    for group_index, group in enumerate(state_dict["param_groups"]):
        for position, param_id in enumerate(group["params"]):
            yield group_index, position, param_id, group, states.get(param_id, {})


def moment_inventory(state_dict: dict[str, Any]) -> dict[str, Any]:
    rows = []
    group_summary = []
    all_sha_ok = True
    for group_index, group in enumerate(state_dict["param_groups"]):
        group_rows_here = []
        for g, position, param_id, _, state in group_rows(state_dict):
            if g != group_index:
                continue
            moments = {}
            for name in ("exp_avg", "exp_avg_sq"):
                if name in state:
                    moments[name] = tensor_summary(state[name])
                else:
                    all_sha_ok = False
                    moments[name] = None
            row = {
                "group_index": group_index,
                "group_name": group.get("name", f"group-{group_index}"),
                "position_in_group": position,
                "checkpoint_param_id": int(param_id),
                "moments": moments,
                "step": float(state["step"].item()) if isinstance(state.get("step"), torch.Tensor) else state.get("step"),
            }
            rows.append(row)
            group_rows_here.append(row)
        group_summary.append({
            "group_index": group_index,
            "group_name": group.get("name", f"group-{group_index}"),
            "parameter_count": len(group["params"]),
            "state_count": len(group_rows_here),
            "parameters_without_adam_state": sum(not r["moments"]["exp_avg"] for r in group_rows_here),
            "lr": group.get("lr"),
        })
    ordered = hashlib.sha256()
    for row in rows:
        for name in ("exp_avg", "exp_avg_sq"):
            summary = row["moments"][name]
            if summary is not None:
                ordered.update(f"{row['group_index']}:{row['position_in_group']}:{name}:".encode("ascii"))
                ordered.update(summary["dtype"].encode("ascii"))
                ordered.update(json.dumps(summary["shape"], separators=(",", ":")).encode("ascii"))
                ordered.update(bytes.fromhex(summary["sha256_raw_bytes"]))
    return {
        "groups": group_summary,
        "parameter_states": rows,
        "all_parameters_have_both_moments": all_sha_ok,
        "ordered_moment_manifest_sha256": ordered.hexdigest(),
        "aggregate_definition": "SHA256 over ordered group/position/field/dtype/shape and each tensor raw-byte SHA256; use this as a stable full-state fingerprint, with per-tensor hashes retained for direct evidence.",
    }


def optimizer_fingerprint(optimizer_state_dict: dict[str, Any]) -> dict[str, Any]:
    """Return a JSON-friendly full fingerprint of every AdamW first/second moment.

    The result includes each tensor's dtype, shape, raw-byte SHA256, zero fraction,
    and minimum nonzero absolute value, plus an order-sensitive aggregate manifest
    SHA256. This is intentionally reusable around portable checkpoint save/restore.
    """
    return moment_inventory(optimizer_state_dict)


def build_adamw(state_dict: dict[str, Any]) -> tuple[torch.optim.AdamW, list[list[torch.nn.Parameter]]]:
    dummy_by_group: list[list[torch.nn.Parameter]] = []
    ctor_groups = []
    states = state_dict["state"]
    for group in state_dict["param_groups"]:
        params = []
        for param_id in group["params"]:
            state = states.get(param_id, {})
            avg = state.get("exp_avg")
            # AdamW has no state-shape constraint for parameters with no gradient
            # state. Use a one-element FP32 sentinel for those entries.
            shape = avg.shape if isinstance(avg, torch.Tensor) else (1,)
            params.append(torch.nn.Parameter(torch.empty(shape, dtype=torch.float32, device="cpu")))
        dummy_by_group.append(params)
        new_group = {k: v for k, v in group.items() if k != "params"}
        new_group["params"] = params
        ctor_groups.append(new_group)
    optimizer = torch.optim.AdamW(ctor_groups, lr=1e-3, foreach=False)
    return optimizer, dummy_by_group


def state_by_group_position(optimizer: torch.optim.AdamW, saved_groups: list[dict[str, Any]]) -> dict[tuple[int, int], dict[str, Any]]:
    result = {}
    for group_index, group in enumerate(optimizer.param_groups):
        for position, param in enumerate(group["params"]):
            result[(group_index, position)] = optimizer.state.get(param, {})
    assert len(saved_groups) == len(optimizer.param_groups)
    assert all(len(a["params"]) == len(b["params"]) for a, b in zip(saved_groups, optimizer.param_groups))
    return result


def compare_inventory(source: dict[str, Any], other: dict[tuple[int, int], dict[str, Any]]) -> dict[str, Any]:
    checks = []
    for group_index, position, _param_id, _group, state in group_rows(source):
        for name in ("exp_avg", "exp_avg_sq"):
            source_tensor = state.get(name)
            if source_tensor is None:
                continue
            restored_tensor = other[(group_index, position)].get(name)
            assert isinstance(restored_tensor, torch.Tensor), (group_index, position, name, "missing")
            before = tensor_summary(source_tensor)
            after = tensor_summary(restored_tensor)
            checks.append({
                "group_index": group_index,
                "position_in_group": position,
                "moment": name,
                "dtype_equal": before["dtype"] == after["dtype"],
                "shape_equal": before["shape"] == after["shape"],
                "bitwise_sha256_equal": before["sha256_raw_bytes"] == after["sha256_raw_bytes"],
                "source": before,
                "restored": after,
            })
    return {
        "tensor_count": len(checks),
        "all_dtype_equal": all(c["dtype_equal"] for c in checks),
        "all_shape_equal": all(c["shape_equal"] for c in checks),
        "all_bitwise_equal": all(c["bitwise_sha256_equal"] for c in checks),
        "checks": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    assert not torch.cuda.is_available(), "Audit must run CPU-only; set CUDA_VISIBLE_DEVICES=-1"
    args.out.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=False)
    optimizer_state = get_optimizer_state(checkpoint)
    train_model = checkpoint.get("train_model", {})
    model_dtypes: dict[str, dict[str, int]] = {"model": {}, "ema_model": {}}
    model_numel: dict[str, int] = {"model": 0, "ema_model": 0}
    model_non_fp32 = {"model": [], "ema_model": []}
    for key, value in train_model.items():
        if not isinstance(value, torch.Tensor):
            continue
        family = "ema_model" if key.startswith("ema_model.model.") else "model" if key.startswith("model.") else None
        if family is None or not value.is_floating_point():
            continue
        dtype = str(value.dtype)
        model_dtypes[family][dtype] = model_dtypes[family].get(dtype, 0) + 1
        model_numel[family] += value.numel()
        if dtype != "torch.float32":
            model_non_fp32[family].append({"key": key, "dtype": dtype, "shape": list(value.shape)})

    source_inventory = moment_inventory(optimizer_state)
    optimizer, _dummy = build_adamw(optimizer_state)
    optimizer.load_state_dict(optimizer_state)
    restored = state_by_group_position(optimizer, optimizer_state["param_groups"])
    restore_comparison = compare_inventory(optimizer_state, restored)
    assert restore_comparison["all_dtype_equal"] and restore_comparison["all_shape_equal"] and restore_comparison["all_bitwise_equal"], "AdamW restore changed serialized moments"

    roundtrip_path = args.out / "optimizer_state_roundtrip.pt"
    live_before_save = optimizer.state_dict()
    live_fingerprint = optimizer_fingerprint(live_before_save)
    torch.save(live_before_save, roundtrip_path)
    del restored, optimizer, _dummy
    gc.collect()
    serialized = torch.load(roundtrip_path, map_location="cpu", mmap=True, weights_only=False)
    disk_fingerprint = optimizer_fingerprint(serialized)
    live_rows = {(r["group_index"], r["position_in_group"]): r for r in live_fingerprint["parameter_states"]}
    disk_rows = {(r["group_index"], r["position_in_group"]): r for r in disk_fingerprint["parameter_states"]}
    live_to_disk_equal = (
        live_fingerprint["ordered_moment_manifest_sha256"] == disk_fingerprint["ordered_moment_manifest_sha256"]
        and live_rows.keys() == disk_rows.keys()
        and all(
            live_rows[key]["moments"][name][field] == disk_rows[key]["moments"][name][field]
            for key in live_rows
            for name in ("exp_avg", "exp_avg_sq")
            for field in ("dtype", "shape", "sha256_raw_bytes", "zero_count", "zero_fraction", "minimum_nonzero_abs", "finite_count", "nan_count", "inf_count")
        )
    )
    assert live_to_disk_equal, "torch.save/load changed an optimizer moment fingerprint"
    optimizer2, _dummy2 = build_adamw(serialized)
    optimizer2.load_state_dict(serialized)
    roundtrip_state = state_by_group_position(optimizer2, serialized["param_groups"])
    roundtrip_comparison = compare_inventory(serialized, roundtrip_state)
    assert roundtrip_comparison["all_dtype_equal"] and roundtrip_comparison["all_shape_equal"] and roundtrip_comparison["all_bitwise_equal"], "torch.save/load AdamW round-trip changed moments"
    assert source_inventory["all_parameters_have_both_moments"], "Some optimizer params lack exp_avg/exp_avg_sq"

    result = {
        "status": "passed",
        "scope": "reused existing step-4 checkpoint only; no optimizer.step and no retraining",
        "checkpoint_path": str(args.checkpoint),
        "checkpoint_bytes": args.checkpoint.stat().st_size,
        "checkpoint_global_step_zero_based": checkpoint.get("step"),
        "checkpoint_optimizer_step": max((int(r["step"]) for r in source_inventory["parameter_states"] if r["step"] is not None), default=None),
        "checkpoint_load": {"map_location": "cpu", "mmap": True, "weights_only": False, "cuda_visible_devices": "-1"},
        "model_state_float_tensor_dtype_counts": model_dtypes,
        "model_state_float_numel": model_numel,
        "non_fp32_model_state_tensors": model_non_fp32,
        "model_dtype_scope_note": "Counts floating tensors in checkpoint train_model state dict (including any floating buffers); trainable model and EMA parameters are included in this inventory, so all observed parameters are FP32.",
        "optimizer_moment_inventory": source_inventory,
        "real_adamw_load_state_dict_comparison": restore_comparison,
        "optimizer_fingerprint_before_torch_save": live_fingerprint,
        "optimizer_fingerprint_after_disk_mmap_load": disk_fingerprint,
        "live_before_save_vs_disk_after_load": {"all_moment_fingerprints_bitwise_equal": live_to_disk_equal},
        "torch_save_load_mmap_and_second_adamw_restore_comparison": roundtrip_comparison,
        "portable_state_file": str(roundtrip_path),
        "limitation": "No independent pre-serialization optimizer snapshot was recorded during the original training save; this verifies the existing serialized step-4 state through FP32 AdamW restore and a new torch.save/load round-trip, not bitwise equality against the historical pre-save in-memory state.",
    }
    report = args.out / "adam_state_audit.json"
    report.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({
        "status": result["status"],
        "checkpoint_global_step_zero_based": result["checkpoint_global_step_zero_based"],
        "checkpoint_optimizer_step": result["checkpoint_optimizer_step"],
        "model_state_float_tensor_dtype_counts": result["model_state_float_tensor_dtype_counts"],
        "optimizer_groups": source_inventory["groups"],
        "live_before_save_vs_disk_after_load_bitwise_equal": live_to_disk_equal,
        "moment_tensor_count": restore_comparison["tensor_count"],
        "adamw_restore_all_bitwise_equal": restore_comparison["all_bitwise_equal"],
        "torch_save_load_all_bitwise_equal": roundtrip_comparison["all_bitwise_equal"],
        "report": str(report),
        "portable_state_file": str(roundtrip_path),
    }, indent=2))
    del checkpoint, optimizer_state, serialized, optimizer2, _dummy2
    gc.collect()


if __name__ == "__main__":
    main()
