#!/usr/bin/env python3
"""Recheck the saved BF16 continuation pair without replaying fresh batches."""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import socket
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import train_admission as admission
from admission_core import (
    capture_rng_state,
    json_value,
    restore_rng_state,
    state_diff_report,
    update_once,
)
from gpu_budget import DEFAULT_LEDGER, begin_attempt, finish_attempt, record_batch_attempt
from train_admission import (
    OFFICIAL_CHECKPOINT_SHA256 as OFFICIAL_WEIGHT_SHA256,
    STATE_KEYS,
    atomic_torch_save,
    build_solver,
    configure_formal_scheduler,
    file_sha256,
    require_time_remaining,
    resource_peak_snapshot,
    seed_all,
    selected_state,
    verify_raw_loss_guard,
)


TOLERANCE = 1e-4
ATTEMPT_SECONDS = 120.0
ATTEMPT_BATCH_LIMIT = 4  # The ledger requires room for one replay pair; this job consumes two.
PROBE_DIRECTORY = Path(
    "/home/luqie/projects/mmd/runs/research/ecdet_x_migration_20261209/gpu-admission-bf16-01"
)
MIGRATION_ROOT = Path("/home/luqie/projects/mmd/runs/research/ecdet_x_migration_20261209")
TRAINING_RECEIPT = PROBE_DIRECTORY / "admission_receipt.json"
PROBE_CHECKPOINT = PROBE_DIRECTORY / "resume_probe.pth"
CPU_LOAD_RECEIPT = MIGRATION_ROOT / "tx-cpu-load-04/cpu-load/receipt.json"
CONFIG = MIGRATION_ROOT / "config-overlay-03/ecdet/ecdet_x_tx_1024_mmd_formal.yml"
SOURCE_ROOT = MIGRATION_ROOT / "source-guarded-04/ecdetseg"
SOURCE_PATCH_RECEIPT = MIGRATION_ROOT / "source-guarded-04/prepare_source_receipt.json"
OFFICIAL_CHECKPOINT = MIGRATION_ROOT / "ecdet_x_o3652coco.pth"


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def compare_components(expected: dict[str, Any], actual: dict[str, Any], torch):
    return {
        key: state_diff_report(expected[key], actual[key], torch)
        for key in STATE_KEYS
    }


def summarized_update(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": row.get("step"),
        "loss": row.get("loss"),
        "loss_ddf_dn_3": row.get("loss_components", {}).get("loss_ddf_dn_3"),
        "grad_finite": row.get("grad_finite"),
        "grad_norm_l2": row.get("grad_norm_l2"),
        "optimizer_step_executed": row.get("optimizer_step_executed"),
        "effective_optimizer_update": row.get("effective_optimizer_update"),
        "ema_updated_for_optimizer_step": row.get("ema_updated_for_optimizer_step"),
        "ema_updates": row.get("ema_updates"),
        "ema_max_abs_delta": row.get("ema_max_abs_delta"),
        "parameter_max_abs_delta": row.get("parameter_max_abs_delta"),
        "gradient_probe_parameter": row.get("gradient_probe_parameter"),
        "lr_applied_by_group": row.get("lr_applied_by_group"),
        "lr_after_scheduler_by_group": row.get("lr_after_scheduler_by_group"),
        "scaler": row.get("scaler"),
        "model_output_dtypes": row.get("model_output_dtypes"),
    }


def optimizer_step_counters(solver_state: dict[str, Any]) -> list[int | float]:
    values = set()
    for state in solver_state.get("optimizer", {}).get("state", {}).values():
        value = state.get("step") if isinstance(state, dict) else None
        if hasattr(value, "detach"):
            value = value.detach().cpu().item()
        if value is not None:
            values.add(int(value) if float(value).is_integer() else float(value))
    return sorted(values)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--attempt-id", default="bf16-recovery-01")
    args = parser.parse_args()

    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite recovery output: {output}")
    if output.parent.resolve() != MIGRATION_ROOT.resolve():
        raise ValueError(f"recovery output must be directly under {MIGRATION_ROOT}")
    output.mkdir(parents=True, exist_ok=False)
    receipt_path = output / "admission_receipt.json"
    checkpoint_path = output / "admission_last.pth"
    report: dict[str, Any] = {
        "status": "failed", "stage": "ecdet_x_bf16_saved_pair_recovery",
        "host": socket.gethostname(), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "errors": [], "test1000_read": False, "amp_dtype": "bfloat16",
        "scaler_policy": "explicitly disabled for BF16",
        "fresh_training_replayed": False,
    }
    started_at = time.time()
    gpu_started: float | None = None
    lock_fd: int | None = None
    budget_attempt: dict[str, Any] | None = None
    budget_before: dict[str, Any] | None = None
    budget_after: dict[str, Any] | None = None
    solver_b = None
    try:
        if socket.gethostname() != "luqie-TX-linux":
            raise RuntimeError("saved-pair recovery is restricted to Tianxuan Linux")
        if not all(path.is_file() for path in (
                TRAINING_RECEIPT, PROBE_CHECKPOINT, CPU_LOAD_RECEIPT,
                CONFIG, SOURCE_PATCH_RECEIPT, OFFICIAL_CHECKPOINT)):
            raise FileNotFoundError("a pinned recovery input is missing")

        prior_receipt = read_json(TRAINING_RECEIPT)
        cpu_receipt = read_json(CPU_LOAD_RECEIPT)
        source_patch_receipt = read_json(SOURCE_PATCH_RECEIPT)
        probe_sha = file_sha256(PROBE_CHECKPOINT)
        if (prior_receipt.get("status") != "failed"
                or not any("restored replay diverged at pair 0" in str(row.get("message", ""))
                           for row in prior_receipt.get("errors", []))):
            raise ValueError("the pinned BF16 source attempt is not the expected preserved failed replay receipt")
        if (prior_receipt.get("amp_dtype") != "bfloat16"
                or prior_receipt.get(
                    "test1000_read", prior_receipt.get("data_contract", {}).get("test1000_read")
                ) is not False):
            raise ValueError("the pinned source receipt does not bind the BF16/Test1000 boundary")
        prior_updates = prior_receipt.get("updates", [])
        effective_prior = [row for row in prior_updates if row.get("effective_optimizer_update")]
        if (len(prior_updates) != 3 or len(effective_prior) < 2
                or any(not row.get("grad_finite") for row in prior_updates)):
            raise ValueError("the pinned receipt lacks three finite fresh updates and two effective updates")
        if prior_receipt.get("resume_probe_checkpoint", {}).get("sha256") != probe_sha:
            raise ValueError("saved probe checkpoint SHA differs from the original failed receipt")
        if (cpu_receipt.get("status") != "passed" or cpu_receipt.get("cuda_initialized") is not False
                or not cpu_receipt.get("initialization", {}).get("strict_load")):
            raise ValueError("the existing CPU04 strict-load receipt is not reusable")
        if file_sha256(CONFIG) != prior_receipt.get("config_sha256"):
            raise ValueError("fixed formal config differs from the saved probe checkpoint")
        raw_loss_guard = verify_raw_loss_guard(SOURCE_ROOT, SOURCE_PATCH_RECEIPT)
        if raw_loss_guard.get("criterion_sha256") != prior_receipt.get("raw_loss_guard", {}).get("criterion_sha256"):
            raise ValueError("FP32 criterion source differs from the saved probe checkpoint")

        report.update(
            source_root=str(SOURCE_ROOT), source_patch_receipt=str(SOURCE_PATCH_RECEIPT),
            source_patch_id=raw_loss_guard["patch_id"], raw_loss_guard=raw_loss_guard,
            config=str(CONFIG), config_sha256=file_sha256(CONFIG),
            weight_sha256=OFFICIAL_WEIGHT_SHA256,
            initialization=prior_receipt.get("initialization"),
            data_contract=prior_receipt.get("data_contract"),
            source_fresh_training_receipt={
                "path": str(TRAINING_RECEIPT), "status": prior_receipt["status"],
                "sha256": file_sha256(TRAINING_RECEIPT),
                "probe_checkpoint_path": str(PROBE_CHECKPOINT), "probe_checkpoint_sha256": probe_sha,
                "fresh_updates_count": len(prior_updates),
                "fresh_effective_updates_count": len(effective_prior),
                "reused_fresh_updates": [summarized_update(row) for row in prior_updates],
                "preserved_prior_failure_summary": str(
                    prior_receipt["errors"][0].get("message", "")
                ).split(": ", 1)[0],
            },
            cpu_load_receipt={"path": str(CPU_LOAD_RECEIPT), "status": cpu_receipt["status"],
                              "strict_load": True, "cuda_initialized": False},
        )

        sys.path.insert(0, str(SOURCE_ROOT))
        import torch

        if torch.cuda.is_initialized():
            raise RuntimeError("CUDA initialized before the shared GPU lock")
        lock_fd, lock_path = admission.acquire_gpu_lock()
        budget_before, budget_attempt = begin_attempt(
            DEFAULT_LEDGER, kind="training_restore", attempt_id=args.attempt_id,
            preferred_seconds=ATTEMPT_SECONDS,
            preferred_batch_attempts=ATTEMPT_BATCH_LIMIT,
        )
        admission.ACTIVE_GPU_ADMISSION_CAP_SECONDS = float(budget_attempt["allocated_seconds"])
        gpu_started = time.perf_counter()
        gpu_before = admission.gpu_snapshot()
        memory_before = admission.memory_snapshot()
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 0):
            raise RuntimeError("saved-pair recovery requires the existing RTX 5050 SM120 environment")
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("RTX 5050 CUDA runtime does not support the saved BF16 branch")
        torch.cuda.reset_peak_memory_stats()
        report.update(
            gpu_lock=str(lock_path), gpu_lock_held=True,
            gpu_budget_attempt=budget_attempt, gpu_budget_used_seconds_before=budget_before["gpu_seconds_used"],
            gpu_batch_attempts_used_before=budget_before["batch_attempts_used"],
            gpu_before=gpu_before, memory_before=memory_before,
        )

        probe_bundle = torch.load(PROBE_CHECKPOINT, map_location="cpu", weights_only=True)
        required_bundle_keys = {"solver_state", "admission", "rng_state", "next_batch"}
        if not isinstance(probe_bundle, dict) or not required_bundle_keys <= set(probe_bundle):
            raise ValueError("saved probe is missing solver/RNG/next-batch state")
        admission_meta = dict(probe_bundle["admission"])
        probe_state_keys = set(probe_bundle["solver_state"])
        if (admission_meta.get("official_weight_sha256") != OFFICIAL_WEIGHT_SHA256
                or admission_meta.get("amp_dtype") != "bfloat16"
                or admission_meta.get("config_sha256") != file_sha256(CONFIG)
                or not set(STATE_KEYS) <= probe_state_keys):
            raise ValueError("saved probe identity or state keys differ from the original BF16 run")
        samples, targets = probe_bundle["next_batch"]
        if (tuple(samples.shape) != (2, 3, 1024, 1024) or len(targets) != 2
                or any("labels" not in row or "boxes" not in row for row in targets)):
            raise ValueError("saved next_batch does not match the fixed RGB1024 batch contract")
        if len(probe_bundle["rng_state"].get("torch_cuda", [])) != 1:
            raise ValueError("saved BF16 probe must contain one CUDA RNG state")
        original_optimizer_steps = optimizer_step_counters(probe_bundle["solver_state"])
        del probe_bundle["solver_state"]
        del probe_bundle["next_batch"]
        del probe_bundle["rng_state"]
        del probe_bundle
        gc.collect()
        report.update(
            probe_checkpoint_bytes=PROBE_CHECKPOINT.stat().st_size,
            probe_checkpoint_sha256=probe_sha,
            source_probe_admission_metadata={
                "source_commit": admission_meta.get("source_commit"),
                "official_weight_sha256": admission_meta.get("official_weight_sha256"),
                "config_sha256": admission_meta.get("config_sha256"),
                "train_annotation_sha256": admission_meta.get("train_annotation_sha256"),
                "h600_annotation_sha256": admission_meta.get("h600_annotation_sha256"),
                "next_global_step": admission_meta.get("next_global_step"),
                "fresh_training_batch_attempts": admission_meta.get("training_batch_attempts_before_replay"),
                "amp_dtype": admission_meta.get("amp_dtype"),
            },
            reused_next_batch_shape=list(samples.shape),
            reused_next_batch_targets=len(targets),
            reused_next_batch_fresh_forward_count=0,
            original_probe_optimizer_step_counters=original_optimizer_steps,
            original_probe_solver_state_keys=sorted(probe_state_keys),
        )
        del samples, targets
        next_step = int(admission_meta["next_global_step"])
        if next_step != len(prior_updates):
            raise ValueError(f"saved next step {next_step} differs from the three recorded fresh updates")

        def restored_branch(branch: str):
            require_time_remaining(gpu_started, f"{branch} solver construction")
            # Load from the frozen file for each branch. AdamW load_state_dict may
            # alias CPU moment tensors, so never reuse one in-memory probe bundle.
            branch_bundle = torch.load(PROBE_CHECKPOINT, map_location="cpu", weights_only=True)
            branch_meta = branch_bundle["admission"]
            if (branch_meta.get("next_global_step") != next_step
                    or optimizer_step_counters(branch_bundle["solver_state"]) != original_optimizer_steps
                    or file_sha256(PROBE_CHECKPOINT) != probe_sha):
                raise RuntimeError(f"{branch} did not reload the original frozen probe step/SHA")
            branch_read = {
                "checkpoint_path": str(PROBE_CHECKPOINT),
                "checkpoint_sha256": probe_sha,
                "next_global_step_before_restore": branch_meta.get("next_global_step"),
                "optimizer_step_counters_before_restore": optimizer_step_counters(branch_bundle["solver_state"]),
                "bundle_solver_state_keys": sorted(branch_bundle["solver_state"]),
            }
            seed_all(46, torch)
            cfg, solver = build_solver(SOURCE_ROOT, CONFIG, output, torch, torch.bfloat16)
            solver.amp_dtype = torch.bfloat16
            solver_state = branch_bundle["solver_state"]
            solver.load_state_dict(solver_state)
            configure_formal_scheduler(solver)
            restored = selected_state(solver, torch)
            state_restore = compare_components(solver_state, restored, torch)
            if any(row["max_abs_tensor_difference"] != 0.0 or not row["exact"]
                   for row in state_restore.values()):
                raise RuntimeError(f"{branch} probe solver-state restore was not exact: {state_restore}")
            restore_rng_state(branch_bundle["rng_state"], torch)
            rng_restore = state_diff_report(branch_bundle["rng_state"], capture_rng_state(torch), torch)
            if not rng_restore["exact"] or rng_restore["max_abs_tensor_difference"] != 0.0:
                raise RuntimeError(f"{branch} probe RNG restore was not exact: {rng_restore}")
            return cfg, solver, state_restore, rng_restore, branch_bundle, branch_read

        record_batch_attempt(DEFAULT_LEDGER, args.attempt_id)
        cfg_a, solver_a, restore_a, rng_restore_a, bundle_a, read_a = restored_branch("branch_a")
        lr_before_a = [float(group["lr"]) for group in solver_a.optimizer.param_groups]
        branch_a = update_once(solver_a, bundle_a["next_batch"], epoch=0, step=next_step)
        require_time_remaining(gpu_started, "branch_a replay update")
        branch_a_summary = summarized_update(branch_a)
        state_a = selected_state(solver_a, torch)
        rng_a = capture_rng_state(torch)
        lr_after_a = [float(group["lr"]) for group in solver_a.optimizer.param_groups]
        solver_a.optimizer.zero_grad(set_to_none=True)
        del solver_a, cfg_a
        del bundle_a
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        gc.collect()

        record_batch_attempt(DEFAULT_LEDGER, args.attempt_id)
        cfg_b, solver_b, restore_b, rng_restore_b, bundle_b, read_b = restored_branch("branch_b")
        lr_before_b = [float(group["lr"]) for group in solver_b.optimizer.param_groups]
        branch_b = update_once(solver_b, bundle_b["next_batch"], epoch=0, step=next_step)
        require_time_remaining(gpu_started, "branch_b replay update")
        branch_b_summary = summarized_update(branch_b)
        state_b = selected_state(solver_b, torch)
        rng_b = capture_rng_state(torch)
        lr_after_b = [float(group["lr"]) for group in solver_b.optimizer.param_groups]

        component_diff = compare_components(state_a, state_b, torch)
        combined_diff = state_diff_report(state_a, state_b, torch)
        rng_diff = state_diff_report(rng_a, rng_b, torch)
        loss_delta = abs(float(branch_a_summary["loss"]) - float(branch_b_summary["loss"]))
        replay_pass = bool(
            combined_diff["max_abs_tensor_difference"] <= TOLERANCE
            and all(row["max_abs_tensor_difference"] <= TOLERANCE for row in component_diff.values())
            and rng_diff["exact"] and rng_diff["max_abs_tensor_difference"] == 0.0
            and math.isfinite(loss_delta) and loss_delta <= TOLERANCE
            and branch_a_summary["optimizer_step_executed"] and branch_b_summary["optimizer_step_executed"]
            and branch_a_summary["effective_optimizer_update"] and branch_b_summary["effective_optimizer_update"]
            and branch_a_summary["ema_updated_for_optimizer_step"] and branch_b_summary["ema_updated_for_optimizer_step"]
            and branch_a_summary["grad_finite"] and branch_b_summary["grad_finite"]
        )
        pair = {
            "pair_index": 0, "global_step": next_step,
            "branch_a": branch_a_summary,
            "branch_b": branch_b_summary,
            "learning_rates_before": {"branch_a": lr_before_a, "branch_b": lr_before_b},
            "learning_rates_after": {"branch_a": lr_after_a, "branch_b": lr_after_b},
            "probe_file_read_by_branch": {"branch_a": read_a, "branch_b": read_b},
            "state_restore_branch_a": restore_a,
            "state_restore_branch_b": restore_b,
            "rng_restore_branch_a": rng_restore_a,
            "rng_restore_branch_b": rng_restore_b,
            "state_diff_by_component": component_diff,
            "state_diff_combined": combined_diff,
            "rng_diff": rng_diff,
            "loss_abs_difference": loss_delta,
            "same_batch_and_rng_replay_within_tolerance": replay_pass,
        }
        report["resume_replay"] = {
            "state_restore_branch_a": restore_a,
            "state_restore_branch_b": restore_b,
            "rng_restore_branch_a": rng_restore_a,
            "rng_restore_branch_b": rng_restore_b,
            "paired_attempts": [pair],
            "state_diff_by_component": component_diff,
            "state_diff_combined": combined_diff,
            "rng_diff": rng_diff,
            "numerical_tolerance": TOLERANCE,
            "paired_replay_state_and_rng_within_tolerance": replay_pass,
            "effective_optimizer_update_after_restore": bool(branch_b_summary["effective_optimizer_update"]),
            "scaler_skip_path_observed_before_restore": False,
            "resume_source_receipt_status_preserved": prior_receipt["status"],
            "independent_probe_file_load_per_branch": True,
            "probe_file_read_by_branch": {"branch_a": read_a, "branch_b": read_b},
        }
        if not replay_pass:
            raise RuntimeError(
                "saved BF16 continuation pair remains outside the original 1e-4 admission contract"
            )

        final_state = solver_b.state_dict()
        final_state["ecdet_admission"] = {
            **admission_meta,
            "recovery_receipt_stage": "ecdet_x_bf16_saved_pair_recovery",
            "source_fresh_training_receipt": str(TRAINING_RECEIPT),
            "source_fresh_training_receipt_status": prior_receipt["status"],
            "source_probe_checkpoint_sha256": probe_sha,
            "resume_replay": report["resume_replay"],
            "last_epoch": int(solver_b.last_epoch),
            "global_step_after_replay": next_step + 1,
        }
        final_sha = atomic_torch_save(final_state, checkpoint_path, torch)
        require_time_remaining(gpu_started, "recovery admission checkpoint save")
        torch.cuda.synchronize()
        gpu_after = admission.gpu_snapshot(require_idle=False)
        memory_after = admission.memory_snapshot()
        report.update({
            "status": "passed",
            "source_commit": admission_meta["source_commit"],
            "amp_dtype": "bfloat16", "scaler_policy": "disabled",
            "resume_replay": report["resume_replay"],
            "final_checkpoint": {"path": str(checkpoint_path), "bytes": checkpoint_path.stat().st_size,
                                 "sha256": final_sha},
            "batch_attempts_total": 2,
            "batch_attempts_cumulative_total": int(budget_before["batch_attempts_used"]) + 2,
            "successful_fresh_optimizer_updates_reused": len(effective_prior),
            "successful_optimizer_updates_after_restore": 1,
            "elapsed_seconds_gpu_admission_total": time.perf_counter() - gpu_started,
            "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "memory_after": memory_after, "gpu_after": gpu_after,
        })
    except Exception as exc:
        report["status"] = "failed"
        report["errors"].append({"type": type(exc).__name__, "message": str(exc),
                                 "traceback": traceback.format_exc()})
    finally:
        if gpu_started is not None:
            report["elapsed_seconds_gpu_admission_total"] = time.perf_counter() - gpu_started
        if budget_attempt is not None:
            try:
                budget_after = finish_attempt(
                    DEFAULT_LEDGER, args.attempt_id, status=report.get("status", "failed"),
                    elapsed_seconds=time.time() - float(budget_attempt["started_epoch"]),
                )
                report["gpu_budget_after"] = {
                    "gpu_seconds_used_total": budget_after["gpu_seconds_used"],
                    "gpu_seconds_remaining": 600.0 - budget_after["gpu_seconds_used"],
                    "batch_attempts_used_total": budget_after["batch_attempts_used"],
                    "batch_attempts_remaining": 24 - budget_after["batch_attempts_used"],
                    "ledger_path": str(DEFAULT_LEDGER),
                }
            except Exception as budget_error:
                report["status"] = "failed"
                report["errors"].append({"type": type(budget_error).__name__,
                                         "message": f"GPU budget ledger update failed: {budget_error}"})
        if lock_fd is not None:
            os.close(lock_fd)
        report["resource_peak"] = resource_peak_snapshot()
        report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        report["duration_seconds"] = time.time() - started_at
        receipt_path.write_text(
            json.dumps(json_value(report), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({"status": report["status"], "receipt": str(receipt_path),
                          "errors": report["errors"]}, ensure_ascii=False), flush=True)
    return 0 if report.get("status") == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
