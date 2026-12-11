
#!/usr/bin/env python3
"""Bounded real-data ECDet-X pretrained + save/restore admission."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import resource
import random
import socket
import subprocess
import sys
import time
import traceback
import fcntl
from pathlib import Path
from typing import Any

from admission_core import (
    capture_rng_state,
    data_contract,
    make_checkpoint_safe_batch,
    state_diff_report,
    update_once,
    restore_rng_state,
    json_value,
)
from pretrained_init import (
    OFFICIAL_CHECKPOINT_SHA256,
    initialize_fresh_solver,
    tensor_fingerprint,
)
from gpu_budget import DEFAULT_LEDGER, begin_attempt, finish_attempt, record_batch_attempt


BATCH_SIZE = 2
MAX_FRESH_BATCHES = 12
MAX_TOTAL_BATCH_ATTEMPTS = 24
GPU_ADMISSION_CAP_SECONDS = 480
ACTIVE_GPU_ADMISSION_CAP_SECONDS = GPU_ADMISSION_CAP_SECONDS
STATE_KEYS = ("model", "ema", "optimizer", "scaler", "last_epoch")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def seed_all(seed: int, torch) -> None:
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cpu_clone(value, torch):
    if torch.is_tensor(value):
        return value.detach().to(device="cpu").clone()
    if isinstance(value, dict):
        return {key: cpu_clone(child, torch) for key, child in value.items()}
    if isinstance(value, tuple):
        return tuple(cpu_clone(child, torch) for child in value)
    if isinstance(value, list):
        return [cpu_clone(child, torch) for child in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"unsupported checkpoint state type: {type(value).__name__}")


def selected_state(solver, torch) -> dict[str, Any]:
    state = solver.state_dict()
    missing = set(STATE_KEYS) - set(state)
    if missing:
        raise ValueError(f"solver state lacks required keys: {sorted(missing)}")
    return cpu_clone({key: state[key] for key in STATE_KEYS}, torch)


def atomic_torch_save(payload, path: Path, torch) -> str:
    temporary = path.with_name(path.name + ".tmp")
    if temporary.exists() or path.exists():
        raise FileExistsError(path)
    with temporary.open("xb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    return file_sha256(path)


def gpu_snapshot(*, require_idle: bool = True) -> dict[str, Any]:
    output = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
         "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=10,
    ).stdout.strip()
    rows = []
    for line in output.splitlines():
        name, util, used, total = [item.strip() for item in line.split(",", 3)]
        rows.append({"name": name, "utilization_percent": int(util),
                     "memory_used_mib": int(used), "memory_total_mib": int(total)})
    apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory",
         "--format=csv,noheader"],
        check=True, capture_output=True, text=True, timeout=10,
    ).stdout.strip()
    if require_idle:
        require_gpu_idle_snapshot(rows, apps)
    elif len(rows) != 1 or rows[0]["name"] != "NVIDIA GeForce RTX 5050 Laptop GPU":
        raise RuntimeError(f"unexpected GPU inventory: {rows}")
    return {"gpus": rows, "compute_processes": apps}


def require_gpu_idle_snapshot(rows: list[dict[str, Any]], apps: str) -> None:
    """Treat a low-memory display utilization sample as idle; reject compute apps/high VRAM."""
    if len(rows) != 1 or rows[0]["name"] != "NVIDIA GeForce RTX 5050 Laptop GPU":
        raise RuntimeError(f"unexpected GPU inventory: {rows}")
    if rows[0]["memory_used_mib"] > 512 or apps:
        raise RuntimeError(f"GPU is not idle before ECDet admission: {rows}, apps={apps!r}")


def memory_snapshot(*, admission: bool = True) -> dict[str, Any]:
    values = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(("MemAvailable:", "SwapFree:", "SwapTotal:")):
            key, value, *_ = line.split()
            values[key[:-1]] = int(value)
    pressure = {}
    for line in Path("/proc/pressure/memory").read_text().splitlines():
        fields = line.split()
        pressure[fields[0]] = {
            item.split("=")[0]: float(item.split("=")[1])
            for item in fields[1:] if item.startswith(("avg10=", "avg60=", "avg300="))
        }
    if admission and values.get("MemAvailable", 0) < 8 * 1024 * 1024:
        raise RuntimeError(f"insufficient MemAvailable for admission: {values}")
    if admission and any(metrics.get("avg10", 0.0) > 5.0 for metrics in pressure.values()):
        raise RuntimeError(f"memory PSI exceeds admission guard: {pressure}")
    if admission and values.get("SwapTotal", 0) - values.get("SwapFree", 0) > 2 * 1024 * 1024:
        raise RuntimeError(f"swap use exceeds admission guard: {values}")
    return {"meminfo_kib": values, "pressure": pressure}


def resource_peak_snapshot() -> dict[str, Any]:
    """Capture process RSS and cgroup memory/swap peaks when the kernel exposes them."""
    rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    cgroup_relative = None
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            if line.startswith("0::"):
                cgroup_relative = line.split("::", 1)[1].strip().lstrip("/")
                break
    except OSError:
        pass
    roots = []
    if cgroup_relative is not None:
        roots.append(Path("/sys/fs/cgroup") / cgroup_relative)
    roots.append(Path("/sys/fs/cgroup"))
    cgroup_root = next((root for root in roots if (root / "memory.peak").is_file()), None)
    values = {}
    if cgroup_root is not None:
        for key, filename in (
                ("memory_current_bytes", "memory.current"),
                ("memory_peak_bytes", "memory.peak"),
                ("memory_max_bytes", "memory.max"),
                ("swap_current_bytes", "memory.swap.current"),
                ("swap_peak_bytes", "memory.swap.peak"),
                ("swap_max_bytes", "memory.swap.max")):
            path = cgroup_root / filename
            try:
                raw = path.read_text().strip()
                values[key] = raw if raw == "max" else int(raw)
            except OSError:
                values[key] = None
    return {
        "process_ru_maxrss_kib": rss_kib,
        "process_ru_maxrss_bytes": rss_kib * 1024,
        "cgroup_relative_path": cgroup_relative,
        "cgroup_metrics_path": str(cgroup_root) if cgroup_root else None,
        "cgroup_metrics_available": cgroup_root is not None,
        **values,
    }


def acquire_gpu_lock() -> tuple[int, Path]:
    path = Path("/home/luqie/projects/mmd/runs/ops/mmd-next-stage-20261209.gpu.lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    inherited = os.environ.get("MMD_GPU_LOCK_FD")
    if inherited is not None:
        fd = int(inherited)
        if os.fstat(fd).st_ino != path.stat().st_ino or os.fstat(fd).st_dev != path.stat().st_dev:
            raise RuntimeError("inherited GPU lock does not match shared lock")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return os.dup(fd), path
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        raise RuntimeError(f"shared next-stage GPU lock is held: {path}")
    return fd, path


def build_solver(source: Path, config: Path, output: Path, torch, amp_dtype):
    from engine.core import YAMLConfig
    from engine.solver import TASKS

    cfg = YAMLConfig(str(config), device="cuda", output_dir=str(output),
                     resume=None, tuning=None)
    # Admission uses the same fixed batches and transforms with workers disabled,
    # so the checkpoint replay tests model/RNG state without worker prefetch.
    cfg.yaml_cfg["train_dataloader"]["num_workers"] = 0
    cfg.yaml_cfg["val_dataloader"]["num_workers"] = 0
    cfg._train_dataloader = None
    cfg._val_dataloader = None
    cfg.train_batch_size = BATCH_SIZE
    solver = TASKS[cfg.yaml_cfg["task"]](cfg)
    solver.train()
    if solver.device.type != "cuda":
        raise RuntimeError(f"admission requires CUDA, got {solver.device}")
    if solver.ema is None:
        raise RuntimeError("expected EMA")
    if solver.scaler is None:
        if amp_dtype == torch.float16:
            raise RuntimeError("FP16 admission requires the configured enabled GradScaler")
        solver.scaler = torch.amp.GradScaler("cuda", enabled=False)
    if amp_dtype == torch.bfloat16:
        if solver.scaler.is_enabled():
            solver.scaler = torch.amp.GradScaler("cuda", enabled=False)
        if solver.scaler.is_enabled():
            raise RuntimeError("BF16 admission requires an explicitly disabled GradScaler")
    elif not solver.scaler.is_enabled():
        raise RuntimeError("FP16 admission requires the configured enabled GradScaler")
    solver.amp_dtype = amp_dtype
    loader = solver.train_dataloader
    if len(loader.dataset) != 1400 or len(loader) != 700 or loader.batch_size != BATCH_SIZE:
        raise RuntimeError("effective loader must be Train1400, batch2, 700 steps")
    if len(solver.val_dataloader.dataset) != 600:
        raise RuntimeError("effective validation loader must be fixed H600")
    return cfg, solver


def configure_formal_scheduler(solver):
    from engine.optim.lr_scheduler import FlatCosineLRScheduler

    steps = len(solver.train_dataloader)
    transforms = solver.train_dataloader.dataset._transforms
    no_aug_epochs = int(solver.cfg.epochs - transforms.stop_epoch)
    flat_epochs = int(solver.cfg.flat_epoch)
    solver.self_lr_scheduler = True
    solver.lr_scheduler = FlatCosineLRScheduler(
        solver.optimizer, solver.cfg.lr_gamma, steps,
        total_epochs=solver.cfg.epochs,
        warmup_iter=min(int(solver.cfg.warmup_iter), 3 * steps),
        flat_epochs=flat_epochs, no_aug_epochs=no_aug_epochs,
        base_lrs=solver.optimizer_base_lrs,
    )
    return {"scheduler": "FlatCosineLRScheduler", "epochs": int(solver.cfg.epochs),
            "steps_per_epoch": steps, "warmup_iter": min(int(solver.cfg.warmup_iter), 3 * steps),
            "flat_epoch": flat_epochs, "stop_epoch": int(transforms.stop_epoch),
            "no_aug_epochs": no_aug_epochs}


def install_geometry_hooks(solver, record: dict[str, Any]):
    encoder = solver.model.encoder
    grid_hw = [[1024 // int(stride), 1024 // int(stride)] for stride in encoder.feat_strides]
    record.setdefault("expected_feature_hw", grid_hw)

    def check_inputs(_module, inputs):
        observed = [list(value.shape[-2:]) for value in inputs[0]]
        if observed != grid_hw:
            raise RuntimeError(f"1024 feature grids differ: {observed} != {grid_hw}")
        record["observed_feature_hw"] = observed

    def check_position(_module, _inputs, kwargs):
        level = int(encoder.use_encoder_idx[0])
        tokens = math.prod(grid_hw[level])
        position = kwargs["pos_embed"]
        if position.shape[1] != tokens:
            raise RuntimeError(f"1024 HybridEncoder positions have {position.shape[1]} tokens, expected {tokens}")
        record["hybrid_encoder_position_shape"] = list(position.shape)

    return [encoder.register_forward_pre_hook(check_inputs),
            encoder.encoder[0].register_forward_pre_hook(check_position, with_kwargs=True)]


def require_time_remaining(started_at: float, phase: str) -> float:
    elapsed = time.perf_counter() - started_at
    if elapsed >= ACTIVE_GPU_ADMISSION_CAP_SECONDS:
        raise TimeoutError(
            f"GPU training/restore admission reached its {ACTIVE_GPU_ADMISSION_CAP_SECONDS}s cap during {phase}"
        )
    return elapsed


def verify_raw_loss_guard(source: Path, receipt_path: Path) -> dict[str, Any]:
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    criterion_path = source / "engine/edgecrafter/criterion.py"
    criterion_text = criterion_path.read_text(encoding="utf-8")
    if (receipt.get("status") != "passed"
            or receipt.get("patch_id") != "ecdet-fp32-criterion-and-raw-loss-fail-closed-v2"
            or receipt.get("fp32_criterion_cpu_validation", {}).get("status") != "passed"
            or Path(receipt.get("patched_source_root", "")).resolve() != source.resolve()
            or "MMD fail-closed loss check" not in criterion_text
            or "non-finite raw ECDet criterion losses before sanitization" not in criterion_text
            or "def _mmd_criterion_outputs_fp32(value):" not in criterion_text
            or "outputs = _mmd_criterion_outputs_fp32(outputs)" not in criterion_text
            or "losses = {k:torch.nan_to_num(v, nan=0.0) for k, v in losses.items()}" in criterion_text):
        raise ValueError("training must use audited FP32 criterion arithmetic and the raw-loss guard")
    if file_sha256(criterion_path) != receipt.get("patched_criterion_sha256"):
        raise ValueError("patched criterion SHA differs from its preparation receipt")
    return {
        "patch_id": receipt["patch_id"],
        "criterion_sha256": receipt["patched_criterion_sha256"],
        "upstream_criterion_sha256": receipt["upstream_criterion_sha256"],
        "pre_sanitization_nonfinite_policy": "raise before returning any loss dictionary",
        "criterion_arithmetic_policy": "recursively promote floating detector outputs to FP32 at ECCriterion.forward entry; preserve autograd and nonfloating metadata",
        "fp32_criterion_cpu_validation": receipt["fp32_criterion_cpu_validation"],
    }


def main() -> int:
    global ACTIVE_GPU_ADMISSION_CAP_SECONDS
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--source-patch-receipt", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--pretrained-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-fresh-batches", type=int, default=MAX_FRESH_BATCHES)
    parser.add_argument("--amp-dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--budget-attempt-seconds", type=float, default=240.0)
    parser.add_argument("--budget-attempt-batches", type=int, default=12)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    receipt_path = output / "admission_receipt.json"
    checkpoint_path = output / "resume_probe.pth"
    final_path = output / "admission_last.pth"
    report: dict[str, Any] = {
        "status": "failed", "stage": "ecdet_x_pretrained_admission",
        "host": socket.gethostname(), "source_commit": "d8752b75c9beaecfcdd0e5cd207bae3b6946ae23",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "updates": [], "errors": [],
    }
    started_at = time.time()
    gpu_admission_started = None
    gpu_lock_fd = None
    gpu_budget_attempt = None
    gpu_budget_before = None
    gpu_budget_path = DEFAULT_LEDGER
    gpu_budget_attempt_id = output.name
    gpu_batch_attempt_limit = 0
    if output.exists() and any(path.exists() for path in (receipt_path, checkpoint_path, final_path)):
        raise FileExistsError("admission stage output already exists")
    output.mkdir(parents=True, exist_ok=True)
    try:
        if socket.gethostname() != "luqie-TX-linux":
            raise RuntimeError("ECDet admission is restricted to Tianxuan Linux")
        source = args.source_root.resolve(strict=True)
        source_patch_receipt = args.source_patch_receipt.resolve(strict=True)
        config = args.config.resolve(strict=True)
        weights = args.pretrained_checkpoint.resolve(strict=True)
        if not (source / "engine/core/yaml_config.py").is_file():
            raise FileNotFoundError(f"invalid pinned source root: {source}")
        raw_loss_guard = verify_raw_loss_guard(source, source_patch_receipt)
        if weights.stat().st_size != 200_357_826 or file_sha256(weights) != OFFICIAL_CHECKPOINT_SHA256:
            raise ValueError("official ECDet-X checkpoint failed exact size/SHA verification")
        if not 2 <= args.max_fresh_batches <= MAX_FRESH_BATCHES:
            raise ValueError(f"fresh admission batches must be 2..{MAX_FRESH_BATCHES}")
        sys.path.insert(0, str(source))
        import torch
        import numpy as np
        if torch.cuda.is_initialized():
            raise RuntimeError("CUDA initialized before the shared admission lock and idle guard")
        gpu_lock_fd, gpu_lock_path = acquire_gpu_lock()
        gpu_budget_before, gpu_budget_attempt = begin_attempt(
            gpu_budget_path, kind="training_restore", attempt_id=gpu_budget_attempt_id,
            preferred_seconds=args.budget_attempt_seconds,
            preferred_batch_attempts=args.budget_attempt_batches)
        ACTIVE_GPU_ADMISSION_CAP_SECONDS = float(gpu_budget_attempt["allocated_seconds"])
        gpu_batch_attempt_limit = int(gpu_budget_attempt["max_batch_attempts"])
        gpu_admission_started = time.perf_counter()
        gpu_before = gpu_snapshot()
        memory_before = memory_snapshot()
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable in the existing admitted environment")
        if torch.cuda.get_device_capability(0) != (12, 0):
            raise RuntimeError(f"expected RTX 5050 SM120, got {torch.cuda.get_device_capability(0)}")
        if args.amp_dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("requested BF16 fallback is not supported by the admitted CUDA device")
        amp_dtype = torch.float16 if args.amp_dtype == "float16" else torch.bfloat16
        fresh_batch_limit = min(args.max_fresh_batches, gpu_batch_attempt_limit - 2)
        if fresh_batch_limit < 2:
            raise RuntimeError(f"only {gpu_batch_attempt_limit} cumulative batch attempts remain")
        report.update(
            torch=torch.__version__, cuda_build=torch.version.cuda,
            device=torch.cuda.get_device_name(0),
            compute_capability=list(torch.cuda.get_device_capability(0)),
            arch_list=torch.cuda.get_arch_list(), weight_sha256=file_sha256(weights),
            weight_bytes=weights.stat().st_size, source_root=str(source),
            config=str(config), config_sha256=file_sha256(config),
            source_patch_receipt=str(source_patch_receipt), raw_loss_guard=raw_loss_guard,
            gpu_before=gpu_before, memory_before=memory_before,
            shared_gpu_lock=str(gpu_lock_path), shared_gpu_lock_held=True,
            gpu_admission_cap_seconds=ACTIVE_GPU_ADMISSION_CAP_SECONDS,
            gpu_budget_policy="persistent 600s/24-batch ledger across attempts; current training attempt reserves up to 120s for export",
            gpu_budget_ledger=str(gpu_budget_path),
            gpu_budget_used_seconds_before=float(gpu_budget_before.get("gpu_seconds_used", 0.0)),
            gpu_batch_attempts_used_before=int(gpu_budget_before.get("batch_attempts_used", 0)),
            gpu_batch_attempt_limit_this_attempt=gpu_batch_attempt_limit,
            amp_dtype=args.amp_dtype,
        )
        seed_all(46, torch)
        cfg1, solver1 = build_solver(source, config, output, torch, amp_dtype)
        require_time_remaining(gpu_admission_started, "first solver construction")
        contract = data_contract(cfg1, source)
        init_receipt = initialize_fresh_solver(solver1, weights)
        require_time_remaining(gpu_admission_started, "official checkpoint load and optimizer audit")
        schedule_receipt = configure_formal_scheduler(solver1)
        geometry_record: dict[str, Any] = {}
        geometry_handles = install_geometry_hooks(solver1, geometry_record)
        state = solver1.model.state_dict()
        head_shapes = {name: list(value.shape) for name, value in state.items()
                       if any(part in name for part in ("enc_score_head", "dec_score_head",
                                                       "denoising_class_embed"))}
        if len(head_shapes) != 11 or any(
            (shape[0] != 13 if "denoising_class_embed" in name else shape[0] != 12)
            for name, shape in head_shapes.items()
        ):
            raise RuntimeError(f"effective classification/denoising head is not 12 classes: {head_shapes}")
        report.update(data_contract=contract, initialization=init_receipt,
                      target_head_shapes=head_shapes,
                      formal_schedule=schedule_receipt,
                      total_batch_attempt_cap=MAX_TOTAL_BATCH_ATTEMPTS,
                      fresh_batch_cap=fresh_batch_limit,
                      batch_attempt_limit_this_attempt=gpu_batch_attempt_limit,
                      ema_policy="update only after a real optimizer.step; GradScaler-skipped steps do not update EMA",
                      criterion_policy="recursively promote floating detector outputs to FP32 at criterion entry, then fail closed on raw losses before sanitation",
                      criterion_context_policy=f"detector forward under {args.amp_dtype} autocast; ECCriterion recursively promotes floating outputs to FP32 before matching/loss computation, retaining autograd; raw model output dtypes are recorded",
                      scaler_skip_policy=("BF16 uses an explicitly disabled GradScaler; non-finite gradients fail before optimizer/EMA" if args.amp_dtype == "bfloat16" else "FP16 uses the configured GradScaler; skipped overflow steps do not update optimizer/EMA"))
        expected_lrs = [2.5e-6, 2.5e-6, 5e-5, 5e-5, 5e-4, 5e-4]
        if sorted(solver1.optimizer_base_lrs) != expected_lrs:
            raise RuntimeError(f"unexpected AdamW base learning rates: {solver1.optimizer_base_lrs}")
        sampler = getattr(solver1.train_dataloader, "sampler", None)
        if hasattr(solver1.train_dataloader, "set_epoch"):
            solver1.train_dataloader.set_epoch(0)
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(0)
        iterator = iter(solver1.train_dataloader)
        torch.cuda.reset_peak_memory_stats(solver1.device)
        update_start = time.perf_counter()
        successes = 0
        for step in range(fresh_batch_limit):
            require_time_remaining(gpu_admission_started, f"fresh batch {step} start")
            record_batch_attempt(gpu_budget_path, gpu_budget_attempt_id)
            result = update_once(
                solver1, next(iterator), epoch=0, step=step,
                diagnostic_receipt=report if step == 0 else None,
            )
            require_time_remaining(gpu_admission_started, f"fresh batch {step} completion")
            if not math.isfinite(result["loss"]):
                raise FloatingPointError("non-finite raw loss is an admission failure")
            if not result["grad_finite"] and not result["scaler_overflow_skipped"]:
                raise FloatingPointError("non-finite gradient did not follow the enabled GradScaler skip path")
            if result["optimizer_step_executed"]:
                if not result["ema_updated_for_optimizer_step"]:
                    raise RuntimeError("optimizer step did not update EMA")
                if result["parameter_max_abs_delta"] > 0:
                    result["effective_optimizer_update"] = True
                    successes += 1
                elif result["zero_lr_optimizer_step"]:
                    result["effective_optimizer_update"] = False
                else:
                    raise RuntimeError("positive-LR optimizer step did not change the probe parameter")
            else:
                result["effective_optimizer_update"] = False
                if not result["scaler_overflow_skipped"] or result["ema_updated_for_optimizer_step"]:
                    raise RuntimeError("skipped AMP update was not cleanly gated from EMA")
            report["updates"].append(result)
            if successes >= 2:
                break
        if successes < 2:
            raise RuntimeError(f"only {successes} effective optimizer updates in {fresh_batch_limit} batches")
        pre_replay_batch = make_checkpoint_safe_batch(next(iterator), torch)
        rng_snapshot = capture_rng_state(torch)
        solver_snapshot = cpu_clone(solver1.state_dict(), torch)
        if not set(STATE_KEYS) <= set(solver_snapshot):
            raise RuntimeError(f"solver snapshot lacks required state keys: {sorted(set(STATE_KEYS)-set(solver_snapshot))}")
        admission_meta = {
            "official_weight_sha256": OFFICIAL_CHECKPOINT_SHA256,
            "source_commit": "d8752b75c9beaecfcdd0e5cd207bae3b6946ae23",
            "amp_dtype": args.amp_dtype,
            "scaler_policy": "disabled for BF16" if args.amp_dtype == "bfloat16" else "enabled FP16 GradScaler",
            "config_sha256": file_sha256(config),
            "train_annotation_sha256": contract["train"]["sha256"],
            "h600_annotation_sha256": contract["validation"]["sha256"],
            "initialization": init_receipt,
            "data_contract": contract,
            "head_shapes": head_shapes,
            "training_updates_before_replay": successes,
            "training_batch_attempts_before_replay": len(report["updates"]),
            "next_global_step": len(report["updates"]),
            "max_total_batch_attempts": MAX_TOTAL_BATCH_ATTEMPTS,
            "rng_policy": "Python/NumPy/Torch CPU/CUDA state saved at fixed pre-update batch boundary",
            "resume_contract": "same cached real batch, epoch-boundary-only formal recovery",
        }
        probe_bundle = {
            "solver_state": solver_snapshot, "admission": admission_meta,
            "rng_state": rng_snapshot, "next_batch": pre_replay_batch,
        }
        probe_sha = atomic_torch_save(probe_bundle, checkpoint_path, torch)
        require_time_remaining(gpu_admission_started, "resume-probe checkpoint save")
        report["resume_probe_checkpoint"] = {"path": str(checkpoint_path), "sha256": probe_sha,
                                             "bytes": checkpoint_path.stat().st_size}
        # Branch B reconstructs a fresh solver, loads the real snapshot, restores
        # RNG state, and replays the identical already-transformed real batch.
        bundle = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        seed_all(46, torch)
        cfg2, solver2 = build_solver(source, config, output, torch, amp_dtype)
        require_time_remaining(gpu_admission_started, "restored solver construction")
        solver2.load_state_dict(bundle["solver_state"])
        geometry_handles.extend(install_geometry_hooks(solver2, geometry_record))
        restored = selected_state(solver2, torch)
        snapshot_selected = {key: bundle["solver_state"][key] for key in STATE_KEYS}
        restore_state_report = state_diff_report(snapshot_selected, restored, torch)
        if not restore_state_report["exact"]:
            raise RuntimeError(f"solver checkpoint restore was not exact: {restore_state_report}")
        restore_rng_state(bundle["rng_state"], torch)
        rng_restore = state_diff_report(bundle["rng_state"], capture_rng_state(torch), torch)
        if not rng_restore["exact"]:
            raise RuntimeError(f"Python/NumPy/Torch RNG restore was not exact: {rng_restore}")
        configure_formal_scheduler(solver2)
        require_time_remaining(gpu_admission_started, "solver and RNG restore")
        tolerance = 1e-4
        replay_pairs = []
        replay_budget = max(0, (gpu_batch_attempt_limit - len(report["updates"])) // 2)
        replay_succeeded = False
        for pair_index in range(replay_budget):
            require_time_remaining(gpu_admission_started, f"replay pair {pair_index} start")
            rng_before_pair = capture_rng_state(torch)
            record_batch_attempt(gpu_budget_path, gpu_budget_attempt_id)
            branch_a = update_once(solver1, pre_replay_batch, epoch=0,
                                   step=admission_meta["next_global_step"] + pair_index)
            state_a = selected_state(solver1, torch)
            rng_a = capture_rng_state(torch)
            restore_rng_state(rng_before_pair, torch)
            record_batch_attempt(gpu_budget_path, gpu_budget_attempt_id)
            branch_b = update_once(solver2, bundle["next_batch"], epoch=0,
                                   step=admission_meta["next_global_step"] + pair_index)
            state_b = selected_state(solver2, torch)
            rng_b = capture_rng_state(torch)
            require_time_remaining(gpu_admission_started, f"replay pair {pair_index} completion")
            replay_diff = state_diff_report(state_a, state_b, torch)
            rng_pair_diff = state_diff_report(rng_a, rng_b, torch)
            loss_delta = abs(branch_a["loss"] - branch_b["loss"])
            same = bool(
                replay_diff["max_abs_tensor_difference"] <= tolerance
                and rng_pair_diff["exact"] and loss_delta <= tolerance
                and branch_a["optimizer_step_executed"] == branch_b["optimizer_step_executed"]
                and branch_a["scaler_overflow_skipped"] == branch_b["scaler_overflow_skipped"]
            )
            pair = {
                "pair_index": pair_index,
                "branch_a": branch_a,
                "branch_b": branch_b,
                "model_ema_optimizer_scaler_diff": replay_diff,
                "rng_diff": rng_pair_diff,
                "loss_abs_difference": loss_delta,
                "same_batch_and_rng_replay_within_tolerance": same,
            }
            replay_pairs.append(pair)
            if not same:
                raise RuntimeError(f"restored replay diverged at pair {pair_index}: {pair}")
            if (branch_a.get("effective_optimizer_update")
                    and branch_b.get("effective_optimizer_update")
                    and branch_a["ema_updated_for_optimizer_step"]
                    and branch_b["ema_updated_for_optimizer_step"]):
                replay_succeeded = True
                break
        report["resume_replay"] = {
            "state_restore": restore_state_report, "rng_restore": rng_restore,
            "paired_attempts": replay_pairs,
            "numerical_tolerance": tolerance,
            "paired_replay_state_and_rng_within_tolerance": bool(replay_pairs) and all(
                pair["same_batch_and_rng_replay_within_tolerance"] for pair in replay_pairs),
            "effective_optimizer_update_after_restore": replay_succeeded,
            "scaler_skip_path_observed_before_restore": any(
                row["scaler_overflow_skipped"] for row in report["updates"]),
        }
        if not replay_succeeded:
            raise RuntimeError("restore replay budget ended before one effective optimizer update")

        # The restored branch is the replayed continuation used for the bounded
        # H600 subset exporter. It remains an admission checkpoint, not a parent.
        final_state = solver2.state_dict()
        final_state["ecdet_admission"] = {
            **admission_meta,
            "batch_attempts_total_including_replay": len(report["updates"]) + 2 * len(replay_pairs),
            "resume_replay": report["resume_replay"],
            "last_epoch": int(solver2.last_epoch),
            "global_step_after_replay": admission_meta["next_global_step"] + len(replay_pairs),
        }
        final_sha = atomic_torch_save(final_state, final_path, torch)
        require_time_remaining(gpu_admission_started, "final admission checkpoint save")
        torch.cuda.synchronize(solver2.device)
        total_elapsed = time.perf_counter() - update_start
        replay_batch_attempts = 2 * len(replay_pairs)
        batch_attempts_cumulative = (int(gpu_budget_before.get("batch_attempts_used", 0))
                                     + len(report["updates"]) + replay_batch_attempts)
        if batch_attempts_cumulative > MAX_TOTAL_BATCH_ATTEMPTS:
            raise RuntimeError("admission exceeded the 24-batch total contract")
        gpu_elapsed_total = require_time_remaining(gpu_admission_started, "training/restore completion")
        memory_after = memory_snapshot()
        gpu_after = gpu_snapshot(require_idle=False)
        gpu_elapsed_total = require_time_remaining(gpu_admission_started, "post-run resource snapshot")
        report.update({
            "status": "passed", "final_checkpoint": {"path": str(final_path),
                "bytes": final_path.stat().st_size, "sha256": final_sha},
            "batch_attempts_total": len(report["updates"]) + replay_batch_attempts,
            "batch_attempts_cumulative_total": batch_attempts_cumulative,
            "successful_optimizer_updates_total": successes + int(replay_succeeded),
            "elapsed_seconds_train_and_replay": total_elapsed,
            "elapsed_seconds_gpu_admission_total": gpu_elapsed_total,
            "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(solver2.device)),
            "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(solver2.device)),
            "memory_after": memory_after,
            "gpu_after": gpu_after,
            "training_geometry": geometry_record,
            "test1000_read": False,
        })
        for handle in geometry_handles:
            handle.remove()
    except Exception as exc:
        report["status"] = "failed"
        report["errors"].append({"type": type(exc).__name__, "message": str(exc),
                                 "traceback": traceback.format_exc()})
    finally:
        if gpu_admission_started is not None:
            report["elapsed_seconds_gpu_admission_total"] = time.perf_counter() - gpu_admission_started
        if gpu_budget_attempt is not None:
            try:
                budget_after = finish_attempt(
                    gpu_budget_path, gpu_budget_attempt_id,
                    status=report.get("status", "failed"),
                    elapsed_seconds=time.time() - float(gpu_budget_attempt["started_epoch"]),
                )
                report["gpu_budget_after"] = {
                    "gpu_seconds_used_total": budget_after["gpu_seconds_used"],
                    "gpu_seconds_remaining": 600.0 - budget_after["gpu_seconds_used"],
                    "batch_attempts_used_total": budget_after["batch_attempts_used"],
                    "batch_attempts_remaining": MAX_TOTAL_BATCH_ATTEMPTS - budget_after["batch_attempts_used"],
                    "ledger_path": str(gpu_budget_path),
                }
            except Exception as budget_error:
                report["status"] = "failed"
                report["errors"].append({"type": type(budget_error).__name__,
                                         "message": f"GPU budget ledger update failed: {budget_error}"})
        if gpu_lock_fd is not None:
            os.close(gpu_lock_fd)
        report["resource_peak"] = resource_peak_snapshot()
        report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        report["duration_seconds"] = time.time() - started_at
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(json_value(report), ensure_ascii=False, indent=2,
                                           allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({"status": report["status"], "receipt": str(receipt_path),
                          "errors": report["errors"]}, ensure_ascii=False), flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

