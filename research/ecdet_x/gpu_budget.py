#!/usr/bin/env python3
"""Small persistent ledger for the one shared ECDet GPU admission budget."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any


TOTAL_GPU_CAP_SECONDS = 600.0
TRAIN_STAGE_MAX_SECONDS = 480.0
EXPORT_STAGE_MAX_SECONDS = 120.0
EXPORT_RESERVE_SECONDS = 120.0
TOTAL_BATCH_ATTEMPT_CAP = 24
DEFAULT_LEDGER = Path(
    "/home/luqie/projects/mmd/runs/research/ecdet_x_migration_20261209/gpu_budget_ledger.json"
)


def _write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    if temporary.exists():
        temporary.unlink()
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    temporary.replace(path)


def _empty() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "total_gpu_cap_seconds": TOTAL_GPU_CAP_SECONDS,
        "total_batch_attempt_cap": TOTAL_BATCH_ATTEMPT_CAP,
        "gpu_seconds_used": 0.0,
        "batch_attempts_used": 0,
        "attempts": [],
        "active_attempt": None,
    }


def _load(path: Path) -> dict[str, Any]:
    if not path.exists():
        return _empty()
    value = json.loads(path.read_text(encoding="utf-8"))
    if (value.get("schema_version") != 1
            or value.get("total_gpu_cap_seconds") != TOTAL_GPU_CAP_SECONDS
            or value.get("total_batch_attempt_cap") != TOTAL_BATCH_ATTEMPT_CAP):
        raise ValueError(f"unsupported or changed GPU budget ledger: {path}")
    return value


def _reconcile_interrupted(path: Path, value: dict[str, Any]) -> dict[str, Any]:
    active = value.get("active_attempt")
    if not active:
        return value
    elapsed = min(max(0.0, time.time() - float(active["started_epoch"])),
                  float(active["allocated_seconds"]))
    attempts = value.setdefault("attempts", [])
    attempts.append({
        **active,
        "status": "interrupted_after_shared_lock_released",
        "gpu_seconds_charged": elapsed,
        "batch_attempts_charged": int(active.get("batch_attempts_used", 0)),
        "finished_epoch_estimate": float(active["started_epoch"]) + elapsed,
    })
    value["gpu_seconds_used"] = float(value.get("gpu_seconds_used", 0.0)) + elapsed
    value["batch_attempts_used"] = int(value.get("batch_attempts_used", 0)) + int(
        active.get("batch_attempts_used", 0))
    value["active_attempt"] = None
    _write(path, value)
    return value


def begin_attempt(path: Path, *, kind: str, attempt_id: str,
                  preferred_seconds: float | None = None,
                  preferred_batch_attempts: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reserve remaining time after caller holds the shared GPU flock."""
    value = _reconcile_interrupted(path, _load(path))
    if value.get("active_attempt") is not None:
        raise RuntimeError("GPU budget ledger still has an active attempt")
    used = float(value.get("gpu_seconds_used", 0.0))
    batch_used = int(value.get("batch_attempts_used", 0))
    remaining = TOTAL_GPU_CAP_SECONDS - used
    if kind == "training_restore":
        seconds = min(TRAIN_STAGE_MAX_SECONDS, remaining - EXPORT_RESERVE_SECONDS,
                      preferred_seconds if preferred_seconds is not None else TRAIN_STAGE_MAX_SECONDS)
        batches = min(TOTAL_BATCH_ATTEMPT_CAP - batch_used,
                      preferred_batch_attempts if preferred_batch_attempts is not None
                      else TOTAL_BATCH_ATTEMPT_CAP)
        if seconds <= 0 or batches < 4:
            raise RuntimeError(
                f"insufficient cumulative admission budget: {remaining:.1f}s and {batches} batch attempts remain"
            )
    elif kind == "subset_export":
        seconds = min(EXPORT_STAGE_MAX_SECONDS, remaining - 5.0)
        batches = 0
        if seconds <= 0:
            raise RuntimeError(f"insufficient cumulative export budget: {remaining:.1f}s remain")
    else:
        raise ValueError(f"unsupported GPU budget stage: {kind}")
    active = {
        "kind": kind,
        "attempt_id": attempt_id,
        "started_epoch": time.time(),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "allocated_seconds": seconds,
        "max_batch_attempts": batches,
        "batch_attempts_used": 0,
    }
    value["active_attempt"] = active
    _write(path, value)
    return value, active


def record_batch_attempt(path: Path, attempt_id: str) -> dict[str, Any]:
    value = _load(path)
    active = value.get("active_attempt")
    if not active or active.get("attempt_id") != attempt_id:
        raise RuntimeError("GPU batch attempt does not own the active budget reservation")
    next_count = int(active.get("batch_attempts_used", 0)) + 1
    if next_count > int(active["max_batch_attempts"]):
        raise RuntimeError("cumulative GPU batch-attempt cap would be exceeded")
    active["batch_attempts_used"] = next_count
    active["last_batch_started_epoch"] = time.time()
    _write(path, value)
    return active


def finish_attempt(path: Path, attempt_id: str, *, status: str,
                   elapsed_seconds: float) -> dict[str, Any]:
    value = _load(path)
    active = value.get("active_attempt")
    if not active or active.get("attempt_id") != attempt_id:
        raise RuntimeError("GPU attempt cannot close a different or missing reservation")
    charged = max(0.0, float(elapsed_seconds))
    record = {
        **active,
        "status": status,
        "gpu_seconds_charged": charged,
        "batch_attempts_charged": int(active.get("batch_attempts_used", 0)),
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    value.setdefault("attempts", []).append(record)
    value["gpu_seconds_used"] = float(value.get("gpu_seconds_used", 0.0)) + charged
    value["batch_attempts_used"] = int(value.get("batch_attempts_used", 0)) + int(
        active.get("batch_attempts_used", 0))
    value["active_attempt"] = None
    _write(path, value)
    return value

