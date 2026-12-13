#!/usr/bin/env python3
"""Run the guarded full ECDet-X fine-tune after explicit user authorization.

Fresh runs strictly load the official whole-detector checkpoint, synchronize
EMA, and record source/config/data identities in every upstream checkpoint.
Resume is supported only from epoch-boundary checkpoints written by this
entrypoint with the same identities.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time
import traceback
from typing import Any

from admission_core import (
    capture_rng_state,
    data_contract,
    json_value,
    restore_rng_state,
)
from pretrained_init import (
    OFFICIAL_CHECKPOINT_SHA256,
    ema_updates_only_after_optimizer_step,
    initialize_fresh_solver, load_pretrained_backbone_and_detector,
)
from export_final_h600 import run_export
from formal_loop import FINAL_POLICY, TrainingGuard, TrainingPaused, formal_fit
from train_admission import (
    acquire_gpu_lock,
    gpu_snapshot,
    memory_snapshot,
    seed_all,
    verify_raw_loss_guard,
)


SOURCE_COMMIT = "d8752b75c9beaecfcdd0e5cd207bae3b6946ae23"
FORMAL_EPOCHS = 50
FORMAL_GPU_LOCK = Path("/home/luqie/projects/mmd/runs/ops/mmd-next-stage-20261209.gpu.lock")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(json_value(payload), ensure_ascii=False,
                                    indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    temporary.replace(path)


def checkpoint_state(path: Path, torch) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (not isinstance(payload, dict) or "ecdet_training" not in payload
            or "ecdet_training_rng" not in payload):
        raise ValueError("resume checkpoint lacks guarded ECDet identity/RNG state")
    return payload


def capture_formal_rng(solver, torch) -> dict[str, Any]:
    state = capture_rng_state(torch)
    generator = getattr(solver.train_dataloader, "generator", None)
    state["train_loader_generator"] = generator.get_state().clone() if generator is not None else None
    return state


def restore_formal_rng(state: dict[str, Any], solver, torch) -> None:
    loader_state = state.get("train_loader_generator")
    base_state = {key: value for key, value in state.items() if key != "train_loader_generator"}
    restore_rng_state(base_state, torch)
    generator = getattr(solver.train_dataloader, "generator", None)
    if loader_state is None:
        if generator is not None:
            raise RuntimeError("resume RNG is missing the training DataLoader generator state")
    else:
        if generator is None:
            raise RuntimeError("resume checkpoint has a DataLoader generator but the loader does not")
        generator.set_state(loader_state.detach().cpu())


def require_identity_match(saved: dict[str, Any], expected: dict[str, Any]) -> None:
    keys = (
        "source_commit", "source_archive_sha256", "official_checkpoint_sha256",
        "config_sha256", "train_annotation_sha256", "h600_annotation_sha256",
        "train_manifest_sha256", "h600_manifest_sha256", "raw_loss_guard_patch_id",
        "raw_loss_guard_criterion_sha256", "amp_dtype", "training_loop_policy",
    )
    mismatches = {key: {"saved": saved.get(key), "expected": expected.get(key)}
                  for key in keys if saved.get(key) != expected.get(key)}
    if mismatches:
        raise ValueError(f"resume checkpoint identity differs from this run: {mismatches}")


def load_solver(source: Path, config: Path, output: Path, resume: Path | None):
    from engine.core import YAMLConfig
    from engine.solver import TASKS

    cfg = YAMLConfig(str(config), device="cuda", output_dir=str(output),
                     resume=str(resume) if resume else None, tuning=None)
    from irx_data import configure
    configure(cfg)
    if int(cfg.yaml_cfg.get("epochs", -1)) != FORMAL_EPOCHS:
        raise ValueError(f"formal recipe must be exactly {FORMAL_EPOCHS} epochs")
    solver = TASKS[cfg.yaml_cfg["task"]](cfg)
    return cfg, solver


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--source-patch-receipt", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--pretrained-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--skip-final-export", action="store_true")
    parser.add_argument("--repo-root", type=Path, default=Path("/home/luqie/projects/mmd"),
                        help="directory holding the unified scorer e05_competition_eval.py")
    parser.add_argument("--admission-stop-after-batches", type=int, default=None,
                        help="bounded GPU admission through this same entrypoint: stop after N completed "
                             "batches, save admission_last.pth, skip H600 eval/last.pth/final.pth")
    parser.add_argument("--amp-dtype", choices=("bfloat16",), default="bfloat16",
                        help="locked: only the admitted BF16 + FP32-criterion route exists")
    args = parser.parse_args()

    output = args.output_dir.resolve()
    resume = args.resume.resolve(strict=True) if args.resume else None
    if resume:
        if not output.is_dir() or resume.parent.resolve() != output:
            raise ValueError("epoch-boundary resume must use the original run directory/checkpoint")
        if not (output / "run_receipt.json").is_file():
            raise ValueError("resume run lacks its original run receipt")
        if (output / "final.pth").exists():
            raise FileExistsError("formal run already has final.pth; refusing to resume a completed run")
    elif output.exists():
        raise FileExistsError(f"fresh formal output already exists: {output}")
    else:
        output.mkdir(parents=True, exist_ok=False)

    report_path = output / "run_receipt.json"
    attempt = {
        "status": "failed", "stage": "irx_train1400_final50",
        "host": socket.gethostname(),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "resume_checkpoint": str(resume) if resume else None,
        "errors": [],
    }
    started = time.time()
    gpu_lock_fd = None
    ema_guard = None
    ema_guard_counts: dict[str, Any] | None = None
    solver = None
    identity: dict[str, Any] = {}
    attempt_recorded = False
    try:
        if socket.gethostname() != "luqie-TX-linux":
            raise RuntimeError("formal ECDet training is restricted to Tianxuan Linux")
        source = args.source_root.resolve(strict=True)
        patch_receipt = args.source_patch_receipt.resolve(strict=True)
        config = args.config.resolve(strict=True)
        weights = args.pretrained_checkpoint.resolve(strict=True)
        if not (source / "engine/core/yaml_config.py").is_file():
            raise FileNotFoundError(f"invalid pinned source root: {source}")
        if (weights.stat().st_size != 200_357_826
                or sha256(weights) != OFFICIAL_CHECKPOINT_SHA256):
            raise ValueError("official ECDet-X checkpoint failed exact size/SHA verification")
        raw_loss_guard = verify_raw_loss_guard(source, patch_receipt)
        source_receipt = json.loads(patch_receipt.read_text(encoding="utf-8"))
        if (source_receipt.get("source_commit") != SOURCE_COMMIT
                or source_receipt.get("source_archive_sha256")
                != "a993e375964d476c61cddd81e5ac6cfe233b2b75b6b86a98d97ce4e50cc8606a"):
            raise ValueError("guarded source does not identify the fixed EdgeCrafter archive")

        sys.path.insert(0, str(source))
        import torch

        if torch.cuda.is_initialized():
            raise RuntimeError("CUDA initialized before the formal shared GPU lock")
        gpu_lock_fd, lock_path = acquire_gpu_lock()
        gpu_before = gpu_snapshot()
        memory_before = memory_snapshot()
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 0):
            raise RuntimeError("formal training requires the existing RTX 5050 SM120 environment")
        if args.amp_dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("formal BF16 training requires CUDA BF16 support")
        if args.amp_dtype != "bfloat16":
            raise RuntimeError("formal recipe is locked to BF16; no FP16 fallback")
        autocast_dtype = torch.bfloat16
        torch.set_autocast_dtype("cuda", autocast_dtype)

        cfg, solver = load_solver(source, config, output, resume)
        contract = data_contract(cfg, source)
        identity = {
            "schema_version": 1,
            "source_commit": SOURCE_COMMIT,
            "source_archive_sha256": source_receipt["source_archive_sha256"],
            "official_checkpoint_sha256": OFFICIAL_CHECKPOINT_SHA256,
            "config_sha256": sha256(config),
            "train_annotation_sha256": contract["train"]["sha256"],
            "h600_annotation_sha256": contract["validation"]["sha256"],
            "train_manifest_sha256": contract["train_manifest_sha256"],
            "h600_manifest_sha256": contract["h600_manifest_sha256"],
            "raw_loss_guard_patch_id": raw_loss_guard["patch_id"],
            "raw_loss_guard_criterion_sha256": raw_loss_guard["criterion_sha256"],
            "amp_dtype": args.amp_dtype,
            "training_loop_policy": FINAL_POLICY,
            "initialization": None,
            "resume_policy": "epoch-boundary only; fresh runs initialize the official body and 12-class heads",
        }

        atomic_json(output / "irx_config.json", {k: cfg.yaml_cfg[k] for k in
                     ("optimizer", "train_dataloader", "val_dataloader", "ema", "scaler",
                      "epochs", "warmup_iter", "flat_epoch", "lr_gamma", "clip_max_norm")})
        original_train = solver.train
        original_state_dict = solver.state_dict
        if resume:
            import torch
            saved = checkpoint_state(resume, torch)
            resume_meta = saved["ecdet_training"]
            require_identity_match(resume_meta, identity)
            identity["initialization"] = resume_meta["initialization"]
            del saved

        def load_resume_state(path):
            path = Path(path).resolve(strict=True)
            saved_state = checkpoint_state(path, torch)
            require_identity_match(saved_state["ecdet_training"], identity)
            if saved_state["ecdet_training"].get("initialization") != identity.get("initialization"):
                raise ValueError("resume checkpoint initialization receipt changed")
            if solver.scaler is None or solver.scaler.is_enabled():
                solver.scaler = torch.amp.GradScaler("cuda", enabled=False)
            result = solver.load_state_dict(saved_state)
            solver._ecdet_best_ap = saved_state.get("ecdet_best_ap", 0.0)
            restore_formal_rng(saved_state["ecdet_training_rng"], solver, torch)
            return result

        def state_dict_with_identity():
            state = original_state_dict()
            state["ecdet_best_ap"] = getattr(solver, "_ecdet_best_ap", 0.0)
            state["ecdet_training"] = identity
            state["ecdet_training_rng"] = capture_formal_rng(solver, torch)
            return state

        solver.load_resume_state = load_resume_state
        solver.state_dict = state_dict_with_identity
        initialized = {"done": False}

        def setup_and_initialize():
            nonlocal ema_guard, ema_guard_counts
            if initialized["done"]:
                return
            from irx_data import ir_stem
            if resume is None:
                init = load_pretrained_backbone_and_detector(cfg.model, weights)
            # Constructed lazily by the native solver: wrap before all EMA/optimizer access.
            with torch.random.fork_rng(devices=[]):
                ir_stem.install(cfg.model)
            original_train()
            if solver.scaler is None or solver.scaler.is_enabled():
                solver.scaler = torch.amp.GradScaler("cuda", enabled=False)
            if solver.scaler.is_enabled():
                raise RuntimeError("formal BF16 training requires an explicitly disabled GradScaler")
            if resume is None:
                init = initialize_fresh_solver(solver, weights, loaded=init)
                identity["initialization"] = init
            else:
                if not identity["initialization"]:
                    raise RuntimeError("resume state did not restore a pretrained initialization receipt")
            ema_guard = ema_updates_only_after_optimizer_step(solver.ema, solver.optimizer)
            ema_guard_counts = ema_guard.__enter__()
            attempt["identity"] = identity
            attempt["initialization"] = identity["initialization"]
            current_report = json.loads(report_path.read_text(encoding="utf-8"))
            current_report["identity"] = identity
            current_report["attempts"][-1] = attempt
            atomic_json(report_path, current_report)
            initialized["done"] = True

        solver.train = setup_and_initialize
        attempt.update({
            "source_root": str(source), "source_commit": SOURCE_COMMIT,
            "source_archive_sha256": source_receipt["source_archive_sha256"],
            "source_patch_receipt": str(patch_receipt),
            "raw_loss_guard": raw_loss_guard,
            "official_checkpoint_sha256": OFFICIAL_CHECKPOINT_SHA256,
            "config": str(config), "config_sha256": identity["config_sha256"],
            "formal_epochs": FORMAL_EPOCHS,
            "amp_dtype": args.amp_dtype,
            "autocast_dtype": str(autocast_dtype),
            "data_contract": contract,
            "gpu_lock": str(lock_path), "gpu_before": gpu_before,
            "memory_before": memory_before,
            "optimizer_reinitialized": resume is None,
            "ema_policy": "initialized from loaded model; update only after a real optimizer.step",
            "scaler_policy": "disabled GradScaler (BF16); native loop autocasts with torch.set_autocast_dtype(cuda, bfloat16); criterion runs in FP32",
            "training_loop_policy": FINAL_POLICY,
            "recipe_note": "MMD fixed Final-EMA recipe: continuous 50 epochs, no best.pth reload at epoch 48; not a reproduction of the official EdgeCrafter schedule",
            "test1000_read": False,
        })
        if resume:
            previous = json.loads(report_path.read_text(encoding="utf-8"))
            saved_identity = previous.get("identity", {})
            require_identity_match(saved_identity, identity)
            attempts = list(previous.get("attempts", []))
            attempts.append(attempt)
            report_identity = saved_identity
        else:
            attempts = [attempt]
            report_identity = identity
        atomic_json(report_path, {"status": "running", "identity": report_identity,
                                  "attempts": attempts})
        attempt_recorded = True
        seed_all(46, torch)
        def make_guard():
            guard = TrainingGuard(
                torch, solver.model, solver.criterion, solver.optimizer,
                max_norm=float(cfg.yaml_cfg.get("clip_max_norm", 0.0) or 0.0),
                expect_pred_dtype=torch.bfloat16, expect_loss_dtype=torch.float32).install()
            if resume is None:
                from irx_g0 import arm
                arm(solver, output)
            guard.ema_counts = ema_guard_counts
            guards.append(guard)
            return guard

        guards: list[Any] = []
        loop_summary = formal_fit(solver, torch=torch, output=output, guard_factory=make_guard,
                                  identity=identity, log=lambda m: print(m, flush=True),
                                  stop_after_batches=args.admission_stop_after_batches)
        for guard in guards:
            guard.remove()
        attempt["loop_summary"] = loop_summary
        if not args.admission_stop_after_batches and (solver.ema.updates != 35000 or solver.last_epoch != 49):
            raise RuntimeError("unexpected Final50 EMA or epoch clock")
        if not initialized["done"]:
            raise RuntimeError("formal loop returned without constructing its trainer state")
        if args.admission_stop_after_batches:
            post = solver.postprocessor.to("cuda") if hasattr(solver.postprocessor, "to") else solver.postprocessor
            attempt["admission_export_8_images"] = run_export(
                solver.ema.module, post, solver.val_dataloader,
                Path(contract["validation"]["path"]), output / "admission_export", torch=torch,
                repo_root=args.repo_root.resolve(strict=True), max_images=8, label="admission_ema_8img")
            attempt.update({
                "status": "passed", "stage": "ecdet_x_formal_entry_bounded_admission",
                "admission_checkpoint": str(output / "admission_last.pth"),
                "admission_checkpoint_sha256": sha256(output / "admission_last.pth"),
                "ema_step_guard": dict(ema_guard_counts or {}), "identity": identity,
                "gpu_after": gpu_snapshot(require_idle=False), "memory_after": memory_snapshot(admission=False),
                "formal_training_started": False,
            })
            raise StopIteration  # leave through the shared receipt/finally path below
        final_path = output / "final.pth"
        if final_path.exists():
            raise FileExistsError(f"refusing to replace formal final checkpoint: {final_path}")
        temporary = final_path.with_suffix(".pth.tmp")
        with temporary.open("xb") as stream:
            torch.save(solver.state_dict(), stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(final_path)
        attempt.update({
            "status": "passed", "final_checkpoint": str(final_path),
            "final_checkpoint_bytes": final_path.stat().st_size,
            "final_checkpoint_sha256": sha256(final_path),
            "best_checkpoint_sha256": sha256(output / "best.pth") if (output / "best.pth").is_file() else None,
            "ema_step_guard": dict(ema_guard_counts or {}),
            "identity": identity,
            "gpu_after": gpu_snapshot(require_idle=False),
            "memory_after": memory_snapshot(admission=False),
        })
        if (ema_guard_counts or {}).get("ema_updates") != (ema_guard_counts or {}).get("optimizer_steps"):
            raise RuntimeError(f"EMA update count differs from successful optimizer steps: {ema_guard_counts}")
        # Final EMA (no H600 selection): export + unified scoring in the same locked process.
        post = solver.postprocessor.to("cuda") if hasattr(solver.postprocessor, "to") else solver.postprocessor
        if not args.skip_final_export:
            attempt["final_export"] = run_export(
                solver.ema.module, post, solver.val_dataloader,
            Path(contract["validation"]["path"]), output / "final_export", torch=torch,
            repo_root=args.repo_root.resolve(strict=True))
    except TrainingPaused:
        attempt["status"] = "interrupted"
        attempt["stage"] = "epoch_boundary_pause"
    except StopIteration:
        pass  # bounded admission finished normally
    except Exception as exc:
        attempt["status"] = "failed"
        attempt["errors"].append({"type": type(exc).__name__, "message": str(exc),
                                  "traceback": traceback.format_exc()})
    finally:
        if ema_guard is not None:
            try:
                ema_guard.__exit__(None, None, None)
            except Exception:
                pass
        if gpu_lock_fd is not None:
            os.close(gpu_lock_fd)
        attempt["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        attempt["duration_seconds"] = time.time() - started
        if report_path.exists():
            previous = json.loads(report_path.read_text(encoding="utf-8"))
            attempts = list(previous.get("attempts", []))
            if not attempt_recorded:
                attempts.append(attempt)
            elif attempts:
                attempts[-1] = attempt
            else:
                attempts = [attempt]
            atomic_json(report_path, {"status": attempt["status"],
                                      "identity": previous.get("identity", attempt.get("identity", identity)),
                                      "attempts": attempts})
        else:
            atomic_json(report_path, {"status": attempt["status"],
                                      "identity": attempt.get("identity", {}),
                                      "attempts": [attempt]})
        print(json.dumps({"status": attempt["status"], "receipt": str(report_path),
                          "errors": attempt["errors"]}, ensure_ascii=False), flush=True)
    return 0 if attempt["status"] == "passed" else (75 if attempt["status"] == "interrupted" else 1)


if __name__ == "__main__":
    raise SystemExit(main())
