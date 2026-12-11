"""MMD fixed-Final formal loop for ECDet-X.

Reuses upstream ``train_one_epoch``/``evaluate`` unchanged. Differences from the
pinned ``ECSolver.fit``:

* numeric guards (``TrainingGuard``) run as forward/optimizer-pre hooks, so a bad
  prediction, loss or gradient raises *before* ``optimizer.step``; EMA and the LR
  scheduler run after the step in the native loop and therefore never advance;
* no ``best.pth`` reload at ``stop_epoch``: the final epochs continue the same model,
  optimizer, EMA, scheduler and RNG state (Final EMA, no H600 selection);
* ``last.pth`` is saved atomically after every epoch, after
  that epoch's H600 evaluation, so the saved RNG is the exact epoch boundary;
* upstream ``stats(cfg)`` (consumes RNG via ``torch.randn``) and the extra
  re-evaluation before resume are not run.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

from admission_core import gradient_evidence, require_finite_predictions

FINAL_POLICY = "mmd-fixed-final-ema-no-best-reload-v1"
EXPECTED_STEPS_PER_EPOCH = 700
EXPECTED_EPOCHS = 150
EXPECTED_BATCH = 2


class TrainingPaused(Exception):
    pass


class AdmissionComplete(Exception):
    """Raised after the Nth fully completed batch in bounded admission mode."""


def atomic_torch_save(payload, path: Path, torch) -> None:
    """Write-then-rename; replaces an existing file only after a durable write."""
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


class TrainingGuard:
    """Pre-update numeric guard that reuses the admission checks.

    Hooks fire in this order for each native iteration: model forward ->
    criterion forward -> (backward, clip) -> optimizer pre-step. Raising in any
    of them aborts before ``optimizer.step``, ``ema.update`` and the scheduler.
    """

    def __init__(self, torch, model, criterion, optimizer, *, max_norm: float,
                 expect_pred_dtype=None, expect_loss_dtype=None,
                 first_steps: int = 3, audit_every: int = 100):
        self.torch, self.model, self.criterion, self.optimizer = torch, model, criterion, optimizer
        self.max_norm = float(max_norm)
        self.expect_pred_dtype, self.expect_loss_dtype = expect_pred_dtype, expect_loss_dtype
        self.first_steps, self.audit_every = first_steps, audit_every
        self.counts = {"batch_attempts": 0, "optimizer_calls": 0,
                       "zero_lr_optimizer_calls": 0, "nonzero_lr_optimizer_calls": 0,
                       "full_gradient_audits": 0}
        self.first_step_records: list[dict[str, Any]] = []
        self.max_post_clip_grad_norm = 0.0
        self._handles: list[Any] = []

    def install(self):
        self._handles = [
            self.model.register_forward_hook(self._on_model),
            self.criterion.register_forward_hook(self._on_criterion),
            self.optimizer.register_step_pre_hook(self._on_step),
        ]
        return self

    def remove(self):
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def reset_epoch(self):
        self._epoch_start = dict(self.counts)

    def epoch_delta(self) -> dict[str, int]:
        return {key: self.counts[key] - self._epoch_start[key] for key in self.counts}

    def _on_model(self, module, _inputs, output):
        if not module.training:
            return
        self.counts["batch_attempts"] += 1
        require_finite_predictions(output)
        logits = output.get("pred_logits") if isinstance(output, dict) else None
        if self.expect_pred_dtype is not None and (
                logits is None or logits.dtype != self.expect_pred_dtype):
            raise RuntimeError(f"autocast not effective: pred_logits dtype "
                               f"{getattr(logits, 'dtype', None)}, expected {self.expect_pred_dtype}")

    def _on_criterion(self, module, _inputs, output):
        if not module.training or not isinstance(output, dict):
            return
        torch = self.torch
        values = [v for v in output.values() if torch.is_tensor(v) and v.is_floating_point()]
        if self.expect_loss_dtype is not None and any(v.dtype != self.expect_loss_dtype for v in values):
            raise RuntimeError("criterion losses are not in the audited FP32 arithmetic")
        total = sum(v.detach().float().sum() for v in values)
        if not bool(torch.isfinite(total).item()):
            raise FloatingPointError(f"non-finite total loss before backward: {float(total)}")

    def _on_step(self, optimizer, _args, _kwargs):
        torch = self.torch
        grads = [p.grad for g in optimizer.param_groups for p in g["params"] if p.grad is not None]
        if not grads:
            raise RuntimeError("optimizer.step called with no gradients")
        index = self.counts["optimizer_calls"]
        total_norm = float(torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads))).item())
        finite = math.isfinite(total_norm)
        if (not finite) or index < self.first_steps or index % self.audit_every == 0:
            # Full admission audit (per-tensor finite check) on first steps,
            # periodically, and to attribute any failure.
            _norm, full_finite, _nz, _cand = gradient_evidence(self.model)
            self.counts["full_gradient_audits"] += 1
            if not full_finite:
                raise FloatingPointError("non-finite gradient detected before optimizer update")
        if not finite:
            raise FloatingPointError(f"non-finite gradient norm before optimizer update: {total_norm}")
        if self.max_norm > 0 and total_norm > self.max_norm * (1 + 1e-3) + 1e-6:
            raise RuntimeError(f"gradient clipping not applied: norm {total_norm} > {self.max_norm}")
        self.max_post_clip_grad_norm = max(self.max_post_clip_grad_norm, total_norm)
        lrs = [float(g["lr"]) for g in optimizer.param_groups]
        zero = all(lr == 0.0 for lr in lrs)
        self.counts["optimizer_calls"] += 1
        self.counts["zero_lr_optimizer_calls" if zero else "nonzero_lr_optimizer_calls"] += 1
        if index < self.first_steps:
            self.first_step_records.append({"optimizer_call": index, "lr_by_group": lrs,
                                            "zero_lr": zero, "post_clip_grad_norm": total_norm})


def formal_fit(solver, *, torch, output: Path, guard_factory, identity: dict[str, Any],
               log, train_fn=None, eval_fn=None, scheduler_fn=None,
               resource_fn=None, stop_after_batches: int | None = None) -> dict[str, Any]:
    """Run epochs start_epoch..149 with the native train/eval functions.

    ``*_fn`` default to the pinned upstream/admission implementations; they are
    injectable only so the epoch-boundary semantics can be tested on CPU.
    """
    if train_fn is None or eval_fn is None:
        from engine.solver.ec_engine import evaluate, train_one_epoch
        train_fn, eval_fn = train_fn or train_one_epoch, eval_fn or evaluate
    if scheduler_fn is None or resource_fn is None:
        from train_admission import configure_formal_scheduler, resource_peak_snapshot
        scheduler_fn = scheduler_fn or configure_formal_scheduler
        resource_fn = resource_fn or resource_peak_snapshot
    configure_formal_scheduler, resource_peak_snapshot = scheduler_fn, resource_fn
    train_one_epoch, evaluate = train_fn, eval_fn

    solver.train()  # patched: pretrained init (fresh) or guarded resume, scaler disabled, EMA guard
    guard = guard_factory()
    cfg = solver.cfg
    loader = solver.train_dataloader
    transforms = loader.dataset._transforms
    sched = configure_formal_scheduler(solver)
    steps = len(loader)
    if (steps != EXPECTED_STEPS_PER_EPOCH or loader.batch_size != EXPECTED_BATCH
            or int(cfg.epochs) != EXPECTED_EPOCHS or len(loader.dataset) != 1400):
        raise RuntimeError(f"formal loader must be Train1400/batch2/700 steps/150 epochs, got "
                           f"{len(loader.dataset)}/{loader.batch_size}/{steps}/{cfg.epochs}")
    stop_aug = int(transforms.stop_epoch)
    start_epoch = int(solver.last_epoch) + 1
    best_path = output / "best.pth"
    top1 = 0.0
    if (output / "epoch_log.jsonl").exists():
        top1 = max((json.loads(line).get("h600_coco_ap_diagnostic") or 0.0 for line in (output / "epoch_log.jsonl").read_text().splitlines()), default=0.0)
    top1 = max(top1, getattr(solver, "_ecdet_best_ap", 0.0))
    history_path = output / "epoch_log.jsonl"
    if stop_after_batches:
        original_step = solver.lr_scheduler.step
        done = {"n": 0}

        def counted_step(current_iter, optimizer):
            result = original_step(current_iter, optimizer)  # EMA already updated by the native loop
            done["n"] += 1
            if done["n"] >= stop_after_batches:
                raise AdmissionComplete
            return result

        solver.lr_scheduler.step = counted_step
    summary = {"policy": FINAL_POLICY, "scheduler": sched, "start_epoch": start_epoch,
               "best_reload": False, "epochs_completed_this_attempt": 0}
    epoch_seconds: list[float] = []
    for epoch in range(start_epoch, int(cfg.epochs)):
        loader.set_epoch(epoch)
        guard.reset_epoch()
        t0 = time.perf_counter()
        try:
            train_stats = train_one_epoch(
                solver.self_lr_scheduler, solver.lr_scheduler, solver.model, solver.criterion,
                loader, solver.optimizer, solver.device, epoch,
                max_norm=cfg.clip_max_norm, print_freq=cfg.print_freq, ema=solver.ema,
                scaler=solver.scaler, lr_warmup_scheduler=solver.lr_warmup_scheduler,
                writer=solver.writer)
        except AdmissionComplete:
            seconds = time.perf_counter() - t0
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            atomic_torch_save(solver.state_dict(), output / "admission_last.pth", torch)
            summary.update({
                "admission_mode": True, "batches": guard.epoch_delta(), "train_seconds": seconds,
                "seconds_per_batch": seconds / max(1, guard.epoch_delta()["batch_attempts"]),
                "ema_updates_total": int(solver.ema.updates),
                "lr_by_group_after": [float(g["lr"]) for g in solver.optimizer.param_groups],
                "first_optimizer_calls": guard.first_step_records,
                "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
                "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()) if torch.cuda.is_available() else 0,
                "resource_peak": resource_peak_snapshot(),
                "note": "bounded admission stop: mid-epoch state, restore-entry check only; not an epoch-boundary resume"})
            return summary
        train_seconds = time.perf_counter() - t0
        delta = guard.epoch_delta()
        if delta["batch_attempts"] != steps or delta["optimizer_calls"] != steps:
            raise RuntimeError(f"epoch {epoch}: expected {steps} batches/optimizer calls, got {delta}")
        solver.last_epoch += 1

        module = solver.ema.module if solver.ema else solver.model
        t1 = time.perf_counter()
        test_stats = {}
        if (epoch + 1) % 5 == 0 or epoch + 1 == int(cfg.epochs):
            test_stats, _evaluator = evaluate(module, solver.criterion, solver.postprocessor,
                                              solver.val_dataloader, solver.evaluator, solver.device)
        eval_seconds = time.perf_counter() - t1
        h600_ap = float(test_stats["coco_eval_bbox"][0]) if "coco_eval_bbox" in test_stats else None
        best_saved = False
        if h600_ap is not None and h600_ap > top1:  # diagnostic only; never reloaded
            top1 = h600_ap
            solver._ecdet_best_ap = top1
            atomic_torch_save(solver.state_dict(), output / "best.pth", torch)
            best_saved = True

        t2 = time.perf_counter()
        atomic_torch_save(solver.state_dict(), output / "last.pth", torch)
        if (epoch + 1) % int(cfg.checkpoint_freq) == 0:
            atomic_torch_save(solver.state_dict(), output / f"checkpoint{epoch:04}.pth", torch)
        save_seconds = time.perf_counter() - t2

        row = {
            "epoch": epoch, "last_epoch_after": int(solver.last_epoch),
            "strong_aug_active": epoch < stop_aug, "best_reload": False,
            "train_seconds": train_seconds, "eval_seconds": eval_seconds, "save_seconds": save_seconds,
            "train_images_per_second": steps * EXPECTED_BATCH / train_seconds,
            "h600_coco_ap_diagnostic": h600_ap, "best_saved_diagnostic": best_saved,
            "guard_epoch_counts": delta, "ema_updates_total": int(solver.ema.updates),
            "ema_step_guard_attempt_total": dict(getattr(guard, "ema_counts", {}) or {}),
            "lr_by_group_after_epoch": [float(g["lr"]) for g in solver.optimizer.param_groups],
            "max_post_clip_grad_norm": guard.max_post_clip_grad_norm,
            "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
            "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()) if torch.cuda.is_available() else 0,
            "resource_peak": resource_peak_snapshot(),
            "train_loss_avg": train_stats.get("loss"),
        }
        with history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        epoch_seconds.append(train_seconds + eval_seconds + save_seconds)
        summary["epochs_completed_this_attempt"] += 1
        log(f"epoch {epoch} done: train {train_seconds:.0f}s eval {eval_seconds:.0f}s "
            f"save {save_seconds:.0f}s H600 AP(diag) {h600_ap}")
        if len(epoch_seconds) == 2:
            mean = sum(epoch_seconds) / 2
            remaining = int(cfg.epochs) - (epoch + 1)
            estimate = {"basis": "mean of first two epochs of this attempt (includes eval+save)",
                        "mean_epoch_seconds": mean, "remaining_epochs": remaining,
                        "projected_remaining_hours": mean * remaining / 3600,
                        "projected_total_hours_if_fresh": mean * int(cfg.epochs) / 3600,
                        "uncertainty": "epochs >= 24 lose mosaic and speed may change"}
            (output / "budget_estimate.json").write_text(json.dumps(estimate, indent=2) + "\n")
            summary["budget_estimate"] = estimate
        if os.environ.get("MMD_PAUSE_FILE") and Path(os.environ["MMD_PAUSE_FILE"]).exists():
            raise TrainingPaused("saved last.pth at epoch boundary")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    summary["first_optimizer_calls"] = guard.first_step_records
    summary["guard_counts_this_attempt"] = dict(guard.counts)
    return summary
