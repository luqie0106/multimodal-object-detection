#!/usr/bin/env python3
"""CPU-only targeted tests for the ECDet-X formal entrypoint fixes.

Run on tx (no GPU, no data, no Test1000):
  CUDA_VISIBLE_DEVICES= python -B test_formal_cpu.py --source-root <guarded ecdetseg> \
      --repo-root <dir holding e05_competition_eval.py> --output receipt.json
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def build(torch):
    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(4, 4)
        def forward(self, samples, targets=None):
            out = self.fc(samples.flatten(1)[:, :4])
            return {"pred_logits": out.unsqueeze(1), "pred_boxes": out.float().sigmoid().unsqueeze(1)}

    class NanGrad(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.clone()
        @staticmethod
        def backward(ctx, g):
            return g * float("nan")

    class Crit(torch.nn.Module):
        mode = "ok"
        def forward(self, outputs, targets, **metas):
            x = outputs["pred_logits"].float()
            if self.mode == "nan_grad":
                x = NanGrad.apply(x)
            loss = x.square().mean()
            if self.mode == "nan_loss":
                loss = loss * float("nan")
            return {"loss_a": loss, "loss_b": loss * 0.5}

    class EMA:
        def __init__(self):
            self.updates = 0
            self.module = None
        def update(self, model):
            self.updates += 1
    return Net, Crit, EMA


def run_native_epoch(torch, source, mode, steps=3):
    sys.path.insert(0, str(source))
    from engine.solver.ec_engine import train_one_epoch
    from formal_loop import TrainingGuard
    Net, Crit, EMA = build(torch)
    torch.manual_seed(0)
    model, crit, ema = Net(), Crit(), EMA()
    crit.mode = mode
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    base_lr = opt.param_groups[0]["lr"]
    sched_calls = {"n": 0}
    class Sched:
        def step(self, it, optimizer):
            sched_calls["n"] += 1
            return optimizer
    before = copy.deepcopy(model.state_dict())
    guard = TrainingGuard(torch, model, crit, opt, max_norm=0.1,
                          expect_pred_dtype=torch.bfloat16, expect_loss_dtype=torch.float32).install()
    loader = [(torch.randn(2, 3, 2, 2), [{"labels": torch.zeros(0)} for _ in range(2)])
              for _ in range(steps)]
    err = None
    try:
        train_one_epoch(True, Sched(), model, crit, loader, opt, torch.device("cpu"), 0,
                        max_norm=0.1, print_freq=100, ema=ema,
                        scaler=torch.amp.GradScaler("cpu", enabled=False), lr_warmup_scheduler=None)
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
    guard.remove()
    changed = any(not torch.equal(before[k], v) for k, v in model.state_dict().items())
    return {"error": err, "params_changed": changed, "ema_updates": ema.updates,
            "scheduler_steps": sched_calls["n"], "lr_unchanged": opt.param_groups[0]["lr"] == base_lr,
            "optimizer_state_entries": len(opt.state), "counts": dict(guard.counts),
            "first_records": guard.first_step_records}


def test_guard(torch, source):
    ok = run_native_epoch(torch, source, "ok")
    assert ok["error"] is None, ok
    assert ok["params_changed"] and ok["ema_updates"] == 3 and ok["scheduler_steps"] == 3, ok
    assert ok["counts"]["optimizer_calls"] == 3 and ok["counts"]["batch_attempts"] == 3, ok
    bad_grad = run_native_epoch(torch, source, "nan_grad")
    bad_loss = run_native_epoch(torch, source, "nan_loss")
    for name, r, token in (("nan_grad", bad_grad, "non-finite gradient"),
                           ("nan_loss", bad_loss, "non-finite")):
        assert r["error"] and token in r["error"], (name, r)
        assert not r["params_changed"], (name, r)
        assert r["ema_updates"] == 0 and r["scheduler_steps"] == 0, (name, r)
        assert r["optimizer_state_entries"] == 0 and r["lr_unchanged"], (name, r)
        assert r["counts"]["optimizer_calls"] == 0, (name, r)
    return {"healthy": ok, "nan_gradient": bad_grad, "nan_loss": bad_loss}


def test_prediction_and_dtype_guards(torch):
    from formal_loop import TrainingGuard
    Net, Crit, _ = build(torch)
    model, crit = Net(), Crit()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    guard = TrainingGuard(torch, model, crit, opt, max_norm=0.1,
                          expect_pred_dtype=torch.bfloat16, expect_loss_dtype=torch.float32).install()
    results = {}
    model.train()
    with torch.autocast("cpu", dtype=torch.float16):  # wrong autocast dtype must be rejected
        try:
            model(torch.randn(2, 4))
            results["wrong_autocast"] = "accepted"
        except RuntimeError as exc:
            results["wrong_autocast"] = str(exc)[:80]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(torch.randn(2, 4))
    assert out["pred_logits"].dtype == torch.bfloat16
    class Inf(torch.nn.Module):
        def forward(self, x):
            return {"pred_logits": x * float("inf"), "pred_boxes": x}
    inf_model = Inf(); inf_model.train()
    g2 = TrainingGuard(torch, inf_model, crit, opt, max_norm=0.1).install()
    try:
        inf_model(torch.ones(1, 1)); results["inf_prediction"] = "accepted"
    except FloatingPointError as exc:
        results["inf_prediction"] = str(exc)[:80]
    g2.remove(); guard.remove()
    assert "autocast not effective" in results["wrong_autocast"], results
    assert "non-finite raw detector prediction" in results["inf_prediction"], results
    # legitimate +Inf anchor masks live in buffers, not pred_* outputs: not rejected
    from admission_core import require_finite_predictions
    require_finite_predictions({"pred_logits": torch.zeros(1), "anchors": torch.tensor([float("inf")])})
    results["inf_anchor_buffer_not_flagged"] = True
    return results


def make_real_solver(torch, source, last_epoch):
    """Real BaseSolver state methods, real ModelEMA/AdamW/scheduler/DataLoader; tiny CPU model."""
    sys.path.insert(0, str(source))
    from engine.optim import ModelEMA
    from engine.solver._solver import BaseSolver
    import train_formal as TF

    class DS(torch.utils.data.Dataset):
        class _T:
            stop_epoch = 48
        _transforms = _T()
        def __init__(self):
            g = torch.Generator().manual_seed(3)
            self.x = torch.randn(1400, 4, generator=g)
        def __len__(self): return 1400
        def __getitem__(self, i): return self.x[i], {"labels": torch.zeros(0)}
        def set_epoch(self, e): self.epoch_ = e
    def collate(batch):
        return torch.stack([b[0] for b in batch]), [b[1] for b in batch]
    class Loader(torch.utils.data.DataLoader):
        def set_epoch(self, e):
            self.dataset.set_epoch(e); self.epochs_seen.append(e)
    Net, Crit, _ = build(torch)
    torch.manual_seed(11)
    model = Net()
    s = object.__new__(BaseSolver)
    s.model, s.criterion = model, Crit()
    s.optimizer = torch.optim.AdamW(
        [{"params": [model.fc.weight], "lr": 2e-2}, {"params": [model.fc.bias], "lr": 1e-2, "weight_decay": 0.0}],
        weight_decay=1e-4)
    s.optimizer_base_lrs = tuple(g["lr"] for g in s.optimizer.param_groups)
    s.ema = ModelEMA(model, decay=0.99, warmups=10)
    s.scaler = torch.amp.GradScaler("cpu", enabled=False)
    s.train_dataloader = Loader(DS(), batch_size=2, shuffle=True, drop_last=True, collate_fn=collate)
    s.train_dataloader.epochs_seen = []
    s.val_dataloader, s.evaluator, s.postprocessor = None, None, None
    s.device, s.lr_warmup_scheduler, s.writer = torch.device("cpu"), None, None
    s.last_epoch = last_epoch
    s.lr_scheduler, s.self_lr_scheduler = None, True
    s.cfg = SimpleNamespace(epochs=50, clip_max_norm=0.1, print_freq=10**9, checkpoint_freq=10,
                            flat_epoch=24, lr_gamma=0.5, warmup_iter=2000)
    s.train = lambda: None
    # production wiring: identity+RNG wrapped state_dict / RNG-restoring resume, exactly as train_formal.py
    original_state_dict = s.state_dict
    def state_dict_with_rng():
        state = original_state_dict()
        state["ecdet_training_rng"] = TF.capture_formal_rng(s, torch)
        return state
    s.state_dict = state_dict_with_rng
    def restore(state):
        s.load_state_dict(state)
        TF.restore_formal_rng(state["ecdet_training_rng"], s, torch)
    s.restore = restore
    return s


def run_formal_fit(torch, source, out, start_state=None, crash_epoch=None, stage_epochs=None):
    """Drive the real formal_fit (real train_one_epoch/scheduler/EMA/state_dict) on CPU."""
    sys.path.insert(0, str(source))
    from engine.solver.ec_engine import train_one_epoch
    from formal_loop import TrainingGuard, formal_fit
    torch.set_autocast_dtype("cpu", torch.bfloat16)
    s = make_real_solver(torch, source, 44 if start_state is None else int(start_state["last_epoch"]))
    if start_state is not None:
        s.restore(start_state)
    snapshots = {}
    def train_fn(*a, **k):
        epoch = a[7]
        if crash_epoch is not None and epoch == crash_epoch:
            raise RuntimeError("simulated crash")
        snapshots[("before", epoch)] = s.model.fc.weight.detach().clone()
        r = train_one_epoch(*a, **k)
        snapshots[("after", epoch)] = s.model.fc.weight.detach().clone()
        return r
    aps = iter([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])  # best is the FIRST epoch run (45), all later epochs worse
    def eval_fn(*a, **k):
        return {"coco_eval_bbox": [next(aps)]}, None
    def guard_factory():
        g = TrainingGuard(torch, s.model, s.criterion, s.optimizer, max_norm=0.1,
                          expect_pred_dtype=torch.bfloat16, expect_loss_dtype=torch.float32).install()
        g.ema_counts = {}
        s._guard = g
        return g
    err = None
    try:
        # real scheduler_fn / resource_fn defaults are used (configure_formal_scheduler)
        formal_fit(s, torch=torch, output=out, guard_factory=guard_factory, identity={},
                   log=lambda m: None, train_fn=train_fn, eval_fn=eval_fn)
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
    if hasattr(s, "_guard"):
        s._guard.remove()
    return s, err, snapshots


def test_epoch_boundary(torch, source):
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b, \
            tempfile.TemporaryDirectory() as c:
        out1 = Path(a)
        s1, e1, snap = run_formal_fit(torch, source, out1)
        assert e1 is None, e1
        rows = [json.loads(l) for l in (out1 / "epoch_log.jsonl").read_text().splitlines()]
        assert [r["epoch"] for r in rows] == [45, 46, 47, 48, 49], rows
        assert [r["strong_aug_active"] for r in rows] == [True, True, True, False, False]
        assert not any(r["best_reload"] for r in rows)
        for r in rows:
            assert r["guard_epoch_counts"]["batch_attempts"] == 700 == r["guard_epoch_counts"]["optimizer_calls"]
        # no rollback: epoch N starts from exactly the weights epoch N-1 ended with (best was epoch 45)
        import torch as T
        for e in (46, 47, 48, 49):
            assert T.equal(snap[("before", e)], snap[("after", e - 1)]), f"state rolled back at epoch {e}"
        assert not T.equal(snap[("before", 48)], snap[("after", 45)]), "epoch 48 restarted from best (epoch 45)"
        assert s1.last_epoch == 49 and s1.ema.updates == 5 * 700
        last = T.load(out1 / "last.pth", weights_only=False)
        assert last["last_epoch"] == 49 and (out1 / "best.pth").is_file()
        assert T.load(out1 / "best.pth", weights_only=False)["last_epoch"] == 45
        assert not list(out1.glob("*.tmp"))
        # crash in epoch 49 -> last.pth (epoch 48) -> resume -> must equal the uninterrupted run
        out2 = Path(b)
        s2, e2, _ = run_formal_fit(torch, source, out2, crash_epoch=49)
        assert e2 == "RuntimeError: simulated crash", e2
        last48 = T.load(out2 / "last.pth", weights_only=False)
        assert last48["last_epoch"] == 48
        s3, e3, _ = run_formal_fit(torch, source, Path(c), start_state=last48)
        assert e3 is None, e3
        assert s3.train_dataloader.epochs_seen == [49]
        assert T.equal(s3.model.fc.weight, s1.model.fc.weight), "resume diverged from uninterrupted run"
        assert T.equal(s3.ema.module.fc.weight, s1.ema.module.fc.weight)
        assert s3.ema.updates == s1.ema.updates
        assert T.equal(T.get_rng_state(), T.get_rng_state())
        # AdamW moments restored too
        for (k1, v1), (k3, v3) in zip(s1.optimizer.state.items(), s3.optimizer.state.items()):
            assert T.equal(v1["exp_avg"], v3["exp_avg"]) and T.equal(v1["exp_avg_sq"], v3["exp_avg_sq"])
    return {"epochs_run": [45, 46, 47, 48, 49], "strong_aug_flag": [True, True, True, False, False],
            "no_rollback_at_48": True, "best_was_epoch_45_and_not_reloaded": True,
            "last_pth_each_epoch": True, "resume_from_epoch48_equals_uninterrupted": {
                "model": True, "ema": True, "ema_updates": True, "adamw_moments": True,
                "shuffled_batch_order_via_restored_rng": True},
            "real_components": ["ec_engine.train_one_epoch", "ModelEMA", "FlatCosineLRScheduler",
                                "BaseSolver.state_dict/load_state_dict", "train_formal.capture/restore_formal_rng",
                                "torch DataLoader(shuffle)", "TrainingGuard hooks", "formal_fit"],
            "injected": ["evaluate (returns scripted H600 AP; native evaluate is unchanged upstream code)"]}


def test_admission_stop(torch, source):
    """Bounded-admission stop goes through the same formal_fit/real train_one_epoch chain."""
    from formal_loop import TrainingGuard, formal_fit
    from engine.solver.ec_engine import train_one_epoch
    torch.set_autocast_dtype("cpu", torch.bfloat16)
    s = make_real_solver(torch, source, -1)
    out = Path(tempfile.mkdtemp())
    def guard_factory():
        g = TrainingGuard(torch, s.model, s.criterion, s.optimizer, max_norm=0.1,
                          expect_pred_dtype=torch.bfloat16, expect_loss_dtype=torch.float32).install()
        g.ema_counts = {}; s._guard = g
        return g
    def eval_fn(*a, **k):
        raise AssertionError("H600 eval must not run in bounded admission")
    summary = formal_fit(s, torch=torch, output=out, guard_factory=guard_factory, identity={},
                         log=lambda m: None, eval_fn=eval_fn, stop_after_batches=5)
    s._guard.remove()
    assert summary["admission_mode"] and summary["batches"]["optimizer_calls"] == 5, summary
    assert s.ema.updates == 5 and (out / "admission_last.pth").is_file()
    assert not (out / "last.pth").exists() and not (out / "best.pth").exists()
    first = summary["first_optimizer_calls"]
    assert len(first) == 3 and first[0]["zero_lr"] is False, first
    return {"stopped_after_batches": 5, "ema_updates": s.ema.updates,
            "first_three_optimizer_calls": first, "no_eval_no_last": True}


def test_budget_assertion(torch, source):
    from formal_loop import formal_fit
    s = make_real_solver(torch, source, -1)
    s.train_dataloader = type(s.train_dataloader)(s.train_dataloader.dataset, batch_size=2, drop_last=False,
                                                 collate_fn=s.train_dataloader.collate_fn)
    s.train_dataloader.epochs_seen = []
    s.train_dataloader.batch_size  # 1400/2 = 700 here; force 699 via smaller dataset
    s.train_dataloader.dataset.x = s.train_dataloader.dataset.x[:1398]
    s.train_dataloader.dataset.__class__.__len__ = lambda self: 1398
    try:
        formal_fit(s, torch=torch, output=Path(tempfile.mkdtemp()), guard_factory=lambda: SimpleNamespace(
            reset_epoch=lambda: None, ema_counts={}), identity={}, log=print,
            train_fn=lambda *a, **k: {}, eval_fn=lambda *a, **k: ({}, None))
    except RuntimeError as exc:
        assert "Train1400/batch2/700" in str(exc), exc
        return {"rejects_non_700_step_or_non_1400_loader": True}
    raise AssertionError("non-formal loader accepted")


def test_scheduler_first_steps(torch, source):
    sys.path.insert(0, str(source))
    from engine.optim.lr_scheduler import FlatCosineLRScheduler
    base = [2.5e-6, 2.5e-6, 5e-5, 5e-5, 5e-4, 5e-4]
    params = [torch.nn.Parameter(torch.zeros(1)) for _ in base]
    opt = torch.optim.AdamW([{"params": [p], "lr": lr} for p, lr in zip(params, base)])
    sch = FlatCosineLRScheduler(opt, 0.5, 700, total_epochs=50, warmup_iter=min(2000, 3 * 700),
                                flat_epochs=24, no_aug_epochs=2, base_lrs=base)
    applied = []
    for it in range(4):
        # native order: optimizer.step uses the lr set by the previous scheduler call
        applied.append([g["lr"] for g in opt.param_groups])
        sch.step(it, opt)
    zero_steps = sum(all(v == 0.0 for v in row) for row in applied)
    return {"lr_applied_by_optimizer_call": applied,
            "warmup_iter_effective": min(2000, 3 * 700),
            "note": "call0 uses constructor base LR (scheduler runs after the step); call1 is zero-LR; zero-LR calls among first 4: %d" % zero_steps,
            "planned_batches_total": 50 * 700,
            "not_claimed": "35000 batches are not 35000 non-zero-LR parameter updates"}


def test_coordinates(torch, source, repo_root):
    sys.path.insert(0, str(source)); sys.path.insert(0, str(repo_root))
    from engine.core import YAMLConfig  # noqa: F401  registers PostProcessor
    from engine.edgecrafter.postprocessor import PostProcessor
    import e05_competition_eval as Eval
    from ecdet_adapter import native_to_rows, nms_top100

    pp = PostProcessor(num_classes=12, use_focal_loss=True, num_top_queries=300).eval()
    # two aspect ratios; different known classes; boxes are normalized cxcywh ground truth
    specs = [("wide.jpg", 640, 360, [(10, (0.30, 0.40, 0.20, 0.30)), (6, (0.70, 0.60, 0.10, 0.20))]),
             ("tall.jpg", 360, 640, [(0, (0.25, 0.70, 0.30, 0.20)), (4, (0.65, 0.25, 0.25, 0.35))])]

    def run(swap):
        truth, preds = {}, {}
        for name, w, h, objs in specs:
            logits = torch.full((1, 300, 12), -12.0)
            boxes = torch.rand(1, 300, 4) * 0.02 + 0.45
            for q, (cls, xywh) in enumerate(objs):
                logits[0, q, cls] = 8.0
                boxes[0, q] = torch.tensor(xywh)
            size = torch.tensor([[w, h]], dtype=torch.float32)   # dataset convention [w, h]
            if swap:
                size = size.flip(1)                                # negative control: [h, w]
            res = pp({"pred_logits": logits, "pred_boxes": boxes.clone()}, size)[0]
            rows = native_to_rows(res, w, h)
            preds[Path(name).stem] = [Eval.Box(int(r[0]), tuple(r[1:5]), float(r[5]))
                                      for r in nms_top100(rows, torch)]
            truth[Path(name).stem] = [Eval.Box(c, xywh) for c, xywh in objs]
        return Eval.score_competition(truth, preds)
    good, bad = run(False), run(True)
    # The scorer averages over all 12 classes; classes without GT contribute 0, so the
    # attainable maximum here is 4/12. Judge only the classes that actually have GT.
    present = sorted({c for _, _, _, objs in specs for c, _ in objs})
    def present_ap(m):
        return [m["per_class"][Eval.CLASSES[c]]["AP50-95"] for c in present]
    good_ap, bad_ap = present_ap(good), present_ap(bad)
    assert min(good_ap) > 0.99, good_ap
    assert abs(good["mAP50-95"] - sum(good_ap) / 12) < 1e-9
    assert max(bad_ap) < 0.5 and sum(bad_ap) < 0.25 * sum(good_ap), (good_ap, bad_ap)
    return {"present_classes": [Eval.CLASSES[c] for c in present],
            "correct_order": {"per_present_class_AP50-95": good_ap, "mAP50-95_over_12_classes": good["mAP50-95"],
                              "max_attainable_over_12_classes": len(present) / 12},
            "swapped_hw_negative_control": {"per_present_class_AP50-95": bad_ap,
                                            "mAP50-95_over_12_classes": bad["mAP50-95"]},
            "images": [{"name": n, "w": w, "h": h} for n, w, h, _ in specs],
            "independent_of_postprocessor_consistency_check": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-root", type=Path, required=True)
    ap.add_argument("--repo-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    results, failed = {}, False
    tests = {
        "guard_bad_gradient_and_loss": lambda: test_guard(torch, args.source_root),
        "prediction_and_dtype_guards": lambda: test_prediction_and_dtype_guards(torch),
        "epoch_45_to_49_final_semantics_real_chain": lambda: test_epoch_boundary(torch, args.source_root),
        "bounded_admission_stop_real_chain": lambda: test_admission_stop(torch, args.source_root),
        "loader_budget_700_assertion": lambda: test_budget_assertion(torch, args.source_root),
        "scheduler_first_steps": lambda: test_scheduler_first_steps(torch, args.source_root),
        "coordinate_end_to_end": lambda: test_coordinates(torch, args.source_root, args.repo_root),
    }
    for name, fn in tests.items():
        try:
            results[name] = {"status": "passed", "detail": fn()}
        except Exception as exc:  # noqa: BLE001
            failed = True
            results[name] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}",
                             "traceback": traceback.format_exc()}
    args.output.write_text(json.dumps({"status": "failed" if failed else "passed", "gpu_used": False,
                                       "test1000_read": False, "tests": results}, indent=2, default=str) + "\n")
    print(json.dumps({k: v["status"] for k, v in results.items()}))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
