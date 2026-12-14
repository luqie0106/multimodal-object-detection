"""Guard the Train2000 epoch boundary before the native solver's permissive load."""
import hashlib
import json
from pathlib import Path

BASE = [2.5e-6, 2.5e-6, 5e-5, 5e-5, 5e-4, 5e-4, 5e-5]


def effective_hash(cfg):
    # Include merged YAML and runtime IR overlay, not a resume path or run-time device.
    cfg = {k: v for k, v in cfg.yaml_cfg.items() if k not in ("resume", "output_dir", "device")}
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def ordered_names(solver):
    names = {id(p): name for name, p in solver.model.named_parameters()}
    return [[names[id(p)] for p in g["params"]] for g in solver.optimizer.param_groups]


def clock(base, epoch):
    return dict(type="FlatCosineLRScheduler", base_lrs=list(base), gamma=0.5,
                steps_per_epoch=1000, epochs=50, warmup_iter=2000, flat_epochs=24,
                no_aug_epochs=2, completed_updates=(epoch + 1) * 1000)


def next_lr(step):
    from engine.optim.lr_scheduler import flat_cosine_schedule
    if not step:
        return BASE
    return [flat_cosine_schedule(50000, 2000, 24000, 2000, step-1, x, x*.5) for x in BASE]


def check_loaded(solver):
    n = (solver.last_epoch + 1) * 1000
    if (list(solver.optimizer_base_lrs) != BASE or solver.ema.updates != n or
            [g["lr"] for g in solver.optimizer.param_groups] != next_lr(n)):
        raise ValueError("optimizer base, EMA or next LR differs from absolute clock")


def load_guarded(solver, state):
    epoch = state["last_epoch"]
    n = (epoch+1)*1000
    if (not 0 <= epoch < 50 or state["ecdet_scheduler"] != clock(BASE, epoch)
            or state["ema"]["updates"] != n or state["scaler"] != {}
            or set(state["model"]) != set(solver.model.state_dict())
            or set(state["ema"]["module"]) != set(solver.ema.module.state_dict())):
        raise ValueError("missing raw/EMA or inconsistent Full50 state")
    if state["optimizer_parameter_names"] != ordered_names(solver):
        raise ValueError("optimizer parameter order changed")
    opt = state["optimizer"]
    if ([g["lr"] for g in opt["param_groups"]] != next_lr(n)
            or [g["params"] for g in opt["param_groups"]] !=
               [g["params"] for g in solver.optimizer.state_dict()["param_groups"]]):
        raise ValueError("optimizer slot mapping / next LR mismatch")
    for g, saved in zip(solver.optimizer.param_groups, opt["param_groups"]):
        if any(g[k] != saved[k] for k in ("betas", "eps", "weight_decay")):
            raise ValueError("optimizer recipe changed")
        for p, idx in zip(g["params"], saved["params"]):
            m = opt["state"][idx]
            if int(m["step"]) != n or any(m[k].shape != p.shape or m[k].dtype != p.dtype
                                         for k in ("exp_avg","exp_avg_sq")):
                raise ValueError("bad Adam state shape, dtype or clock")
    solver.load_state_dict(state)
    check_loaded(solver)
