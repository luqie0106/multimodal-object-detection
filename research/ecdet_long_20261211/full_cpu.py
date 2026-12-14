"""Train2000 admission (CPU only), or terminal independent CPU readback."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json
from pathlib import Path
import sys
import torch

from train_formal import (load_solver, sha256, atomic_json, data_contract, seed_all,
                          load_pretrained_backbone_and_detector, initialize_fresh_solver,
                          require_identity_match, verify_raw_loss_guard)
from full_state import BASE, ordered_names, clock, load_guarded, check_loaded, next_lr, effective_hash
from train_admission import configure_formal_scheduler

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[2]
ROOT = Path("/home/luqie/projects/mmd")
HIST = ROOT / "runs/research/ecdet_x_migration_20261209"
SOURCE = HIST / "source-guarded-04/ecdetseg"
OLD = ROOT / "runs/research/irx-r12-20261213a/train"
CONF = HERE / "train2000.yml"
sys.path.insert(0, str(SOURCE))
from irx_data import ir_stem


def read(path):
    return json.loads(path.read_text())


def solver_cpu(fresh):
    cfg, solver = load_solver(SOURCE, CONF, RUN / "cpu-staging", None, device="cpu")
    digest = effective_hash(cfg)
    contract = data_contract(cfg, SOURCE)
    seed_all(46, torch)
    if fresh:
        init = load_pretrained_backbone_and_detector(cfg.model, HIST / "ecdet_x_o3652coco.pth")
    with torch.random.fork_rng(devices=[]):
        stem = ir_stem.install(cfg.model)
    solver.train()  # upstream setup only, no train_one_epoch
    assert len(solver.train_dataloader) == 1000 and solver.train_dataloader.batch_size == 2
    assert not solver.scaler.is_enabled() and not torch.cuda.is_initialized()
    assert not solver.train_dataloader.dataset.permute_ir and not stem.ir_conv.weight.count_nonzero()
    if fresh:
        init = initialize_fresh_solver(solver, HIST / "ecdet_x_o3652coco.pth", loaded=init)
        check_loaded(solver)
    return solver, digest, contract, init if fresh else None


def verify():
    verify_raw_loss_guard(SOURCE, SOURCE.parent / "prepare_source_receipt.json")
    s, digest, data, init = solver_cpu(True)
    groups = init["optimizer_group_audit"]["groups"]
    assert [g["parameter_tensors"] for g in groups] == [56,109,131,229,6,5,1]
    old = read(OLD/"irx_config.json")
    old["train_dataloader"]["dataset"]["ann_file"] = data["train"]["path"]
    assert json.loads(json.dumps({k:s.cfg.yaml_cfg[k] for k in old})) == old
    ds = s.train_dataloader.dataset
    for e in [0, 24, 48]:
        ds.set_epoch(e)
        x, y = ds[113]
        assert x.shape == (6,1024,1024) and y["image_id"].numel() == (4 if e == 0 else 1)

    # Real IRX epoch-40 state (28k calls). In-memory clock fixture only:
    # re-express 28k as 28 Full epochs and assign the Full continuation LR.
    # No historical file is rewritten and no such fixture is accepted by train_formal.
    hist = torch.load(OLD / "checkpoint0039.pth", weights_only=True, map_location="cpu", mmap=True)
    assert hist["last_epoch"] == 39 and hist["ema"]["updates"] == 28000
    assert hist["ecdet_training"]["initialization"]["optimizer_group_audit"] == init["optimizer_group_audit"]
    hist["last_epoch"] = 27
    hist["ecdet_scheduler"] = clock(BASE, 27)
    hist["optimizer_parameter_names"] = ordered_names(s)
    for g, lr in zip(hist["optimizer"]["param_groups"], next_lr(28000)):
        g["lr"] = lr
    for k in ("model", "ema", "optimizer"):
        try:
            load_guarded(s, {i:v for i,v in hist.items() if i != k})
        except (ValueError, KeyError):
            continue
        raise RuntimeError("incomplete state accepted")
    load_guarded(s, hist)
    sch = configure_formal_scheduler(s)
    assert all(torch.equal(v, hist["model"][k]) for k,v in s.model.state_dict().items())
    assert all(torch.equal(v, hist["ema"]["module"][k]) for k,v in s.ema.module.state_dict().items())
    opt = s.optimizer.state_dict()["state"]
    assert all(torch.equal(v[k], hist["optimizer"]["state"][i][k])
               for i,v in opt.items() for k in ("step","exp_avg","exp_avg_sq"))
    assert s.ema.updates == 28000 and s.lr_scheduler.base_lrs == BASE
    first = [g["lr"] for g in s.optimizer.param_groups]
    assert first == next_lr(28000)
    rows = {}
    for k in [28000,0,1,1999,2000,23999,24000,47999,48000,49999]:
        s.lr_scheduler.step(k, s.optimizer)
        rows[k] = [g["lr"] for g in s.optimizer.param_groups]
        assert rows[k] == next_lr(k+1)
    assert rows[0] == [0.]*7 and rows[24000] == BASE and rows[48000] == [x/2 for x in BASE]
    assert not torch.cuda.is_initialized()
    return dict(status="passed", device="cpu", train_images=data["train"]["images"],
        boxes=data["train"]["target_label_count"], overlap=data["train_h600_overlap"],
        effective_sha256=digest, official_sha256=data["official_initialization_sha256"],
        tensors=[g["parameter_tensors"] for g in groups], base_lrs=BASE,
        loader_views=[0,24,48], scheduler=sch, after_step_lrs=rows,
        resume_fixture="Historical IRX e40, real raw/EMA and 537 Adam states; clock and LR re-expressed at Full u=28000 in RAM only. No GPU restart or loader replay.",
        raw_ema_adam_equal=True, missing_raw_ema_adam_rejected=True,
        restored_updates=s.ema.updates, first_lr_after_restore=first, test1000_read=False)


def finish():
    train = RUN / "train"
    job = read(RUN / "job/train.result.json")
    rec = read(train / "run_receipt.json")
    last = rec["attempts"][-1]
    if job["exit_code"] != 0 or rec["status"] != "passed" or last["status"] != "passed":
        raise RuntimeError("no successful training process")
    path = train / "final.pth"
    h = sha256(path)
    assert last["final_checkpoint_sha256"] == h
    st = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    s, digest, data, _ = solver_cpu(False)
    ident = st["ecdet_training"]
    require_identity_match(ident, rec["identity"])
    assert ident["effective_sha256"] == digest == read(RUN / "cpu.json")["effective_sha256"]
    assert ident["train_annotation_sha256"] == data["train"]["sha256"]
    assert ident["config_sha256"] == sha256(CONF)
    assert ident["run_id"] == RUN.name and st["last_epoch"] == 49
    load_guarded(s, st)
    s.ema.module.load_state_dict(st["ema"]["module"], strict=True)
    rows = [json.loads(l) for l in (train / "epoch_log.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in rows] == list(range(50))
    assert not any(r["best_reload"] or r["best_saved_diagnostic"] for r in rows)
    counts = {k:sum(r["guard_epoch_counts"][k] for r in rows)
              for k in ("optimizer_calls","zero_lr_optimizer_calls","nonzero_lr_optimizer_calls")}
    assert counts["optimizer_calls"] == s.ema.updates == 50000 and counts["zero_lr_optimizer_calls"] == 1
    return dict(status="complete", exit_code=job["exit_code"], final=str(path), final_sha256=h,
        training=str(train/"run_receipt.json"), last_epoch=st["last_epoch"], ema_updates=s.ema.updates,
        production_weight_state="ema.module", scheduler=st["ecdet_scheduler"], **counts,
        official_sha256=ident["official_checkpoint_sha256"], config_sha256=ident["config_sha256"],
        effective_sha256=digest, train_sha256=ident["train_annotation_sha256"],
        training_wall_s=sum(r["duration_seconds"] for r in rec["attempts"]),
        peak_allocated_MiB=max(r["cuda_peak_allocated_bytes"] for r in rows)/2**20,
        peak_reserved_MiB=max(r["cuda_peak_reserved_bytes"] for r in rows)/2**20,
        G0=read(train/"g0.json"), validation="none; Train2000 includes H600", test1000_read=False)


if __name__ == "__main__":
    if sys.argv[1:] == ["verify"]:
        atomic_json(RUN / "cpu.json", verify())
    elif sys.argv[1:] == ["finish"]:
        atomic_json(RUN / "train/complete.json", finish())
    else:
        raise ValueError("verify or finish required")
