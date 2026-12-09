"""Single-stage entrypoints; existing systemd/score facilities remain in use."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import random
import signal
import sys
import time
import traceback

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT))
from research.query_ir import runtime as R

STOP = False


def stop(_sig, _frame):
    global STOP
    STOP = True


def configure(a):
    R.tx_only()
    import torch
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    config = json.loads(a.config.read_text())
    if a.source:
        config["source"] = a.source
    if a.corners:
        config["head"]["corners"] = True
    if a.updates:
        config["updates"] = a.updates
    if a.split:
        config["split"] = a.split
    if a.wall_seconds:
        config["wall_seconds"] = a.wall_seconds
    if a.batch:
        config["batch"] = a.batch
    if a.accumulate:
        config["accumulate"] = a.accumulate
    if config["updates"] < 1 or config["accumulate"] < 1 or config.get("batch", 1) < 1:
        raise ValueError("Positive updates/accumulation required")
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    return torch, config


def provenance(identity):
    identity["sources"] = {str(p.relative_to(CODE_ROOT)): R.sha(p) for p in sorted((CODE_ROOT / "research/query_ir").glob("*.py"))}
    identity["dependencies"] = {p: R.sha(CODE_ROOT/p) for p in (
        "research/rpsb_train.py", "research/rpsb_detect_admission.py", "research/rpsb/preflight.py",
        "research/rpsb_v2/run.py", "research/rpsb_batch2_admission.py", "r38_data.py")}
    return identity


def as_fp32(out):
    return {k: v.float() if hasattr(v, "is_floating_point") and v.is_floating_point() else v for k, v in out.items()}


def train(a):
    started = time.monotonic()
    R.tx_only()
    guard = R.gpu_guard(a.root, a.release)
    torch, config = configure(a)
    from research.query_ir.model import training_loss
    import research.rpsb_train as T
    import research.rpsb_detect_admission as base
    a.out.mkdir(parents=True, exist_ok=a.resume)
    if (a.out / "complete.json").exists():
        raise RuntimeError("Completed output cannot be resumed or overwritten")
    model, criterion, cfg, ctx, identity = R.setup(a.root, a.out, config, "cuda")
    from engine.optim.ema import ModelEMA
    ds = R.dataset(a.root, ctx, "train")
    indices, plan, plan_hash = R.subset_indices(a.root, ds, config)
    identity.update(plan_sha256=plan_hash, train_images=len(indices), head_config=asdict(model.head.config))
    provenance(identity)
    if a.resume and json.loads((a.out / "identity.json").read_text()) != identity:
        raise RuntimeError("Existing run identity differs; preserved without overwrite")
    if not a.resume:
        R.write(a.out / "identity.json", identity)
    R.write(a.out / "admission_guard.json", guard)
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    ema = ModelEMA(model.head, decay=config["ema_decay"], warmups=config["ema_warmups"])
    if {id(p) for g in optimizer.param_groups for p in g["params"]} != {id(p) for p in model.parameters() if p.requires_grad}:
        raise RuntimeError("Only independently trainable head parameters may enter optimizer")
    mother_before = base.tensor_digest(model.mother)
    update = epoch = cursor = 0
    previous_seconds = 0.0
    if a.resume:
        state = torch.load(a.out / "last.pt", map_location="cpu", weights_only=False)
        if state["identity"] != identity:
            raise RuntimeError("Resume identity differs")
        model.head.load_state_dict(state["head"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        T.restore_rng(torch, state["rng"])
        update, epoch, cursor = state["updates"], state["epoch"], state["cursor"]
        previous_seconds = state["wall_seconds"]
    torch.cuda.reset_peak_memory_stats()
    model.train()
    amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16)

    def save(name):
        if base.tensor_digest(model.mother) != mother_before:
            raise RuntimeError("Frozen mother parameter or BN buffer changed")
        T.save_atomic(torch, dict(identity=identity, head=model.head.state_dict(), ema=ema.state_dict(),
                      optimizer=optimizer.state_dict(), updates=update, epoch=epoch, cursor=cursor,
                      rng=T.capture_rng(torch), wall_seconds=previous_seconds+time.monotonic()-started), a.out/name)

    order = []
    with (a.out / "updates.jsonl").open("a") as log:
        while update < config["updates"] and not STOP and previous_seconds+time.monotonic()-started < config["wall_seconds"]:
            t0 = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            lr = config["learning_rate"] * min(1.0, (update+1)/max(config["warmup"], 1))
            for group in optimizer.param_groups:
                group["lr"] = lr
            metrics, last_detail = {}, None
            for _ in range(config["accumulate"]):
                rgbs, irs, targets = [], [], []
                for _item in range(config.get("batch", 1)):
                    if not order:
                        order = list(indices)
                        random.Random(config["seed"]+epoch).shuffle(order)
                    flip = random.Random(config["seed"]+epoch*1000003+cursor).random() < .5
                    one_rgb, one_ir, one_target = R.tensor_item(ds, order[cursor], "cuda", flip=flip)
                    rgbs.append(one_rgb); irs.append(one_ir); targets.append(one_target)
                    cursor += 1
                    if cursor == len(order):
                        epoch, cursor, order = epoch+1, 0, []
                rgb, ir, target = torch.cat(rgbs), torch.cat(irs), targets
                with amp():
                    pred, detail, state = model(rgb, ir)
                loss, parts = training_loss(criterion, as_fp32(pred), detail, as_fp32(state["mother"]),
                                           target, aux_weight=config["aux_weight"])
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite loss")
                (loss/config["accumulate"]).backward()
                for key, value in parts.items():
                    metrics[key] = metrics.get(key, 0.0)+float(value.detach())/config["accumulate"]
                last_detail = {"null_mean": float(detail["null_probability"].detach().mean()),
                               "delta_rms": float(detail["delta_logits"].detach().float().square().mean().sqrt())}
                del loss, pred, detail, state, rgb, ir, target, rgbs, irs, targets
            norm = torch.nn.utils.clip_grad_norm_(model.head.parameters(), config["clip_norm"], error_if_nonfinite=True)
            if any(p.grad is not None for p in model.mother.parameters()):
                raise RuntimeError("Mother received gradients")
            optimizer.step()
            ema.update(model.head)
            update += 1
            torch.cuda.synchronize()
            if torch.cuda.max_memory_reserved()/2**30 > 6.5:
                raise RuntimeError("Reserved memory exceeds predeclared 6.5GiB screen")
            row = dict(update=update, epoch=epoch, cursor=cursor, lr=lr, grad_norm=float(norm),
                       seconds=time.monotonic()-t0, losses=metrics, **last_detail)
            log.write(json.dumps(row, allow_nan=False)+"\n")
            log.flush()
            if update % 10 == 0 or update == 1:
                R.status(a.out, "train", optimizer_steps=update, total_steps=config["updates"], **last_detail)
            if update % config["checkpoint_every"] == 0:
                save("last.pt")
    save("last.pt")
    finished = update == config["updates"]
    if finished:
        save("final.pt")
    receipt = dict(status="completed" if finished else "paused", exit_code=0 if finished else 75,
                   updates=update, ema_updates=ema.updates, mother_digest=mother_before,
                   mother_unchanged=True, primary_weights=config["primary_weights"],
                   peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                   peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                   wall_seconds=previous_seconds+time.monotonic()-started, identity=identity)
    if finished:
        receipt["final_sha256"] = R.sha(a.out / "final.pt")
    R.write(a.out / ("complete.json" if finished else "paused.json"), receipt)
    R.status(a.out, "complete" if finished else "paused", **receipt)
    model.close()
    return receipt["exit_code"]


def admit(a):
    started = time.monotonic()
    R.tx_only()
    if a.device == "cuda":
        R.gpu_guard(a.root, a.release)
    torch, config = configure(a)
    if a.device == "cpu" and __import__("os").environ.get("CUDA_VISIBLE_DEVICES") not in ("", "-1"):
        raise RuntimeError("CPU admission requires CUDA_VISIBLE_DEVICES empty")
    if a.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    import research.rpsb_train as T
    import research.rpsb_detect_admission as base
    from research.query_ir.model import training_loss
    a.out.mkdir(parents=True, exist_ok=False)
    model, criterion, cfg, ctx, identity = R.setup(a.root, a.out, config, a.device)
    from engine.optim.ema import ModelEMA
    ds = R.dataset(a.root, ctx, "train")
    ids, plan, plan_hash = R.subset_indices(a.root, ds, config)
    # The corners-specific GPU admission uses the actual batch2 contract, with
    # the largest-GT fit image to exercise FGL/geometry target allocation.
    admit_ids = [ids[0]]
    if a.device == "cuda" and config["head"]["corners"]:
        hardest = max(ids, key=lambda idx: len(ds.coco.getAnnIds(imgIds=[ds.ids[idx]])))
        admit_ids = [ids[0], hardest]
    items = [R.tensor_item(ds, idx, a.device) for idx in admit_ids]
    rgb = torch.cat([item[0] for item in items])
    ir = torch.cat([item[1] for item in items])
    targets = [item[2] for item in items]
    target = targets[0]
    before = base.tensor_digest(model.mother)
    model.train()
    assert not any(m.training for m in model.mother.modules())
    state = model.extract(rgb, ir)
    out, detail = model.fuse(state)
    assert torch.equal(out["pred_logits"], state["mother"]["pred_logits"])
    assert torch.equal(out["pred_boxes"], state["mother"]["pred_boxes"])
    # A separate ordinary mother call verifies that read-only hooks did not alter
    # selection, LQE, distribution decoding or final output order.
    with torch.no_grad():
        native = model.mother(rgb, ir)
    assert all(torch.equal(native[k], state["mother"][k]) for k in native)
    with torch.no_grad():
        sizes = torch.stack([t["orig_size"] for t in targets])
        a_post = cfg.postprocessor(out, sizes)
        b_post = cfg.postprocessor(native, sizes)
    assert all(torch.equal(x[k], y[k]) for x,y in zip(a_post,b_post) for k in ("labels", "boxes", "scores"))
    # Exercise the exact AMP training path as well as the FP32 export path.
    amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if a.device == "cuda" else nullcontext
    if a.device == "cuda":
        with amp():
            state = model.extract(rgb, ir)
            amp_zero, _ = model.fuse(state)
        assert torch.equal(amp_zero["pred_boxes"], state["mother"]["pred_boxes"]), "AMP zero-corner box parity"
        assert torch.equal(amp_zero["pred_logits"], state["mother"]["pred_logits"]), "AMP zero-corner logit parity"
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=1e-3)
    ema = ModelEMA(model.head, decay=.999, warmups=100)
    loss_values, gradients = [], []
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        with amp():
            out, detail = model.fuse(state)
        loss, pieces = training_loss(criterion, as_fp32(out), detail, as_fp32(state["mother"]), targets)
        assert torch.isfinite(loss)
        loss.backward()
        gradients.append({k: float(p.grad.norm()) for k, p in model.head.named_parameters() if p.grad is not None})
        assert model.head.aux_classifier.weight.grad.norm() > 0
        assert model.head.class_residual.weight.grad.norm() > 0
        if config["head"]["corners"]:
            assert model.head.corner_residual.weight.grad.norm() > 0
            assert torch.isfinite(out["pred_boxes"]).all()
        torch.nn.utils.clip_grad_norm_(model.head.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        ema.update(model.head)
        loss_values.append(float(loss.detach()))
    assert base.tensor_digest(model.mother) == before
    assert not any(p.grad is not None for p in model.mother.parameters())
    # Compare a restored independent head/optimizer/EMA with uninterrupted
    # continuation on exactly the same cached features and targets.
    from copy import deepcopy
    restored = deepcopy(model.head)
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
    restored_ema = ModelEMA(restored, decay=.999, warmups=100)
    path = a.out / "resume-check.pt"
    T.save_atomic(torch, dict(head=model.head.state_dict(), optimizer=optimizer.state_dict(), ema=ema.state_dict()), path)
    saved = torch.load(path, map_location=a.device, weights_only=False)
    restored.load_state_dict(saved["head"])
    restored_optimizer.load_state_dict(saved["optimizer"])
    restored_ema.load_state_dict(saved["ema"])
    assert base.tensor_digest(model.head) == base.tensor_digest(restored)
    assert base.tensor_digest(ema.module) == base.tensor_digest(restored_ema.module)
    # CUDA grid_sample backward uses atomic accumulation; record both the exact
    # restore and the measured next-update drift for the admitted batch size.
    continuation_losses, continuation_grads = [], []
    for head, opt, moving in ((model.head, optimizer, ema), (restored, restored_optimizer, restored_ema)):
        opt.zero_grad(set_to_none=True)
        with amp():
            prediction, details = model.fuse(state, head=head)
        continuation, _ = training_loss(criterion, as_fp32(prediction), details, as_fp32(state["mother"]), targets)
        continuation.backward()
        continuation_losses.append(float(continuation.detach()))
        continuation_grads.append({k: p.grad.detach().clone() for k,p in head.named_parameters() if p.grad is not None})
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        moving.update(head)
    parameter_diffs = {k: float((v-restored.state_dict()[k]).abs().max()) for k,v in model.head.state_dict().items()}
    ema_diffs = {k: float((v-restored_ema.module.state_dict()[k]).abs().max()) for k,v in ema.module.state_dict().items()}
    grad_diffs = {k: float((v-continuation_grads[1][k]).abs().max()) for k,v in continuation_grads[0].items()}
    resume_diagnostic = {"restored_head_ema_exact_before_update": True, "losses": continuation_losses,
                         "parameter_max_abs": parameter_diffs, "ema_max_abs": ema_diffs,
                         "gradient_max_abs": grad_diffs, "absolute_update_tolerance": 1e-7,
                         "note": "CUDA grid_sample backward is not guaranteed bitwise deterministic"}
    R.write(a.out / "resume_differences.json", resume_diagnostic)
    resume_exact = max(parameter_diffs.values()) == 0 and max(ema_diffs.values()) == 0
    assert continuation_losses[0] == continuation_losses[1]
    # Isolate serialization/optimizer correctness from nondeterministic backward:
    # restore again and replay the exact pre-clip gradient from the uninterrupted arm.
    saved_replay = torch.load(path, map_location=a.device, weights_only=False)
    restored.load_state_dict(saved_replay["head"])
    restored_optimizer.load_state_dict(saved_replay["optimizer"])
    restored_ema.load_state_dict(saved_replay["ema"])
    restored_optimizer.zero_grad(set_to_none=True)
    for key, parameter in restored.named_parameters():
        parameter.grad = continuation_grads[0].get(key)
        if parameter.grad is not None:
            parameter.grad = parameter.grad.clone()
    torch.nn.utils.clip_grad_norm_(restored.parameters(), 1., error_if_nonfinite=True)
    restored_optimizer.step()
    restored_ema.update(restored)
    assert base.tensor_digest(model.head) == base.tensor_digest(restored)
    assert base.tensor_digest(ema.module) == base.tensor_digest(restored_ema.module)
    resume_diagnostic["same_gradient_optimizer_ema_replay_exact"] = True
    resume_diagnostic.pop("absolute_update_tolerance", None)
    R.write(a.out / "resume_differences.json", resume_diagnostic)
    assert ema.updates == restored_ema.updates == 3
    with torch.no_grad():
        off, detail_off, _ = model(rgb, ir, mode="off")
    assert detail_off is None
    assert all(torch.equal(off[k], native[k]) for k in native)
    # Verify coordinates after a nonzero corner update against the postprocessor
    # contract, using native query/class IDs rather than exported top300 row IDs.
    with torch.no_grad():
        trained, _, _ = model(rgb, ir)
        converted = cfg.postprocessor(trained, sizes)
        scores, selected = trained["pred_logits"].sigmoid().flatten(1).topk(300, dim=1)
        for item, result in enumerate(converted):
            boxes = trained["pred_boxes"][item][selected[item] // 12]
            xyxy = torch.cat((boxes[:,:2]-boxes[:,2:]/2, boxes[:,:2]+boxes[:,2:]/2), -1)
            scale = sizes[item].repeat(2)
            assert torch.allclose(result["boxes"], xyxy * scale, atol=1e-4, rtol=1e-6)
            assert torch.equal(result["labels"], selected[item] % 12)
            assert torch.equal(result["scores"], scores[item])
    if a.device == "cpu":
        from research.query_ir.tests import run_tests
        tests = run_tests()
    else:
        tests = {"cpu_unit_tests": "reused admission-03/cpu-final; not repeated", "amp_zero_residual_exact": True}
    report = dict(status="passed", exit_code=0, scope=f"{a.device} native 1024, batch {len(targets)}, two updates plus resumed third-step equivalence",
                  batch=len(targets), maximum_gt_in_admission=max(len(t["labels"]) for t in targets),
                  final_box_coordinate_contract=True, corner_gradient_nonzero=bool(config["head"]["corners"]),
                  inference_parity_exact=True, mother_unchanged=True, head_ema_updates=ema.updates,
                  resumed_next_update_exact=resume_exact, same_gradient_resume_exact=True, resume_diagnostic=resume_diagnostic,
                  native_postprocessor_parity_exact=True, off_after_training_exact=True,
                  shape_logits=list(native["pred_logits"].shape), shape_boxes=list(native["pred_boxes"].shape),
                  losses=loss_values, gradients=gradients, unit_tests=tests, plan_sha256=plan_hash,
                  identity=provenance(identity), seconds=time.monotonic()-started,
                  cuda_initialized=torch.cuda.is_initialized())
    if a.device == "cuda":
        report.update(peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                      peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    else:
        assert not torch.cuda.is_initialized()
    R.write(a.out / "receipt.json", report)
    R.status(a.out, "admitted", **report)
    model.close()
    return 0


def export(a):
    started = time.monotonic()
    R.tx_only()
    R.gpu_guard(a.root, a.release)
    torch, config = configure(a)
    from r7_rtdetr import candidate_box
    saved = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    config = saved["identity"]["config"]
    a.out.mkdir(parents=True, exist_ok=False)
    model, criterion, cfg, ctx, identity = R.setup(a.root, a.out, config, "cuda")
    if identity["mother_sha256"] != saved["identity"]["mother_sha256"]:
        raise RuntimeError("Export mother differs from train")
    model.head.load_state_dict(saved["head"] if a.weights == "raw" else saved["ema"]["module"])
    model.eval()
    ds = R.dataset(a.root, ctx, a.export_split)
    if a.export_split == "train-valid":
        valid_cfg = dict(config, split="valid")
        ids, plan, _ = R.subset_indices(a.root, ds, valid_cfg)
        scenes = {r["stem"]: r["group"] for r in plan["records"]}
    else:
        ids = list(range(len(ds)))
        spec = json.loads((a.root / "mmd_r38_r39_v16.json").read_text())
        folds_path = a.root / spec["folds"]["path"]
        if R.sha(folds_path) != spec["folds"]["sha256"]:
            raise RuntimeError("H600 scene fold manifest differs")
        folds = json.loads(folds_path.read_text())["folds"]
        scenes = {r["stem"]: r["scene"] for fold in folds for r in fold}
    names = {i: Path(ds.coco.loadImgs(ds.ids[i])[0]["file_name"]).stem for i in ids}
    donors = {i: next(j for j in ids if scenes[names[j]] != scenes[names[i]]) for i in ids}
    selected = ids[:a.limit] if a.limit else ids
    modes = list(model.MODES)
    banks = {m: {} for m in modes}
    if config["head"]["corners"]:
        banks.update({f"{family}/{m}": {} for family in ("score_only", "box_only") for m in modes})
    edge_rows = []
    post = cfg.postprocessor
    if post.num_classes != 12 or post.num_top_queries != 300 or post.deploy_mode or not post.use_focal_loss:
        raise RuntimeError("Postprocessor contract differs")
    with torch.no_grad():
        for n, i in enumerate(selected):
            rgb, ir, target = R.tensor_item(ds, i, "cuda")
            drgb, dir_, _ = R.tensor_item(ds, donors[i], "cuda")
            donor = dir_ if config["source"] == "ir" else drgb
            w, h = [int(x) for x in target["orig_size"].tolist()]
            for mode in modes:
                out, detail, state = model(rgb, ir, mode, donor=donor)
                if not all(torch.isfinite(out[k]).all() for k in ("pred_logits", "pred_boxes")):
                    raise RuntimeError("Nonfinite candidate output")
                variants = {mode: out}
                if config["head"]["corners"]:
                    variants.update({f"score_only/{mode}": {"pred_logits": out["pred_logits"], "pred_boxes": state["mother"]["pred_boxes"]},
                                     f"box_only/{mode}": {"pred_logits": state["mother"]["pred_logits"], "pred_boxes": out["pred_boxes"]}})
                    matching = criterion.matcher(as_fp32(state["mother"]), [target], epoch=criterion.matcher.matcher_change_epoch)
                    if isinstance(matching, dict):
                        matching = matching["indices"]
                    qi, gi = matching[0]
                    def edges(boxes):
                        return torch.cat((boxes[...,:2]-boxes[...,2:]/2, boxes[...,:2]+boxes[...,2:]/2), -1)
                    ref_edges = edges(state["mother"]["pred_boxes"][0][qi].float())
                    final_edges = edges(out["pred_boxes"][0][qi].float())
                    truth_edges = edges(target["boxes"][gi].float())
                    edge_rows.append({"stem": names[i], "mode": mode, "scene": scenes[names[i]],
                                      "query_ids": qi.tolist(), "gt_ids": gi.tolist(),
                                      "mother_error_px1024": ((ref_edges-truth_edges)*1024).tolist(),
                                      "final_error_px1024": ((final_edges-truth_edges)*1024).tolist(),
                                      "delta_edges_px1024": ((final_edges-ref_edges)*1024).tolist()})
                for bank_name, prediction in variants.items():
                    pred = post(prediction, target["orig_size"][None])[0]
                    rows = []
                    for box, label, score in zip(pred["boxes"].tolist(), pred["labels"].tolist(), pred["scores"].tolist()):
                        x1,y1,x2,y2 = box
                        row = candidate_box(label, (x1/w,y1/h,x2/w,y2/h), score)
                        if row is not None:
                            rows.append([row.category,*row.xywh,row.confidence])
                    banks[bank_name][names[i]] = rows
            R.status(a.out, "export", images_done=n+1, total_images=len(selected))
            if time.monotonic()-started > config["wall_seconds"]:
                raise TimeoutError("Export exceeded stage budget; partial banks are not accepted")
    for mode, bank in banks.items():
        path = a.out / mode / "candidates.json.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path,"wt") as f:
            json.dump(bank,f,allow_nan=False)
        R.write(path.parent / "report.json", dict(split=a.export_split, images=len(bank), mode=mode.split("/")[-1], decomposition=mode.split("/")[0] if "/" in mode else "full", weights=a.weights,
                checkpoint_sha256=R.sha(a.checkpoint), candidate_sha256=R.sha(path),
                contract="FP32, square1024, original 300 queries x 12 classes, native top300, threshold0, no NMS",
                donor_stems={names[i]: names[donors[i]] for i in selected}, mother_sha256=identity["mother_sha256"]))
    if edge_rows:
        with gzip.open(a.out / "matched_edges.json.gz", "wt") as stream:
            json.dump({"contract": "Mother Hungarian matches fixed per image; l,t,r,b normalized errors times1024; GT in RGB coordinates", "rows": edge_rows}, stream)
    R.status(a.out, "complete", status="completed", exit_code=0, images=len(selected), seconds=time.monotonic()-started)
    model.close()
    return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("admit", "train", "export", "status"))
    p.add_argument("--root", type=Path, default=Path("/home/luqie/projects/mmd"))
    p.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    p.add_argument("--out", type=Path)
    p.add_argument("--source", choices=("ir", "rgb"))
    p.add_argument("--corners", action="store_true")
    p.add_argument("--updates", type=int)
    p.add_argument("--split", choices=("fit", "valid", "all"))
    p.add_argument("--wall-seconds", type=int)
    p.add_argument("--batch", type=int, help="images per forward; effective batch = batch x accumulate")
    p.add_argument("--accumulate", type=int)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--release", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--weights", choices=("raw", "ema"), default="raw")
    p.add_argument("--export-split", choices=("train-valid", "h600"), default="train-valid")
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    R.tx_only()
    if a.command == "status":
        print(json.dumps(R.p1_snapshot(a.root), indent=2))
        return 0
    if a.out is None:
        p.error("--out is required")
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)
    return globals()[a.command](a)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise
