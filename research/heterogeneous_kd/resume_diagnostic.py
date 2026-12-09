#!/usr/bin/env python3
"""Same-checkpoint, same-batch numerical diagnosis for native KD resume."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys
import time

import numpy as np

import native_admission as na


def exact_tree(a, b, torch):
    if torch.is_tensor(a) and torch.is_tensor(b):
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        aa = a.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        bb = b.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        return torch.equal(aa, bb)
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return a.dtype == b.dtype and np.array_equal(a, b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(exact_tree(a[k], b[k], torch) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, type(a)) and len(a) == len(b):
        return all(exact_tree(x, y, torch) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def flatten_tensors(x, path="root"):
    import torch
    if torch.is_tensor(x):
        yield path, x
    elif isinstance(x, dict):
        for key in sorted(x, key=lambda k: repr(k)):
            yield from flatten_tensors(x[key], f"{path}.{key!r}")
    elif isinstance(x, (list, tuple)):
        for i, value in enumerate(x):
            yield from flatten_tensors(value, f"{path}[{i}]")


def numerical_diff(a, b, *, limit=12):
    import torch
    aa = dict(flatten_tensors(a))
    bb = dict(flatten_tensors(b))
    missing = sorted(set(aa) ^ set(bb))
    count = 0
    changed = 0
    finite_elems = 0
    nonfinite_a = 0
    nonfinite_b = 0
    nonfinite_pattern_mismatch = 0
    sum_sq = 0.0
    base_sq = 0.0
    max_abs = 0.0
    worst = []
    exact = not missing
    for path in sorted(set(aa) & set(bb)):
        x, y = aa[path].detach().cpu(), bb[path].detach().cpu()
        count += 1
        if x.shape != y.shape or x.dtype != y.dtype:
            exact = False
            changed += 1
            worst.append({"path": path, "shape_a": list(x.shape), "shape_b": list(y.shape),
                          "dtype_a": str(x.dtype), "dtype_b": str(y.dtype)})
            continue
        same = exact_tree(x, y, torch)
        exact &= bool(same)
        if x.is_floating_point():
            xf, yf = x.float(), y.float()
            finite_x, finite_y = torch.isfinite(xf), torch.isfinite(yf)
            nonfinite_a += int((~finite_x).sum())
            nonfinite_b += int((~finite_y).sum())
            category_equal = (torch.equal(torch.isnan(xf), torch.isnan(yf)) and
                              torch.equal(torch.isposinf(xf), torch.isposinf(yf)) and
                              torch.equal(torch.isneginf(xf), torch.isneginf(yf)))
            if not category_equal:
                nonfinite_pattern_mismatch += 1
            finite_both = finite_x & finite_y
            delta = xf[finite_both] - yf[finite_both]
            n = int(finite_both.sum())
            sq = float(delta.double().square().sum()) if n else 0.0
            base_values = xf[finite_both]
            base = float(base_values.double().square().sum()) if n else 0.0
            local_max = float(delta.abs().max()) if n else 0.0
            local_rms = (sq / max(n, 1)) ** 0.5
            local_base_rms = (base / max(n, 1)) ** 0.5
            local_rel = local_rms / max(local_base_rms, 1e-30)
            finite_elems += n
            sum_sq += sq
            base_sq += base
            max_abs = max(max_abs, local_max)
            if not same:
                changed += 1
                worst.append({"path": path, "max_abs_finite": local_max, "rms_finite": local_rms,
                              "relative_rms_finite": local_rel, "finite_elements": n,
                              "nonfinite_categories_equal": category_equal,
                              "finite_bytes_exact": torch.equal(
                                  x[finite_both].contiguous().reshape(-1).view(torch.uint8),
                                  y[finite_both].contiguous().reshape(-1).view(torch.uint8))})
        else:
            if not same:
                changed += 1
                worst.append({"path": path, "nonfloating_bytes_differ": True})
    worst.sort(key=lambda z: (z.get("max_abs_finite", 0.0), z.get("relative_rms_finite", 0.0)), reverse=True)
    rms = (sum_sq / max(finite_elems, 1)) ** 0.5
    base_rms = (base_sq / max(finite_elems, 1)) ** 0.5
    return {"exact_bytes": bool(exact), "tensor_count": count, "changed_tensor_count": changed,
            "missing_paths": missing[:limit], "finite_elements_compared": finite_elems,
            "nonfinite_element_count_a": nonfinite_a, "nonfinite_element_count_b": nonfinite_b,
            "nonfinite_category_mismatch_tensor_count": nonfinite_pattern_mismatch,
            "max_abs_finite": max_abs, "rms_finite": rms,
            "relative_rms_finite": rms / max(base_rms, 1e-30),
            "largest_differences": worst[:limit]}


def scalar_loss_diff(a, b):
    keys = sorted(set(a) | set(b))
    rows = {}
    for key in keys:
        if key not in a or key not in b:
            rows[key] = {"missing": "replay_a" if key not in a else "replay_b"}
            continue
        x, y = float(a[key]), float(b[key])
        rows[key] = {"a": x, "b": y, "abs_diff": abs(x-y),
                     "relative_diff": abs(x-y)/max(abs(x), 1e-30), "exact": x == y}
    return rows


def restore_states(model, ema, optimizer, saved, torch, np):
    model.load_state_dict(saved["model"], strict=True)
    ema.load_state_dict(saved["ema"], strict=True)
    ema.updates = int(saved["ema_updates"])
    optimizer.load_state_dict(saved["optimizer"])
    na.restore_rng(saved["rng"], torch, np)
    restored = {"model": model.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict()}
    expected = {"model": saved["model"], "ema": saved["ema"], "optimizer": saved["optimizer"]}
    result = {key: {"exact": exact_tree(restored[key], expected[key], torch),
                    "loaded_sha256": na.object_digest(restored[key], torch),
                    "checkpoint_sha256": na.object_digest(expected[key], torch)} for key in restored}
    result["ema_updates_exact"] = int(ema.updates) == int(saved["ema_updates"])
    rng_after = na.capture_rng(torch, np)
    result["rng_exact"] = exact_tree(rng_after, saved["rng"], torch)
    result["rng_components_exact"] = {k: exact_tree(rng_after[k], saved["rng"][k], torch)
                                       for k in saved["rng"]}
    return result


def snapshot_replay(model, ema, optimizer, output_capture, report, torch):
    grads = {name: p.grad.detach().cpu().clone() for name, p in model.named_parameters()
             if p.requires_grad and p.grad is not None}
    return {"report": report, "outputs": output_capture["outputs"], "grads": grads,
            "model": na.clone_to_cpu(model.state_dict(), torch),
            "ema": na.clone_to_cpu(ema.state_dict(), torch),
            "optimizer": na.clone_to_cpu(optimizer.state_dict(), torch),
            "ema_updates": int(ema.updates)}


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    for name in ("run", "checkpoint", "lt_cache", "c4_cache", "canonical_view", "prior_receipt", "response"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    for name in ("lt_sha", "c4_sha", "canonical_sha"):
        ap.add_argument("--" + name.replace("_", "-"), required=True)
    ap.add_argument("--max-gpu-seconds", type=float, default=20)
    args = ap.parse_args()
    if args.run.exists():
        raise FileExistsError(args.run)
    if args.max_gpu_seconds <= 0 or args.max_gpu_seconds > 20:
        raise ValueError("Resume diagnostic GPU cap must be in (0, 20] seconds")
    args.run.mkdir(parents=True)
    started = time.monotonic()
    torch = __import__("torch")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    free, total = torch.cuda.mem_get_info()
    if free < 6 * 1024**3:
        raise RuntimeError(f"GPU free memory below 6GiB: {free/2**20:.1f}MiB")
    na.memory_preflight()
    np.random.seed(na.SEED)
    random.seed(na.SEED)
    torch.manual_seed(na.SEED)
    torch.cuda.manual_seed_all(na.SEED)

    spec = importlib.util.spec_from_file_location("_mmd_native_kd_response", args.response.resolve(strict=True))
    response = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = response
    spec.loader.exec_module(response)
    na.RESP = response

    T, base, cfg, dataset, ctx = na.build_train_data(args.run / "data_setup")
    input_data = json.loads(na.TRAIN_JSON.read_text())
    names = [x["file_name"] for x in input_data["images"][:2]]
    if names != ["shuming_1344_00000167.png", "003299.png"]:
        raise RuntimeError(f"Fixed diagnostic image identities changed: {names}")
    if na.sha(args.canonical_view) != args.canonical_sha:
        raise RuntimeError("Canonical view file SHA mismatch")
    with args.canonical_view.open("rb") as f:
        canonical = np.load(f, allow_pickle=False)
    lt, _ = na.load_shared_teacher_cache(args.lt_cache, names, args.lt_sha, canonical)
    c4, _ = na.load_shared_teacher_cache(args.c4_cache, names, args.c4_sha, canonical)
    batches, teacher_targets = [], []
    from _mmd_native_kd_response import build_targets, cxcywh_to_xyxy
    for i, name in enumerate(names):
        image, target = na.image_and_target(dataset, name, canonical[i], torch)
        gt_boxes = cxcywh_to_xyxy(target["boxes"].float().cpu())
        gt_labels = target["labels"].long().cpu()
        teachers = []
        for family, rows in (("LT-DETR", lt), ("C4-DEIM-D-FINE", c4)):
            probs = torch.from_numpy(rows["class_probabilities"][i]).float()
            boxes = cxcywh_to_xyxy(torch.from_numpy(rows["boxes_cxcywh"][i]).float()).clamp(0, 1)
            good = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            teachers.append({"family": family, "boxes": boxes[good], "labels": probs[good].argmax(-1),
                             "scores": probs[good].max(-1).values, "class_probs": probs[good],
                             "instance_ids": torch.arange(300)[good].tolist()})
        teacher_targets.append(build_targets(gt_boxes, gt_labels, teachers))
        batches.append((image, target))

    if torch.cuda.is_initialized() is False:
        raise RuntimeError("Expected CUDA initialized after device selection")
    model, detector, bridge, trunk = T.make_model(torch, na.ROOT, cfg, "rgb", torch.device("cuda"))
    if bridge is not None:
        raise RuntimeError("Expected RGB-only Final60 student")
    mother = torch.load(na.FINAL60, map_location="cpu", weights_only=False)
    if mother.get("ema", {}).get("updates") != 42000 or na.sha(na.FINAL60) != na.FINAL60_SHA:
        raise RuntimeError("Final60 mother identity/update count mismatch")
    model.load_state_dict(mother["ema"]["module"], strict=True)
    T.rebind_trunk(model)
    del mother
    for p in model.detector.backbone.dinov3.parameters():
        p.requires_grad_(False)
    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()
    model.detector.backbone.dinov3.eval()
    from engine.optim.ema import ModelEMA
    ema = ModelEMA(model, decay=.999, warmups=200)
    ema.module.load_state_dict(model.state_dict(), strict=True)
    ema.updates = 0
    optimizer, _ = na.make_optimizer(model, torch)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if saved.get("logical_cursor") != 1 or saved.get("identity", {}).get("mother_sha256") != na.FINAL60_SHA:
        raise RuntimeError("Saved step-1 checkpoint identity/cursor mismatch")

    restore_report = restore_states(model, ema, optimizer, saved, torch, np)
    save_json(args.run / "step1_restore_exact.json", restore_report)
    prior = json.loads(args.prior_receipt.read_text())
    prior_kd = next(a for a in prior["arms"] if a["arm"] == "kd")["updates"][1]

    replays = []
    replay_wall = []
    gpu_seconds = 0.0
    for replay_index in (1, 2):
        # Construct any criterion-side objects before restoring the saved RNG.
        criterion = deepcopy(cfg.criterion).to(torch.device("cuda")).train()
        # AdamW's CPU scalar `step` can remain aliased to the loaded state dict.
        # Re-read the immutable checkpoint for every replay and record whether
        # optimizer.load_state_dict/step mutates this in-memory copy.
        replay_saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        replay_saved_optimizer_sha_before = na.object_digest(replay_saved["optimizer"], torch)
        checkpoint_file_sha_before = na.sha(args.checkpoint)
        restore_report_i = restore_states(model, ema, optimizer, replay_saved, torch, np)
        if not all(restore_report_i[k]["exact"] for k in ("model", "ema", "optimizer")):
            raise RuntimeError(f"Step-1 model/EMA/optimizer load not exact before replay {replay_index}")
        if not restore_report_i["rng_exact"] or not restore_report_i["ema_updates_exact"]:
            raise RuntimeError(f"Step-1 RNG/EMA cursor load not exact before replay {replay_index}")
        output_capture = {}
        def capture_output(module, inputs, output):
            output_capture["outputs"] = na.clone_to_cpu(output, torch)
        hook = model.register_forward_hook(capture_output)
        try:
            t0 = time.monotonic()
            report = na.train_update(model, criterion, optimizer, ema, batches, teacher_targets,
                                     with_kd=True, step=1, torch=torch)
            gpu_seconds += report["seconds_forward_loss_backward_step_sync"]
            replay_wall.append(time.monotonic() - t0)
        finally:
            hook.remove()
        if gpu_seconds > args.max_gpu_seconds:
            raise TimeoutError(f"Same-batch replay used {gpu_seconds:.3f}s > cap {args.max_gpu_seconds}s")
        if "outputs" not in output_capture:
            raise RuntimeError("Model output hook did not capture the replay output")
        replays.append(snapshot_replay(model, ema, optimizer, output_capture, report, torch))
        replay_saved_optimizer_sha_after = na.object_digest(replay_saved["optimizer"], torch)
        checkpoint_file_sha_after = na.sha(args.checkpoint)
        replays[-1]["loaded_checkpoint_optimizer_state"] = {
            "before_sha256": replay_saved_optimizer_sha_before,
            "after_sha256": replay_saved_optimizer_sha_after,
            "object_unchanged": replay_saved_optimizer_sha_before == replay_saved_optimizer_sha_after,
            "disk_checkpoint_sha256_before": checkpoint_file_sha_before,
            "disk_checkpoint_sha256_after": checkpoint_file_sha_after,
            "disk_checkpoint_unchanged": checkpoint_file_sha_before == checkpoint_file_sha_after}
        stage = {"stage": f"replay_{replay_index}_complete", "gpu_seconds": gpu_seconds,
                 "wall_seconds": time.monotonic() - started,
                 "losses": report["losses"], "kd_loss_sum": report["kd_loss_sum"],
                 "kd_parameter_gradient_norm": report["kd_parameter_gradient_norm"],
                 "step1_restore_exact": restore_report_i,
                 "loaded_checkpoint_optimizer_state": replays[-1]["loaded_checkpoint_optimizer_state"]}
        save_json(args.run / "progress_latest.json", stage)
        del criterion, replay_saved
        torch.cuda.synchronize()

    a, b = replays
    output_diff = numerical_diff(a["outputs"], b["outputs"])
    grad_diff = numerical_diff(a["grads"], b["grads"])
    model_diff = numerical_diff(a["model"], b["model"])
    ema_diff = numerical_diff(a["ema"], b["ema"])
    optimizer_diff = numerical_diff(a["optimizer"], b["optimizer"])
    prior_loss_diff = scalar_loss_diff(prior_kd["losses"], a["report"]["losses"])
    report = {"schema": "mmd-kd-resume-numerical-diagnostic-v1",
              "status": "diagnostic_complete", "admission_passed": False,
              "scope": "reuse native-admission-07 step1 checkpoint, exact same two Train1400 views and same KD step2; no ordinary arm, teacher inference, parity rerun, new image, or efficacy test",
              "host": __import__("socket").gethostname(), "torch": torch.__version__,
              "device": {"name": torch.cuda.get_device_name(0), "free_before_mib": free/2**20,
                         "total_mib": total/2**20},
              "source":{"native_admission_sha256":na.sha(Path(na.__file__)),
                        "response_sha256":na.sha(args.response),
                        "diagnostic_sha256":na.sha(Path(__file__))},
              "checkpoint":{"path":str(args.checkpoint),"sha256":na.sha(args.checkpoint),
                            "prior_receipt_sha256":na.sha(args.prior_receipt),
                            "images":names,"train_manifest_sha256":na.TRAIN_JSON_SHA},
              "step1_restore_exact":restore_report,
              "replay1_vs_replay2":{"outputs":output_diff,"gradients_after_clip":grad_diff,
                                     "model_after_update":model_diff,"ema_after_update":ema_diff,
                                     "optimizer_after_update":optimizer_diff,
                                     "loaded_checkpoint_optimizer_states":[r["loaded_checkpoint_optimizer_state"] for r in replays],
                                     "ema_updates_equal":a["ema_updates"]==b["ema_updates"],
                                     "losses":scalar_loss_diff(a["report"]["losses"],b["report"]["losses"])},
              "replay1_vs_attempt07_uninterrupted_step2":{"losses":prior_loss_diff},
              "replay_summaries":[{"index":i+1,"losses":r["report"]["losses"],
                                    "kd_loss_sum":r["report"]["kd_loss_sum"],
                                    "native_kd_parameter_gradient_dot":r["report"]["native_kd_parameter_gradient_dot"],
                                    "native_kd_parameter_gradient_cosine":r["report"]["native_kd_parameter_gradient_cosine"],
                                    "parameter_delta":r["report"]["parameter_delta"],
                                    "ema_updates":r["ema_updates"]} for i,r in enumerate(replays)],
              "gpu_tracked_seconds":gpu_seconds,"replay_wall_seconds":replay_wall,
              "total_wall_seconds":time.monotonic()-started,
              "max_process_rss_platform_units":na.proc_memory()["max_rss_platform_units"],
              "interpretation":"Numerical mismatch magnitude is reported for diagnosis only. No resume tolerance or admission criterion was relaxed.",
              "formal_training_authorized":False,"test_or_h600_reads":False}
    save_json(args.run / "diagnostic_receipt.json", report)
    save_json(args.run / "progress_latest.json", {"stage":"diagnostic_complete",
        "status":report["status"],"admission_passed":False,
        "gpu_tracked_seconds":gpu_seconds,"total_wall_seconds":report["total_wall_seconds"],
        "restore_exact":restore_report,
        "replay1_vs_replay2_exact_bytes":{"outputs":output_diff["exact_bytes"],"gradients":grad_diff["exact_bytes"],
                                          "model":model_diff["exact_bytes"],"ema":ema_diff["exact_bytes"],
                                          "optimizer":optimizer_diff["exact_bytes"]}})
    print(json.dumps({"status":report["status"],"run":str(args.run),
                      "gpu_seconds":gpu_seconds,"wall_seconds":report["total_wall_seconds"]}))


if __name__ == "__main__":
    main()
