#!/usr/bin/env python3
"""Single real DEIMv2 path for ordinary continuation, KD, bounded admission and resume.

The data view is deterministic square1024 RGB. The actual optimizer step is
``native_admission.train_update`` and is shared by admission and training.
Only complete epochs are resumable. A bounded run with ``--max-batches-per-epoch``
is a distinct engineering configuration and can never be reported as formal
admission or efficacy evidence.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import resource
import socket
import subprocess
import sys
import time
import traceback
from typing import Any

CODE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GPU_LOCK = Path("/home/luqie/projects/mmd/runs/ops/mmd-next-stage-20261209.gpu.lock")
CLASSES = ["person", "boat", "animal", "seat", "sign", "bicycle", "car",
           "ball", "light", "garbage can", "uav", "tricycle"]
STUDENT_SHA = "20c9039fcb23301f96a09cf732021dc6320163c7b8f7eaf26fae11874b4077e1"
WARMUP_UPDATES = 100
BASE_LR = 1e-5
SCHEMA = "mmd-heterogeneous-kd-formal-train-v1"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def bn_drift(torch, initial: dict, current: dict) -> dict:
    """Diagnostic only: per-key mismatch count, max abs error and float32 ULP distance."""
    if set(initial) != set(current):
        return {"failing_keys": -1, "max_abs": None, "max_ulp": None,
                "key_set_difference": sorted(set(initial) ^ set(current))}

    def ordered(x):
        i = x.contiguous().view(torch.int32).long()
        return torch.where(i >= 0, i, -(i & 0x7FFFFFFF))
    keys = {}
    for name, ref in initial.items():
        cur = current[name]
        if torch.equal(ref, cur):
            continue
        entry = {"dtype": str(ref.dtype), "numel": ref.numel(),
                 "unequal": int((ref != cur).sum())}
        if ref.dtype == torch.float32:
            entry["max_abs"] = float((cur.double() - ref.double()).abs().max())
            entry["max_ulp"] = int((ordered(cur) - ordered(ref)).abs().max())
        else:
            entry["max_abs"] = float((cur.double() - ref.double()).abs().max())
            entry["max_ulp"] = None
        keys[name] = entry
    return {"failing_keys": len(keys), "total_keys": len(initial),
            "max_abs": max((e["max_abs"] for e in keys.values()), default=0.0),
            "max_ulp": max((e["max_ulp"] or 0 for e in keys.values()), default=0), "keys": keys}


BN_KEY_PARTS = ("running_mean", "running_var", "num_batches_tracked")


def bn_state(module) -> dict:
    """Live BN buffer tensors (same key filter as native_admission.snapshot_bn, no copy, no device move)."""
    return {n: v for n, v in module.state_dict().items() if any(x in n for x in BN_KEY_PARTS)}


def bn_exact(torch, left: dict, right: dict) -> bool:
    return set(left) == set(right) and all(torch.equal(left[k].cpu(), right[k].cpu()) for k in left)


def ema_bn_reference_update(torch, reference: dict, student: dict, decay: float) -> None:
    """Replay of upstream ``ModelEMA.update`` restricted to the BN buffers.

    Mirrors engine/optim/ema.py: ``v *= d; v += (1 - d) * msd[k].detach()`` for floating
    point entries only, in place, on the EMA tensors' own dtype/device. ``decay`` must be
    ``ema.decay_fn(ema.updates)`` evaluated after the native update incremented the counter.
    """
    with torch.no_grad():
        for key, value in reference.items():
            if value.dtype.is_floating_point:
                value *= decay
                value += (1 - decay) * student[key].detach()


def verify_ema_bn_resume(torch, saved_initial: dict, saved_reference: dict, saved_reference_updates,
                         ema_updates: int, student_bn: dict, ema_bn: dict) -> None:
    """Exact restored-state checks; the reference is never re-derived from the initial BN."""
    if not isinstance(saved_initial, dict) or not isinstance(saved_reference, dict):
        raise ValueError("Resume lacks the frozen initial BN state or the EMA BN reference")
    if not (set(saved_initial) == set(saved_reference) == set(student_bn) == set(ema_bn)):
        raise ValueError("Resume BN key sets differ between saved initial/reference and restored student/EMA")
    if saved_reference_updates != ema_updates:
        raise ValueError("EMA BN reference update count differs from the restored EMA update count")
    if not bn_exact(torch, saved_initial, student_bn):
        raise ValueError("Restored student BN differs from the frozen initial BN")
    if not bn_exact(torch, saved_reference, ema_bn):
        raise ValueError("Restored EMA BN differs from the saved EMA BN reference")
    for key, value in saved_reference.items():
        if not value.dtype.is_floating_point and not torch.equal(value.cpu(), saved_initial[key].cpu()):
            raise ValueError("Saved EMA BN reference changed a non-floating BN entry")


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def atomic_torch_save(torch, payload, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    return sha(path)


@contextmanager
def gpu_lease(path: Path, device: str):
    if device != "cuda":
        yield None
        return
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = path.open("a+")
    try:
        try:
            fcntl.flock(fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"shared GPU lock is busy: {path}") from exc
        fd.seek(0)
        fd.truncate()
        fd.write(json.dumps({"pid": os.getpid(), "host": socket.gethostname(), "started": time.time()}) + "\n")
        fd.flush()
        yield fd
    finally:
        try:
            fd.seek(0)
            fd.truncate()
            fd.flush()
        finally:
            fcntl.flock(fd.fileno(), fcntl.LOCK_UN)
            fd.close()


def resource_preflight(torch, device: str) -> dict:
    report: dict[str, Any] = {
        "device": device,
        "max_rss_platform_units": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    if device == "cpu":
        if torch.cuda.is_initialized():
            raise RuntimeError("CPU path initialized CUDA")
        return report
    if sys.platform != "linux" or socket.gethostname() != "luqie-TX-linux":
        raise RuntimeError("CUDA training is restricted to the verified Tianxuan Linux host")
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(("MemAvailable:", "SwapFree:")):
            key, value, *_ = line.split()
            mem[key.rstrip(":")] = int(value)
    psi = Path("/proc/pressure/memory").read_text().splitlines()
    some = next(row for row in psi if row.startswith("some "))
    avg10 = float(next(field.split("=", 1)[1] for field in some.split() if field.startswith("avg10=")))
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                          check=True, capture_output=True, text=True, timeout=10).stdout.strip()
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                          "--format=csv,noheader,nounits"], check=True, capture_output=True,
                         text=True, timeout=10).stdout.strip()
    report.update(meminfo=mem, memory_psi=psi, gpu=gpu, compute_apps=apps)
    if mem.get("MemAvailable", 0) < 6 * 1024 * 1024 or avg10 > 1.0 or apps:
        raise RuntimeError(f"resource preflight failed: {report}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 is unavailable")
    free, total = torch.cuda.mem_get_info(0)
    report.update(cuda_free_before_bytes=int(free), cuda_total_bytes=int(total))
    if free < int(6.5 * 2**30):
        raise RuntimeError(f"CUDA free memory below 6.5 GiB: {free / 2**30:.2f} GiB")
    return report


def training_resource_guard(torch):
    """Called before optimizer/EMA and after every training update; no recovery mutation."""
    peak = torch.cuda.max_memory_reserved()
    mem = {line.split()[0]: int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
           if line.startswith("MemAvailable:")}
    some = next(row for row in Path("/proc/pressure/memory").read_text().splitlines() if row.startswith("some "))
    avg10 = float(next(f.split("=")[1] for f in some.split() if f.startswith("avg10=")))
    if peak > int(6.5 * 2**30) or mem["MemAvailable:"] < 6 * 1024 * 1024 or avg10 > 1.0:
        raise RuntimeError(f"training resource stop: reserved_peak={peak}, available_kib={mem['MemAvailable:']}, PSI={avg10}")


def load_runtime(root: Path, run: Path, device: str):
    """Reuse yesterday's pinned DEIM builder and its deterministic crop transform."""
    sys.path.insert(0, str(CODE_ROOT))
    sys.path.insert(1, str(root))
    import numpy as np
    import torch
    import research.heterogeneous_kd.native_admission as N
    import research.rpsb_detect_admission as base
    N.ROOT = root
    N.TRAIN_JSON = root / "runs/data/mmd-r11-coco/train.json"
    N.FINAL60 = root / "runs/ops/rpsb-train-20261208/rgb-60/final-ema.pth"
    if sha(root / base.SOURCE_ARCHIVE_REL) != base.EXPECTED_SOURCE_ARCHIVE_SHA256:
        raise ValueError("Pinned DEIMv2 source archive SHA mismatch")
    train_meta = N.cpu_contract()
    T, base, cfg, dataset, ctx = N.build_train_data(run / "data_setup")
    names = [row["file_name"] for row in json.loads(N.TRAIN_JSON.read_text())["images"]]
    if len(names) != 1400 or len(set(names)) != 1400:
        raise ValueError("The pinned training annotation is not exactly 1400 unique images")
    native_names = {}
    for index, image_id in enumerate(dataset.native.ids):
        record = dataset.native.coco.loadImgs(image_id)[0]
        native_names[record["file_name"]] = index
    if set(native_names) != set(names):
        raise ValueError("Native COCO dataset image identity differs from the fixed Train1400 manifest")
    criterion_path = next((run / "data_setup/source").rglob("engine/deim/deim_criterion.py"), None)
    if criterion_path is None or not criterion_path.is_file():
        raise FileNotFoundError("Staged DEIM criterion source was not found after source verification")
    return np, torch, N, T, base, cfg, dataset, ctx, names, native_names, train_meta, criterion_path


def load_caches(paths: list[Path], root: Path, np):
    if not paths:
        return [], [], None
    from research.heterogeneous_kd.cache import TeacherCache, validate_joint
    caches = [TeacherCache(path) for path in paths]
    joint = validate_joint(caches, required_ids={"C4", "ECDet"})
    manifests = [cache.manifest for cache in caches]
    if len({cache.family for cache in caches}) != len(manifests):
        raise ValueError("Teacher family identity is repeated")
    if len({m["teacher"]["checkpoint_sha256"] for m in manifests}) != len(manifests):
        raise ValueError("The same teacher checkpoint cannot vote twice")
    return caches, manifests, [c.teacher_id for c in joint]


def cache_receipt_gate(path: Path, caches: list, manifest_paths: list[Path], train_manifest_sha: str):
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if receipt.get("schema") != "mmd-train1400-kd-coverage-v1" or receipt.get("status") != "passed" or receipt.get("coverage_passed") is not True:
        raise ValueError("Complete Train1400 cache coverage receipt has not passed")
    if receipt.get("dataset_sha256") != train_manifest_sha:
        raise ValueError("Cache coverage receipt binds a different Train1400 manifest")
    expected = {str(c.teacher_id): sha(p) for c, p in zip(caches, manifest_paths)}
    if receipt.get("cache_manifest_sha256") != expected:
        raise ValueError("Coverage receipt does not bind the exact selected teacher manifests")
    coverage = receipt.get("coverage", {})
    if coverage.get("geometry_fraction", 0) < 0.10 or coverage.get("full_response_fraction", 0) < 0.80:
        raise ValueError(f"Full-dataset coverage gates did not pass: {coverage}")
    import research.heterogeneous_kd.cache as cache_module
    import research.heterogeneous_kd.response as response_module
    expected_sources = {str(Path(p).resolve()): sha(p) for p in
                        (Path(cache_module.__file__), Path(response_module.__file__), Path(__file__).with_name("audit_cache.py"))}
    if receipt.get("source_sha256") != expected_sources:
        raise ValueError("Coverage receipt was produced by different audit/cache/response sources")
    return receipt


def canonical_sample(torch, np, dataset, name: str, native_names: dict, caches: list):
    index = native_names[name]
    image, target = dataset.native.load_item(index)
    image, target, _ = dataset.crop_transforms(image, target, dataset.native)
    tensor = image.as_subclass(torch.Tensor) if hasattr(image, "as_subclass") else image
    if tuple(tensor.shape) != (6, 1024, 1024):
        raise ValueError(f"Unexpected deterministic RGB/IR transform shape for {name}: {tuple(tensor.shape)}")
    rgb_u8 = (tensor[:3].float().clamp(0, 1) * 255).round().byte().permute(1, 2, 0).contiguous().cpu().numpy()
    view_sha = hashlib.sha256(rgb_u8.tobytes()).hexdigest()
    target = {key: value for key, value in target.items() if key != "ir"}
    teachers = []
    if caches:
        from _mmd_native_kd_response import cxcywh_to_xyxy
        from research.heterogeneous_kd.response import build_targets
        gt = cxcywh_to_xyxy(target["boxes"].float().cpu())
        labels = target["labels"].long().cpu()
        rows = []
        for cache in caches:
            row = cache.get(name)
            if row["rgb_sha256"] != view_sha:
                raise ValueError(f"Student view SHA differs from cached teacher view for {name}")
            probs = torch.as_tensor(row["class_probabilities"], dtype=torch.float32)
            boxes = torch.as_tensor(row["boxes"], dtype=torch.float32)
            query_ids = torch.as_tensor(row["query_ids"], dtype=torch.int64)
            count = int(row["valid_query_mask"].sum())
            if tuple(probs.shape) != (count, 12) or tuple(boxes.shape) != (count, 4) or tuple(query_ids.shape) != (count,):
                raise ValueError(f"Misaligned filtered native full-response cache row for {name}")
            if len(set(query_ids.tolist())) != count:
                raise ValueError(f"Repeated query identity in teacher cache for {name}")
            rows.append({"family": cache.family, "boxes": boxes,
                         "labels": probs.argmax(-1), "scores": probs.max(-1).values,
                         "class_probs": probs, "instance_ids": query_ids.tolist()})
        teachers = build_targets(gt, labels, rows)
    return (tensor[:3].float().contiguous().unsqueeze(0), target), teachers


def get_full_batch(torch, np, dataset, names, native_names, start: int, caches: list):
    batch, kd = [], []
    for name in names[start:start + 2]:
        sample, teachers = canonical_sample(torch, np, dataset, name, native_names, caches)
        batch.append(sample)
        if caches:
            kd.append(teachers)
    return batch, kd


def source_identity(root: Path, cache_manifests: list[dict], manifest_paths: list[Path],
                    device: str, base, effective_config: dict, criterion_path: Path) -> dict:
    import research.heterogeneous_kd.native_admission as N
    import research.heterogeneous_kd.response as response
    files = [Path(__file__), Path(N.__file__), Path(response.__file__),
             CODE_ROOT / "research/rpsb_train.py", CODE_ROOT / "research/rpsb_detect_admission.py",
             CODE_ROOT / "research/rpsb_post_export.py", CODE_ROOT / "research/heterogeneous_kd/protocol.json",
             CODE_ROOT / "research/heterogeneous_kd/post_export.py",
             CODE_ROOT / "research/heterogeneous_kd/cache.py", CODE_ROOT / "research/heterogeneous_kd/audit_cache.py",
             CODE_ROOT / "research/rpsb/preflight.py", CODE_ROOT / "research/rpsb/model.py",
             CODE_ROOT / "research/rpsb_batch2_admission.py", CODE_ROOT / "research/r37_scale/crop.py",
             CODE_ROOT / "r38_data.py", CODE_ROOT / "r12_deim_transforms.py",
             CODE_ROOT / "tools/route2_frozen/deimv2_rgbir_model.py",
             CODE_ROOT / "tools/route2_frozen/dfine_rgbir.py"]
    sources = {str(p.resolve().relative_to(CODE_ROOT)): sha(p) for p in files}
    archive = root / base.SOURCE_ARCHIVE_REL
    if sha(archive) != base.EXPECTED_SOURCE_ARCHIVE_SHA256:
        raise ValueError("Pinned DEIMv2 source archive changed after loader construction")
    # These are deployment/runtime files, but source identity must be portable
    # across the ordinary and KD run directories.
    sources[base.SOURCE_ARCHIVE_REL.as_posix()] = sha(archive)
    sources["staged/engine/deim/deim_criterion.py"] = sha(criterion_path)
    effective_config_sha = hashlib.sha256(json.dumps(effective_config, sort_keys=True,
                                                        separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    commit = None
    marker = CODE_ROOT / "SOURCE_COMMIT"
    if marker.is_file():
        commit = marker.read_text().strip()
    else:
        probe = subprocess.run(["git", "-C", str(CODE_ROOT), "rev-parse", "HEAD"],
                               capture_output=True, text=True)
        commit = probe.stdout.strip() if probe.returncode == 0 else "source-hashes-only"
    return {"code_checkout": str(CODE_ROOT), "source_commit": commit, "sources": sources, "cache_manifests": {
            str(m["teacher_id"]): {"path": str(p.resolve()), "sha256": sha(p),
                               "teacher_id": m["teacher_id"], "family": m["teacher"]["family"],
                               "checkpoint_sha256": m["teacher"]["checkpoint_sha256"],
                               "asset": m["teacher"], "provenance": m.get("provenance")}
            for m, p in zip(cache_manifests, manifest_paths)}, "device": device,
            "effective_config_canonical_sha256": effective_config_sha,
            "source_archive_sha256": sha(archive), "criterion_source_sha256": sha(criterion_path),
            "criterion_guard": "runtime nan_to_num interception before native loss sanitization"}


def load_model(torch, T, base, cfg, root: Path, device: str):
    from engine.optim.ema import ModelEMA
    model, detector, bridge, trunk = T.make_model(torch, root, cfg, "rgb", torch.device(device))
    if bridge is not None:
        raise RuntimeError("Final60 RGB-only model unexpectedly has a modality bridge")
    checkpoint = root / "runs/ops/rpsb-train-20261208/rgb-60/final-ema.pth"
    if sha(checkpoint) != STUDENT_SHA:
        raise ValueError("Final60 student checkpoint SHA mismatch")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if state.get("identity") is None or state.get("ema", {}).get("updates") != 42000:
        raise ValueError("Student asset is not the fixed Final60 EMA identity")
    result = model.load_state_dict(state["ema"]["module"], strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError("Final60 strict model initialization failed")
    T.rebind_trunk(model)
    del state
    for p in trunk.parameters():
        p.requires_grad_(False)
    trunk.eval()
    for module in model.modules():
        import torch.nn as nn
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()
    ema = ModelEMA(model, decay=.999, warmups=200)
    ema.module.load_state_dict(model.state_dict(), strict=True)
    T.rebind_trunk(ema.module)
    ema.updates = 0
    N = __import__("research.heterogeneous_kd.native_admission", fromlist=["tensor_digest"])
    if N.state_sha(model.state_dict()) != N.state_sha(ema.module.state_dict()):
        raise RuntimeError("Student and initial EMA differ")
    optimizer, optinfo = N.make_optimizer(model, torch)
    criterion = cfg.criterion.to(device).train()
    return model, ema, optimizer, criterion, trunk, optinfo


def rng_capture(torch, np):
    import research.heterogeneous_kd.native_admission as N
    return N.capture_rng(torch, np)


def rng_restore(state, torch, np):
    import research.heterogeneous_kd.native_admission as N
    N.restore_rng(state, torch, np)


def verify_ordinary_control(path: Path, pool_receipt: Path, control_identity: dict) -> dict:
    complete_path = path.resolve(strict=True) / "complete.json"
    complete = json.loads(complete_path.read_text(encoding="utf-8"))
    if (complete.get("status") != "complete" or complete.get("arm") != "rgb"
            or complete.get("mode") != "train" or complete.get("epochs") != 3
            or complete.get("global_update") != 2100 or complete.get("full_h600_export_and_score") is not True):
        raise ValueError("KD must follow the complete ordinary 3-epoch control with full H600 score")
    if complete.get("control_identity") != control_identity:
        raise ValueError("Ordinary control source/config/seed/budget differs from KD arm")
    score_path = path.resolve() / "h600-export-score/score.json"
    score = json.loads(score_path.read_text(encoding="utf-8"))
    if score.get("status") != "scored" or score.get("images") != 600 or score.get("split") != "H600":
        raise ValueError("Ordinary control does not contain complete 600-image H600 score")
    candidate_path = path.resolve() / "h600-export-score/real/candidates.json.gz"
    candidate_sha = sha(candidate_path)
    if score.get("candidate_sha256") != candidate_sha:
        raise ValueError("Ordinary H600 score does not bind the exported candidate bytes")
    if (not complete.get("final_ema_sha256")
            or score.get("checkpoint_sha256") != complete.get("final_ema_sha256")):
        raise ValueError("Ordinary H600 score is not bound to the completed Final EMA checkpoint")
    if complete.get("h600_score_sha256") != sha(score_path):
        raise ValueError("Ordinary completion receipt does not bind its H600 score receipt")
    pools = json.loads(pool_receipt.read_text(encoding="utf-8"))
    if (pools.get("schema") != "mmd-heterogeneous-kd-fixed-pool-v1"
            or pools.get("status") != "passed" or pools.get("exit_code") != 0):
        raise ValueError("Both frozen-pool evaluations must pass before KD")
    if pools.get("candidate_sha256") != candidate_sha:
        raise ValueError("Frozen-pool receipt candidate differs from ordinary H600 score")
    results = pools.get("results", {})
    pool_names = {"historical": "V36-dual22-addRGB2",
                  "current_ecdet_primary": "V36-dual22-addRGB2-ECDet2"}
    for alias, name in pool_names.items():
        row = results.get(name, {})
        if (row.get("status") != "complete" or row.get("exit_code") != 0
                or row.get("full_pool_evaluation") is not True):
            raise ValueError(f"Frozen H600 pool receipt incomplete: {alias} ({name})")
    return {"complete_sha256": sha(complete_path), "h600_score_sha256": sha(score_path),
            "candidate_sha256": candidate_sha, "pool_receipt_sha256": sha(pool_receipt)}


def paired_source_identity(source: dict) -> dict:
    """Common source identity; deployment paths and KD-only evidence are excluded."""
    return {key: value for key, value in source.items()
            if key not in ("code_checkout", "cache_manifests")}


def paired_control_identity(identity: dict, source: dict) -> dict:
    """Configuration shared by the arms, retaining KD-specific data only in its own identity."""
    control = {key: value for key, value in identity.items()
               if key not in ("arm", "cache_joint_identity", "coverage_receipt_sha256", "source")}
    control["source"] = paired_source_identity(source)
    return control


def run(args) -> dict:
    root = args.root.resolve(strict=True)
    run_dir = args.run.resolve()
    if args.device == "cuda" and (args.epochs < 1 or args.max_batches_per_epoch is not None and args.max_batches_per_epoch < 1):
        raise ValueError("Invalid epoch/update budget")
    if args.mode == "train":
        if args.device != "cuda" or args.max_batches_per_epoch is not None:
            raise ValueError("formal train mode requires CUDA and complete 700-update epochs")
        if args.epochs != 3:
            raise ValueError("the frozen first screen is exactly 3 epochs; longer training needs a new contract")
        args.max_wall_seconds = args.max_wall_seconds or 3600
    if args.mode == "admission":
        if args.max_batches_per_epoch is None or args.max_batches_per_epoch > 8:
            raise ValueError("bounded admission requires 1..8 batches per epoch")
        if args.epochs > 8:
            raise ValueError("bounded admission is limited to 8 epochs")
        args.max_wall_seconds = args.max_wall_seconds or 300
    if args.max_wall_seconds <= 0 or args.max_gpu_seconds is not None and args.max_gpu_seconds <= 0:
        raise ValueError("Time budgets must be positive")
    if args.device == "cpu" and args.max_batches_per_epoch is None:
        raise ValueError("CPU is limited to a bounded real-path smoke")
    if args.mode == "train" and args.arm == "kd" and not args.coverage_receipt:
        raise ValueError("KD formal screen requires a passed full Train1400 cache coverage receipt")

    if args.verify_gradient_rejection and (args.mode != "admission" or args.device != "cuda" or args.resume):
        raise ValueError("gradient rejection probe requires fresh bounded CUDA admission")
    is_resume = bool(args.resume)
    if not is_resume and run_dir.exists():
        raise FileExistsError(f"refusing existing run directory: {run_dir}")
    if is_resume and not (run_dir / "last.pth").is_file():
        raise FileNotFoundError("--resume requires an epoch-boundary last.pth")
    if not is_resume:
        run_dir.mkdir(parents=True, exist_ok=False)

    wall_start = time.monotonic()
    gpu_seconds = 0.0
    with gpu_lease(args.gpu_lock, args.device):
        sys.path[:0] = [str(CODE_ROOT), str(root)]
        import numpy as np
        import torch
        if args.device == "cuda":
            resource = resource_preflight(torch, args.device)
            torch.set_num_threads(args.threads)
            torch.set_num_interop_threads(1)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
        else:
            resource = resource_preflight(torch, args.device)
            torch.set_num_threads(args.threads)
            torch.set_num_interop_threads(1)
        torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
        if args.device == "cuda":
            torch.cuda.manual_seed_all(args.seed)
        # The response import name is retained for the shared yesterday-tested step function.
        from research.heterogeneous_kd import response as RESP
        sys.modules["_mmd_native_kd_response"] = RESP
        np, torch, N, T, base, cfg, dataset, dctx, names, native_names, train_meta, criterion_path = load_runtime(root, run_dir, args.device)
        caches, manifests, joint = ([], [], None)
        cache_manifest_paths = []
        coverage_receipt_sha = None
        if args.arm == "kd":
            if len(args.cache) != 2:
                raise ValueError("KD requires exactly two full-response teacher caches")
            caches, manifests, joint = load_caches(args.cache, root, np)
            cache_manifest_paths = [cache.root / "manifest.json" for cache in caches]
            if len({cache.family for cache in caches}) != 2:
                raise ValueError("KD family slots must resolve to two manifest-derived families")
            if args.mode == "train" or args.coverage_receipt:
                cache_receipt_gate(args.coverage_receipt, caches, cache_manifest_paths, N.TRAIN_JSON_SHA)
                coverage_receipt_sha = sha(args.coverage_receipt)
        elif args.cache:
            raise ValueError("ordinary continuation must not load teacher caches")

        config_path = root / base.CONFIG_REL
        config_sha = sha(config_path)
        data_manifest_sha = sha(N.TRAIN_JSON)
        source = source_identity(root, manifests, cache_manifest_paths, args.device,
                                 base, dctx["config"], criterion_path)
        identity = {"schema": SCHEMA, "mode": args.mode, "arm": args.arm, "seed": args.seed,
                    "epochs": args.epochs, "max_batches_per_epoch": args.max_batches_per_epoch,
                    "student_sha256": STUDENT_SHA, "train_manifest_sha256": data_manifest_sha,
                    "annotation_sha256": sha(N.TRAIN_JSON), "class_order": CLASSES,
                    "config_sha256": config_sha, "source": source,
                    "cache_joint_identity": joint, "precision": "BF16+FP32" if args.device == "cuda" else "CPU FP32 diagnostic",
                    "coverage_receipt_sha256": coverage_receipt_sha,
                    "optimizer": {"type": "AdamW fresh per run", "lr": BASE_LR, "warmup_updates": WARMUP_UPDATES,
                                  "weight_decay": 1.25e-4, "norm_bias_weight_decay": 0,
                                  "clip_norm": .1},
                    "ema": {"decay": .999, "warmups": 200, "initial_updates": 0},
                    "data": {"view": "deterministic square1024 PIL bilinear RGB", "augmentation": "none",
                             "batch": 2, "image_order_sha256": hashlib.sha256("\n".join(names).encode()).hexdigest(),
                             "dataset_size": len(names)}}
        control_identity = paired_control_identity(identity, source)
        control_binding = None
        if args.mode == "train" and args.arm == "kd":
            if not args.control_run or not args.control_pool_receipt:
                raise ValueError("KD formal screen requires completed ordinary control and both fixed-pool receipts")
            control_binding = verify_ordinary_control(args.control_run, args.control_pool_receipt, control_identity)
        model, ema, optimizer, criterion, trunk, optinfo = load_model(torch, T, base, cfg, root, args.device)
        if args.device == "cuda" and torch.cuda.max_memory_reserved() > int(6.5 * 2**30):
            raise RuntimeError("native student initialization exceeded the 6.5 GiB reserved-memory gate")
        initial_digest = N.state_sha(model.state_dict())
        start_epoch, global_update = 0, 0
        initial_bn = N.snapshot_bn(model, torch)
        ema_bn_reference = {k: v.detach().clone() for k, v in bn_state(ema.module).items()}
        if ema.updates != 0 or not bn_exact(torch, initial_bn, ema_bn_reference):
            raise RuntimeError("Initial EMA BN is not an exact copy of the initial student BN")
        gate_state = {"status": "not_applicable" if args.arm == "ordinary" or args.mode != "train" else "pending"}
        if is_resume:
            state = torch.load(run_dir / "last.pth", map_location="cpu", weights_only=False)
            if state.get("identity") != identity:
                raise ValueError("Resume identity differs from source/config/student/cache/arm")
            if state.get("next_epoch") is None or state.get("global_update") is None:
                raise ValueError("Resume checkpoint is not an epoch-boundary training state")
            model.load_state_dict(state["model"], strict=True)
            ema.load_state_dict(state["ema"], strict=True)
            ema.updates = int(state["ema_updates"])
            optimizer.load_state_dict(state["optimizer"])
            start_epoch = int(state["next_epoch"])
            global_update = int(state["global_update"])
            if ema.updates != global_update:
                raise ValueError("EMA successful-update count differs from global update cursor")
            if state.get("scheduler", {}).get("global_update") != global_update:
                raise ValueError("Saved scheduler cursor differs from the successful update counter")
            saved_initial_bn = state.get("initial_bn")
            saved_reference = state.get("ema_bn_reference")
            verify_ema_bn_resume(torch, saved_initial_bn, saved_reference, state.get("ema_bn_reference_updates"),
                                 int(ema.updates), N.snapshot_bn(model, torch), N.snapshot_bn(ema.module, torch))
            initial_bn = saved_initial_bn
            live_ema_bn = bn_state(ema.module)
            ema_bn_reference = {k: v.detach().clone().to(live_ema_bn[k].device) for k, v in saved_reference.items()}
            gate_state = state.get("gate_state", gate_state)
            if gate_state.get("status") == "failed":
                raise ValueError("Refusing to resume a KD run whose first-epoch coverage gate failed")
            if args.mode == "train" and args.arm == "kd" and start_epoch > 0 and gate_state.get("status") != "passed":
                raise ValueError("KD resume cannot bypass the required complete first-epoch coverage gate")
            # Record exact restoration before any new forward consumes RNG.
            restored = {"model": N.compare_state(state["model"], model.state_dict(), torch)["exact"],
                        "ema": N.compare_state(state["ema"], ema.state_dict(), torch)["exact"],
                        "optimizer": N.compare_state(state["optimizer"], optimizer.state_dict(), torch)["exact"]}
            if not all(restored.values()):
                raise RuntimeError(f"Restored training state differs: {restored}")
            rng_restore(state["rng"], torch, np)
            current_rng, saved_rng = rng_capture(torch, np), state["rng"]
            rng_exact = (current_rng["python"] == saved_rng["python"] and
                         current_rng["numpy"][0] == saved_rng["numpy"][0] and
                         np.array_equal(current_rng["numpy"][1], saved_rng["numpy"][1]) and
                         current_rng["numpy"][2:] == saved_rng["numpy"][2:] and
                         torch.equal(current_rng["torch_cpu"], saved_rng["torch_cpu"]) and
                         len(current_rng["torch_cuda"]) == len(saved_rng["torch_cuda"]) and
                         all(torch.equal(a, b) for a, b in zip(current_rng["torch_cuda"], saved_rng["torch_cuda"])))
            if not rng_exact:
                raise RuntimeError("RNG restoration differs at pre-forward boundary")
            write_json(run_dir / "resume_verification.json", {"restored": restored, "rng_exact": rng_exact,
                       "next_epoch": start_epoch, "global_update": global_update,
                       "ema_updates": int(ema.updates), "scheduler": state["scheduler"],
                       "rng_restored_at_pre_forward_boundary": True, "checkpoint_sha256": sha(run_dir / "last.pth")})
            T.rebind_trunk(model); T.rebind_trunk(ema.module)
            del state
        else:
            write_json(run_dir / "identity.json", identity)
            write_json(run_dir / "recipe.json", {"identity": identity, "control_identity": control_identity,
                                                  "optimizer": optinfo,
                                                  "stop_conditions": {"geometry_acceptance_fraction_min": .01,
                                                                      "responses_per_geometry_min": .80,
                                                                      "negative_box_gradient_policy": "stop only if median cosine < -0.2 and weighted KD/native norm > 1.0"}})
            write_json(run_dir / "resource_preflight.json", resource)
        if start_epoch > args.epochs:
            raise ValueError("Checkpoint next_epoch exceeds the requested budget")

        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        epoch_records = []
        stop_reason = None
        criterion._clear_cache()
        try:
            for epoch in range(start_epoch, args.epochs):
                epoch_start = time.monotonic()
                max_batches = args.max_batches_per_epoch or 700
                if len(names) % 2 or max_batches > 700:
                    raise ValueError("Training requires paired images and no more than 700 updates/epoch")
                batch_count = min(700, max_batches)
                detail_counts = {"matched": 0, "eligible": 0, "geometry": 0, "responses": 0}
                box_gradients = []
                updates = []
                for batch_index in range(batch_count):
                    if time.monotonic() - wall_start > args.max_wall_seconds:
                        raise TimeoutError(f"wall budget exceeded: {args.max_wall_seconds}s")
                    if args.max_gpu_seconds is not None and gpu_seconds >= args.max_gpu_seconds:
                        raise TimeoutError(f"GPU budget exceeded: {args.max_gpu_seconds}s")
                    batch, kd_rows = get_full_batch(torch, np, dataset, names, native_names,
                                                    (batch_index * 2) % len(names), caches)
                    # Fixed warmup is computed from successful updates and preserved in the epoch Last state.
                    warm = min(1.0, (global_update + 1) / WARMUP_UPDATES)
                    for group in optimizer.param_groups:
                        group["lr"] = BASE_LR * warm
                    before_ema = int(ema.updates)
                    tic = time.monotonic()
                    if args.verify_gradient_rejection and global_update == 0:
                        # A backward-only negative control through the SAME native update.
                        # Hook one trainable parameter; diagnostics off so the final backward rejects it.
                        probe = next(p for n, p in model.named_parameters() if p.requires_grad and "dec_score_head" in n)
                        saved_rng = rng_capture(torch, np)
                        before_model = N.state_sha(model.state_dict())
                        before_ema_digest = N.state_sha(ema.module.state_dict())
                        if optimizer.state:
                            raise RuntimeError("gradient rejection control requires fresh optimizer")
                        hook = probe.register_hook(lambda g: g * float("nan"))
                        rejected = False
                        try:
                            N.train_update(model, criterion, optimizer, ema, batch, kd_rows,
                                           with_kd=(args.arm == "kd"), step=global_update, torch=torch,
                                           device=args.device, precision="bf16", gradient_diagnostics=False,
                                           update_guard=lambda: training_resource_guard(torch))
                        except (RuntimeError, FloatingPointError) as exc:
                            if "non-finite" not in str(exc) and "nonfinite" not in str(exc):
                                raise
                            rejected = True
                        finally:
                            hook.remove()
                            optimizer.zero_grad(set_to_none=True)
                        unchanged = (not optimizer.state and int(ema.updates) == before_ema and
                                     before_model == N.state_sha(model.state_dict()) and
                                     before_ema_digest == N.state_sha(ema.module.state_dict()))
                        write_json(run_dir / "gradient_rejection.json", {"rejected": rejected,
                                   "model_optimizer_ema_unchanged": unchanged, "global_update": global_update})
                        if not rejected or not unchanged:
                            raise RuntimeError("nonfinite gradient rejection contract failed")
                        rng_restore(saved_rng, torch, np)
                    step_report = N.train_update(model, criterion, optimizer, ema, batch, kd_rows,
                                                 with_kd=(args.arm == "kd"), step=global_update,
                                                 torch=torch, device=args.device,
                                                 precision="bf16" if args.device == "cuda" else "fp32",
                                                 update_guard=(lambda: training_resource_guard(torch)) if args.device == "cuda" else None,
                                                 gradient_diagnostics=(args.arm == "kd" and
                                                     (batch_index % args.gradient_audit_every == 0 or args.mode == "admission")))
                    elapsed = time.monotonic() - tic
                    if args.device == "cuda":
                        torch.cuda.synchronize()
                        training_resource_guard(torch)
                        gpu_seconds += elapsed
                    if not step_report["optimizer_step_executed"] or int(ema.updates) != before_ema + 1:
                        raise RuntimeError("Optimizer and EMA did not each advance once on an accepted update")
                    ema_bn_reference_update(torch, ema_bn_reference, bn_state(model), ema.decay_fn(int(ema.updates)))
                    details = step_report.get("kd_detail", []) or []
                    for item in details:
                        for key in detail_counts:
                            detail_counts[key] += int(item.get(key, 0))
                    box = step_report.get("box_head_gradient_pair")
                    if box and box.get("native_norm") is not None:
                        box_gradients.append({"cosine": box["cosine"], "native_norm": box["native_norm"],
                                              "weighted_kd_norm": box["kd_norm"],
                                              "weighted_norm_ratio": box["kd_norm"] / max(box["native_norm"], 1e-30),
                                              "batch_index": batch_index, "matched_gt": sum(int(x.get("matched", 0)) for x in details)})
                    step_report["batch_index"] = batch_index
                    step_report["global_update_after"] = global_update + 1
                    step_report["lr"] = [float(g["lr"]) for g in optimizer.param_groups]
                    updates.append(step_report)
                    global_update += 1
                    if args.max_gpu_seconds is not None and gpu_seconds > args.max_gpu_seconds:
                        raise TimeoutError(f"GPU budget exceeded after completed update: {args.max_gpu_seconds}s")
                if int(ema.updates) != global_update:
                    raise RuntimeError("EMA update counter differs from actual successful optimizer calls")
                epoch += 1
                bn = N.snapshot_bn(model, torch)
                ema_bn = N.snapshot_bn(ema.module, torch)
                student_bn_unchanged = bn_exact(torch, initial_bn, bn)
                ema_bn_matches_reference = bn_exact(torch, ema_bn_reference, ema_bn)
                bn_unchanged = student_bn_unchanged and ema_bn_matches_reference
                if not bn_unchanged:
                    drift = {"student_vs_initial": bn_drift(torch, initial_bn, bn),
                             "ema_vs_reference": bn_drift(torch, {k: v.cpu() for k, v in ema_bn_reference.items()}, ema_bn),
                             "ema_updates": int(ema.updates)}
                    write_json(run_dir / "bn_drift.json", drift)
                    raise RuntimeError("BatchNorm contract violated (student must equal initial; EMA must equal "
                                       "its native-formula reference): " + json.dumps(
                        {k: (v if k == "ema_updates" else {"failing_keys": v["failing_keys"],
                                                            "max_abs": v["max_abs"], "max_ulp": v["max_ulp"]})
                         for k, v in drift.items()}))
                elapsed_epoch = time.monotonic() - epoch_start
                summary = {"epoch": epoch, "batches": batch_count, "updates": len(updates),
                           "global_update": global_update, "ema_updates": int(ema.updates),
                           "seconds": elapsed_epoch, "gpu_seconds_total": gpu_seconds,
                           "kd_coverage": detail_counts, "sampled_box_gradient_pairs": box_gradients,
                           "bn_buffers_equal": bn_unchanged,
                           "student_bn_equals_initial": student_bn_unchanged,
                           "ema_bn_equals_native_formula_reference": ema_bn_matches_reference,
                           "parameter_digest": N.state_sha(model.state_dict()),
                           "ema_digest": N.state_sha(ema.module.state_dict()),
                           "recovery_boundary": "epoch", "used_test1000": False,
                           "used_h600_supervision": False}
                gate_this_epoch = None
                if args.mode == "train" and args.arm == "kd" and epoch == 1:
                    matched = detail_counts["matched"]
                    geometry_fraction = detail_counts["geometry"] / max(1, matched)
                    response_fraction = detail_counts["responses"] / max(1, detail_counts["geometry"])
                    valid_cosines = [g["cosine"] for g in box_gradients]
                    valid_ratios = [g["weighted_norm_ratio"] for g in box_gradients]
                    import statistics
                    median_cosine = statistics.median(valid_cosines) if valid_cosines else None
                    median_ratio = statistics.median(valid_ratios) if valid_ratios else None
                    gate_passed = (geometry_fraction >= .01 and response_fraction >= .80 and
                                   not (median_cosine is not None and median_ratio is not None and
                                        median_cosine < -.2 and median_ratio > 1.0))
                    gate_this_epoch = {"geometry_fraction_matched": geometry_fraction,
                                       "responses_fraction_geometry": response_fraction,
                                       "matched_gt_denominator": matched,
                                       "box_gradient_sample_batches": len(box_gradients),
                                       "median_box_cosine": median_cosine,
                                       "median_weighted_kd_native_norm_ratio": median_ratio,
                                       "pass": gate_passed}
                    gate_state = {"status": "passed" if gate_passed else "failed", "metrics": gate_this_epoch}
                    summary["coverage_gate"] = gate_this_epoch
                # Save a recoverable epoch state before stopping or returning at this epoch boundary.
                ckpt = {"identity": identity, "next_epoch": epoch, "global_update": global_update,
                        "model": model.state_dict(), "ema": ema.state_dict(), "ema_updates": int(ema.updates),
                        "optimizer": optimizer.state_dict(), "scheduler": {"policy": "linear-100-then-constant-v1",
                                                                            "global_update": global_update},
                        "rng": rng_capture(torch, np), "epoch_summary": summary, "gate_state": gate_state,
                        "initial_bn": initial_bn,
                        "ema_bn_reference": {k: v.detach().cpu().clone() for k, v in ema_bn_reference.items()},
                        "ema_bn_reference_updates": int(ema.updates)}
                last_sha = atomic_torch_save(torch, ckpt, run_dir / "last.pth")
                del ckpt
                summary["last_sha256"] = last_sha
                write_json(run_dir / f"epoch-{epoch:02d}.json", summary)
                with (run_dir / "updates.jsonl").open("a", encoding="utf-8") as stream:
                    for report in updates:
                        stream.write(json.dumps(report, allow_nan=False) + "\n")
                    stream.flush(); os.fsync(stream.fileno())
                epoch_records.append(summary)
                if gate_this_epoch is not None and not gate_this_epoch["pass"]:
                    stop_reason = "first_epoch_kd_coverage_or_parameter_gradient_gate_failed"
                    write_json(run_dir / "failure.json", {"status": "failed", "reason": stop_reason,
                                                           "identity": identity, "epoch": summary,
                                                           "last_checkpoint": str(run_dir / "last.pth"),
                                                           "last_checkpoint_sha256": last_sha})
                    raise RuntimeError(stop_reason)
                print(json.dumps({"epoch": epoch, "updates": len(updates), "global_update": global_update,
                                  "ema_updates": ema.updates, "elapsed_seconds": elapsed_epoch}, allow_nan=False), flush=True)
                if args.stop_after_epoch is not None and epoch >= args.stop_after_epoch:
                    stop_reason = "paused_at_requested_epoch_boundary"
                    break
        except BaseException as exc:
            if stop_reason is None:
                write_json(run_dir / "failure.json", {"status": "failed", "error": repr(exc),
                                                       "traceback": traceback.format_exc(),
                                                       "last_checkpoint": str(run_dir / "last.pth") if (run_dir / "last.pth").exists() else None})
            raise

        if stop_reason:
            receipt = {"schema": SCHEMA, "status": "paused", "exit_code": 75,
                       "reason": stop_reason, "mode": args.mode, "arm": args.arm,
                       "identity": identity, "control_identity": control_identity,
                       "epochs_completed": (epoch_records[-1]["epoch"] if epoch_records else start_epoch),
                       "global_update": global_update, "ema_updates": int(ema.updates),
                       "gpu_seconds": gpu_seconds, "wall_seconds": time.monotonic()-wall_start,
                       "full_execution_path_admitted": False}
            write_json(run_dir / "progress.json", receipt)
            return receipt

        full_epochs = args.mode == "train"
        result = {"schema": SCHEMA, "status": "bounded_path_complete" if not full_epochs else "complete",
                  "exit_code": 0, "mode": args.mode, "arm": args.arm, "identity": identity,
                  "control_identity": control_identity, "epochs_completed": args.epochs,
                  "global_update": global_update, "ema_updates": int(ema.updates),
                  "epoch_records": epoch_records, "gpu_seconds": gpu_seconds,
                  "wall_seconds": time.monotonic()-wall_start,
                  "full_execution_path_admitted": False,
                  "admission_passed": False,
                  "scientific_efficacy_demonstrated": False,
                  "full_h600_export_and_score": False,
                  "no_h600_supervision": True, "no_test1000_read": True}
        if control_binding is not None:
            result["ordinary_control_binding"] = control_binding
        
        if True:
            final = {"arm": "rgb", "last_epoch": args.epochs-1,
                     "ema": {"module": ema.module.state_dict(), "updates": int(ema.updates)},
                     "identity": identity}
            final_sha = atomic_torch_save(torch, final, run_dir / "final-ema.pth")
            result["final_ema"] = {"path": str(run_dir / "final-ema.pth"), "sha256": final_sha,
                                   "updates": int(ema.updates)}
            complete = {**result, "final_ema_sha256": final_sha, "exit_code": 0,
                        "status": "complete" if full_epochs else "bounded_admission",
                        "arm": "rgb", "epochs": args.epochs}
            write_json(run_dir / "complete.json", complete)
            if full_epochs and not args.skip_export:
                from research.heterogeneous_kd.post_export import export_and_score
                score = export_and_score(root, run_dir, run_dir / "h600-export-score", device="cuda", limit=0)
                result["full_h600_export_and_score"] = True
                complete.update(result)
                # Keep the native RGB exporter/control-gate modality contract.
                complete["arm"] = "rgb"
                complete["h600_score_sha256"] = score.get("score_sha256")
                write_json(run_dir / "complete.json", complete)
        write_json(run_dir / "result.json", result)
        return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="data/deployment root, never inferred from source")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--mode", choices=("admission", "train"), required=True)
    parser.add_argument("--arm", choices=("ordinary", "kd"), required=True)
    parser.add_argument("--cache", type=Path, action="append", default=[])
    parser.add_argument("--coverage-receipt", type=Path)
    parser.add_argument("--control-run", type=Path)
    parser.add_argument("--control-pool-receipt", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-batches-per-epoch", type=int)
    parser.add_argument("--gradient-audit-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--max-gpu-seconds", type=float)
    parser.add_argument("--max-wall-seconds", type=float)
    parser.add_argument("--stop-after-epoch", type=int)
    parser.add_argument("--gpu-lock", type=Path, default=DEFAULT_GPU_LOCK)
    parser.add_argument("--verify-gradient-rejection", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-export", action="store_true", help="training receipt only; export can be resumed separately")
    args = parser.parse_args()
    try:
        result = run(args)
        print(json.dumps({key: result.get(key) for key in ("status", "arm", "epochs_completed", "global_update",
                                                            "gpu_seconds", "full_execution_path_admitted",
                                                            "full_h600_export_and_score")}, allow_nan=False))
        return int(result.get("exit_code", 0))
    except BaseException:
        raise


if __name__ == "__main__":
    raise SystemExit(main())
