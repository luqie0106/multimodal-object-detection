"""Small adapters around the admitted RPSB data/model/export infrastructure."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time


def tx_only():
    if sys.platform != "linux" or socket.gethostname() != "luqie-TX-linux":
        raise RuntimeError("Numerical work is restricted to tx Linux")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")
    os.replace(tmp, path)


def status(out, stage, **extra):
    record = dict(experiment="mmd-query-ir-20261208", task_name="query-ir",
                  stage=stage, status="running", unix=time.time())
    record.update(extra)
    write(Path(out) / "status.json", record)


def p1_snapshot(root):
    out = Path(root) / "runs/research/align_next_p1_20261208"
    result = {}
    for name in ("status.json", "feature_receipt.json", "results.json", "complete.json"):
        path = out / name
        if path.exists():
            value = json.loads(path.read_text())
            result[name] = {"sha256": sha(path), "status": value.get("status"), "stage": value.get("stage"),
                            "decisions": value.get("decisions"), "exit_code": value.get("exit_code")}
    return result


def gpu_guard(root, release_file):
    release = None
    if release_file:
        release = json.loads(Path(release_file).read_text())
        if release.get("released") is not True or not release.get("owner"):
            raise RuntimeError("Release receipt must contain released=true and owner")
    p1 = p1_snapshot(root)
    complete = p1.get("complete.json", {})
    if release is None and (complete.get("stage") != "run" or complete.get("exit_code") != 0):
        raise RuntimeError("P1 GPU extraction/fit is not complete; do not take its GPU window")
    if release is None:
        # Normal path consumes persisted completion, not an extra user approval.
        # P2 may be reserved after P1 even while GPU utilization is momentarily 0.
        for phase in ("p0", "p2"):
            path = Path(root) / f"runs/research/align_next_{phase}_20261208/status.json"
            state = json.loads(path.read_text()) if path.exists() else {}
            if state.get("status") != "completed" or state.get("exit_code") != 0:
                raise RuntimeError(f"{phase.upper()} reservation has not completed/released")
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True).strip()
    mem = float(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip())
    if apps or mem >= 1024:
        raise RuntimeError("GPU is occupied")
    for prefix in ([], ["--user"]):
        raw = subprocess.check_output(["systemctl", *prefix, "list-units", "--type=service", "--state=running", "--no-legend", "--plain"], text=True)
        busy = [line.split()[0] for line in raw.splitlines() if line.split() and line.split()[0].startswith("mmd-")
                and not line.split()[0].startswith("mmd-query-ir-")]
        if busy:
            raise RuntimeError(f"Protected MMD units are running: {busy}")
    return {"release_sha256": sha(release_file) if release_file else None,
            "release_basis": "owner receipt" if release_file else "completed P0/P1/P2 receipts",
            "p1": p1, "gpu_memory_mib": mem}


def setup(root, out, config, device):
    import torch
    import research.rpsb_train as T
    import research.rpsb_detect_admission as base
    from research.rpsb_v2.run import make_cfg
    from research.query_ir.model import FrozenQueryDetector, QueryResidual, HeadConfig

    if sha(root / base.SOURCE_ARCHIVE_REL) != base.EXPECTED_SOURCE_ARCHIVE_SHA256:
        raise RuntimeError("Pinned DEIMv2 source archive hash differs")
    # Reuse source archive verification, compatibility patch, registrations,
    # train-annotation audit, and native config construction without iteration.
    unused_loader, unused_dataset, ctx = T.build_data(root, out, argparse.Namespace(workers=0, smoke_images=0))
    del unused_loader, unused_dataset
    cfg = make_cfg(root, ctx)
    mother, detector, _, trunk = T.make_model(torch, root, cfg, "rgb", device)
    directory = root / "runs/ops/rpsb-train-20261208/rgb-60"
    receipt = json.loads((directory / "complete.json").read_text())
    checkpoint = directory / "final-ema.pth"
    if receipt.get("exit_code") != 0 or receipt.get("epochs") != 60 or sha(checkpoint) != receipt["final_ema_sha256"]:
        raise RuntimeError("RGB Final60 identity is not verified")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["ema"]["module"]
    mother.load_state_dict(state, strict=True)
    del state
    if trunk.embed_dim != 384 or detector.decoder.hidden_dim != 256 or detector.decoder.num_queries != 300:
        raise RuntimeError("Unexpected admitted mother dimensions")
    head_cfg = HeadConfig(**config["head"])
    model = FrozenQueryDetector(mother, QueryResidual(head_cfg).to(device), config["source"]).to(device)
    criterion = cfg.criterion.to(device)
    identity = {"mother_sha256": receipt["final_ema_sha256"], "mother_ema_updates": receipt["ema_updates"],
                "source_archive_sha256": base.EXPECTED_SOURCE_ARCHIVE_SHA256,
                "config": config, "head_parameters": sum(p.numel() for p in model.head.parameters())}
    return model, criterion, cfg, ctx, identity


def dataset(root, ctx, split):
    import research.rpsb_detect_admission as base
    from engine.data.transforms import Compose
    from research.rpsb_train import make_recompute_area
    import torch
    cfg = ctx["config"]
    source = deepcopy(cfg[("val" if split == "h600" else "train") + "_dataloader"]["dataset"])
    img = base.project_path(source["img_folder"], root)
    ann = base.project_path(source["ann_file"], root)
    if split == "h600":
        ops = [o for o in source["transforms"]["ops"] if o["type"] != "Normalize"]
    else:
        ops = [o for o in source["transforms"]["ops"] if o["type"] in ("Resize", "ConvertPILImage", "ConvertBoxes")]
        # Area is only metadata for our losses, but keep the admitted invariant.
        ops.insert(1, make_recompute_area(torch))
    ops.append({"type": "StackIR"})
    ds = base.PairedCocoDataset(str(img), str(ann), Compose(ops, policy=None), str(img.parent / "infrared"))
    return ds


def subset_indices(root, ds, config):
    path = Path(root) / config["p1_plan"]
    plan = json.loads(path.read_text())
    if plan["inputs"]["train_images"] != 1400:
        raise RuntimeError("P1 plan is not the 1400-image scene plan")
    records = {r["stem"]: r for r in plan["records"]}
    if len(records) != 1400 or len(ds) != 1400 or config["split"] not in ("fit", "valid", "all"):
        raise RuntimeError("Train1400 record/split identity differs")
    groups = {}
    for r in records.values():
        previous = groups.setdefault(r["group"], r["valid_fold"])
        if previous != r["valid_fold"]:
            raise RuntimeError("A scene/duplicate group crosses folds")
    mode = config["split"]
    ids = []
    for i, identifier in enumerate(ds.ids):
        stem = Path(ds.coco.loadImgs(identifier)[0]["file_name"]).stem
        r = records[stem]
        if mode == "all" or (mode == "fit" and r["valid_fold"] != config["holdout_fold"]) or (mode == "valid" and r["valid_fold"] == config["holdout_fold"]):
            ids.append(i)
    if not ids:
        raise RuntimeError("Empty selected scene subset")
    return ids, plan, sha(path)


def tensor_item(ds, index, device, flip=False, normalize_boxes=True):
    import torch
    x, target = ds[index]
    x = x.as_subclass(torch.Tensor).to(device)
    target = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in target.items()}
    if tuple(x.shape) != (6, 1024, 1024):
        raise RuntimeError("Input contract requires RGB3,IR3 square1024")
    if flip:
        x = x.flip(-1)
        target["boxes"] = target["boxes"].clone()
        if not normalize_boxes:
            raise ValueError("Flip only supported for normalized training boxes")
        target["boxes"][:, 0] = 1-target["boxes"][:, 0]
    return x[:3][None], x[3:][None], target
