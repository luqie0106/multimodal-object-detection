"""Stage A: SAM 2.1 box-prompt geometry evidence for frozen H600 candidates.

GT-free. Each image is encoded once; every candidate of every frozen source is a
box prompt on that embedding (identical prompts are decoded once). Only compact
per-candidate statistics are written; masks are discarded on the device.

  python research/sam_geometry_20261212/extract.py --root /home/luqie/projects/mmd \
      --out runs/research/sam-geometry-20261212/evidence --stage probe \
      --checkpoint /path/sam2.1_hiera_large.pt
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

import numpy as np

import common as C


def select_probe(stems, dims, scene, probe):
    """Seeded scene-stratified probe: one image per sampled scene, per resolution stratum."""
    rng = np.random.default_rng(probe["seed"])
    chosen = []
    for key, n in probe["scenes_per_resolution"].items():
        size = tuple(int(v) for v in key.split("x"))
        groups = {}
        for s in stems:
            if tuple(dims[s]) == size:
                groups.setdefault(scene[s], []).append(s)
        names = sorted(groups)
        for i in sorted(rng.choice(len(names), size=min(n, len(names)), replace=False).tolist()):
            group = groups[names[i]]
            chosen.append(group[int(rng.integers(len(group)))])
    order = {s: i for i, s in enumerate(stems)}
    return sorted(chosen, key=order.get)


def mask_stats(logits, low_res, boxes, offset, structure):
    """Compact statistics of thresholded SAM logits; nothing mask-sized leaves the device.

    logits: (B, H, W) original-resolution logits; low_res: (B, 256, 256) native logits;
    boxes: (B, 4) continuous detector xyxy (float64, same device). The mask box uses
    continuous edges: first set column x1, last set column + 1 = x2.
    """
    import torch
    from scipy import ndimage

    B, H, W = logits.shape
    m = logits > 0.0
    area = m.sum((1, 2))
    rows, cols = m.any(2), m.any(1)
    ys = torch.arange(H, device=m.device)
    xs = torch.arange(W, device=m.device)
    y1 = torch.where(rows, ys, H).amin(1)
    y2 = torch.where(rows, ys, -1).amax(1) + 1
    x1 = torch.where(cols, xs, W).amin(1)
    x2 = torch.where(cols, xs, -1).amax(1) + 1
    sam = torch.stack([x1, y1, x2, y2], 1).double()
    sam[area == 0] = float("nan")
    cx, cy = xs.double() + 0.5, ys.double() + 0.5
    in_x = (cx[None] >= boxes[:, 0:1]) & (cx[None] <= boxes[:, 2:3])
    in_y = (cy[None] >= boxes[:, 1:2]) & (cy[None] <= boxes[:, 3:4])
    inside = (m & in_y[:, :, None] & in_x[:, None, :]).sum((1, 2))
    hi = (logits > offset).sum((1, 2)).double()
    lo = (logits > -offset).sum((1, 2)).double()
    stability = torch.where(lo > 0, hi / lo.clamp(min=1), torch.zeros_like(lo))
    native = (low_res > 0).cpu().numpy()
    ncomp = np.zeros(B, np.int16)
    largest = np.full(B, np.nan, np.float32)
    for i, mask in enumerate(native):
        labels, n = ndimage.label(mask, structure=structure)
        ncomp[i] = n
        if n:
            largest[i] = np.bincount(labels.ravel())[1:].max() / mask.sum()
    return {"sam": sam.cpu().numpy(), "area": area.cpu().numpy().astype(np.int64),
            "inside": inside.cpu().numpy().astype(np.int64),
            "stability": stability.cpu().numpy().astype(np.float32), "ncomp": ncomp, "largest": largest}


def empty_fields(n=0):
    return {"sam": np.zeros((n, 4)), "area": np.zeros(n, np.int64), "inside": np.zeros(n, np.int64),
            "stability": np.zeros(n, np.float32), "ncomp": np.zeros(n, np.int16),
            "largest": np.zeros(n, np.float32), "iou_pred": np.zeros(n, np.float32)}


def extract_image(predictor, image, prompts, size, chunk, offset, structure):
    """image: HxWx3 uint8 RGB. prompts: {source: (n, 4) continuous detector xyxy}."""
    import torch

    device = predictor.device
    index, unique = {}, []
    for d in prompts.values():
        for row in d:
            key = tuple(row.tolist())
            if key not in index:
                index[key] = len(unique)
                unique.append(row)
    unique = np.asarray(unique, dtype=np.float64).reshape(-1, 4)
    cuda = device.type == "cuda"
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if cuda else contextlib.nullcontext()
    parts = []
    t0 = time.perf_counter()
    with torch.inference_mode(), autocast:
        predictor.set_image(image)
        sync()
        t1 = time.perf_counter()
        sam_in = C.sam_prompt(unique, size, predictor.model.image_size)
        for start in range(0, len(unique), chunk):
            _, _, _, box = predictor._prep_prompts(None, None, sam_in[start:start + chunk], None, True)
            logits, iou_pred, low_res = predictor._predict(None, None, box, None, multimask_output=False,
                                                           return_logits=True)
            stats = mask_stats(logits[:, 0].float(), low_res[:, 0].float(),
                               torch.as_tensor(unique[start:start + chunk], device=device), offset, structure)
            stats["iou_pred"] = iou_pred[:, 0].float().cpu().numpy()
            parts.append(stats)
        sync()
        t2 = time.perf_counter()
    merged = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]} if parts else empty_fields()
    out = {}
    for name, d in prompts.items():
        idx = np.array([index[tuple(r.tolist())] for r in d], dtype=np.int64)
        out[name] = {"prompt": d, **{k: v[idx] for k, v in merged.items()}}
    return out, {"encode": t1 - t0, "decode": t2 - t1, "prompts": float(len(unique))}


def sam2_commit():
    """Installed sam2 source commit from pip VCS metadata or an editable git checkout."""
    import importlib.metadata as md
    import sam2
    try:
        info = json.loads(md.distribution("SAM-2").read_text("direct_url.json") or "{}")
        if "vcs_info" in info:
            return info["vcs_info"].get("commit_id")
    except md.PackageNotFoundError:
        pass
    try:
        return subprocess.run(["git", "-C", str(Path(sam2.__file__).resolve().parents[1]), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def gpu_guard(path, min_free_gib):
    """Hold the shared next-stage GPU lock and require free memory; never wait or preempt."""
    import fcntl
    import torch
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        raise SystemExit(f"Shared GPU lock is held ({path}); not starting.")
    free, _ = torch.cuda.mem_get_info()
    if free < min_free_gib * 2 ** 30:
        raise SystemExit(f"Only {free / 2 ** 30:.2f} GiB GPU memory free (< {min_free_gib}); not starting.")
    return fd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="repository root holding runs/ and datasets/")
    ap.add_argument("--out", type=Path, required=True, help="evidence directory shared by the probe and full stages")
    ap.add_argument("--stage", choices=("probe", "full"), required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    import torch
    from PIL import Image
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    protocol = C.load_protocol()
    ext = protocol["extraction"]
    root = a.root.resolve()
    out = (a.out if a.out.is_absolute() else root / a.out).resolve()
    _, stems, images, dims, scene, _ = C.h600(root, protocol)
    rows = C.load_sources(root, protocol, stems)
    if a.stage == "probe":
        selected = select_probe(stems, dims, scene, protocol["probe"])
    else:
        probe = out / "stage-probe.json"
        if not probe.exists():
            raise SystemExit("Run and review the probe before the full stage.")
        record = json.loads(probe.read_text(encoding="utf-8"))
        if record["projected_full_s"] > protocol["budget"]["full_gpu_wall_s"]:
            raise SystemExit(f"Probe projects {record['projected_full_s']:.0f}s for H600, above the budget.")
        selected = stems
    device = torch.device(a.device)
    lock = gpu_guard(ext["gpu_lock"], ext["min_free_gib"]) if device.type == "cuda" else None

    commit = sam2_commit()
    if commit is not None and commit != protocol["model"]["commit"]:
        raise SystemExit(f"Installed sam2 commit {commit} differs from the protocol commit.")
    identity = {"protocol_sha256": C.sha(C.PROTOCOL), "extract_sha256": C.sha(__file__),
                "common_sha256": C.sha(C.HERE / "common.py"), "checkpoint_sha256": C.sha(a.checkpoint),
                "sam2_commit": commit, "config": protocol["model"]["config"], "device_type": device.type,
                "precision": "bfloat16-autocast" if device.type == "cuda" else "float32",
                "sources": {n: protocol["sources"][n]["sha256"] for n in C.SOURCES}}
    out.mkdir(parents=True, exist_ok=True)
    config = out / "config.json"
    if config.exists() and json.loads(config.read_text(encoding="utf-8")) != identity:
        raise SystemExit("Evidence directory was produced by a different model, source or code identity.")
    C.write_json(config, identity)

    model = build_sam2(protocol["model"]["config"], str(a.checkpoint), device=str(device))
    predictor = SAM2ImagePredictor(model)
    structure = np.ones((3, 3), int) if ext["component_connectivity"] == 8 else None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    times, reused, prompts, empty = [], 0, 0, {n: 0 for n in C.SOURCES}
    for k, stem in enumerate(selected, 1):
        path = C.evidence_path(out, stem)
        if path.exists():
            reused += 1
            continue
        t = time.perf_counter()
        size = dims[stem]
        with Image.open(images[stem]) as im:
            image = np.asarray(im.convert("RGB"))
        if (image.shape[1], image.shape[0]) != size:
            raise ValueError(f"Image {images[stem]} is {image.shape[1]}x{image.shape[0]}, dimensions.json says {size}")
        boxes = {n: C.to_pixel(rows[n][stem], size) for n in C.SOURCES}
        load = time.perf_counter() - t
        fields, timing = extract_image(predictor, image, boxes, size, ext["chunk"], ext["stability_offset"], structure)
        C.save_evidence(path, size, fields, {"load": load, **timing})
        times.append({"load": load, **timing})
        prompts += int(timing["prompts"])
        for n in C.SOURCES:
            empty[n] += int((fields[n]["area"] == 0).sum())
        if k % 20 == 0:
            print(f"{a.stage} {k}/{len(selected)} {time.perf_counter() - started:.0f}s", flush=True)

    per_image = [t["load"] + t["encode"] + t["decode"] for t in times]
    seconds = statistics.mean(per_image) if per_image else None
    receipt = {
        "stage": a.stage, "stems": list(selected), "images": len(selected), "new": len(times), "reused": reused,
        "unique_prompts_new": prompts, "empty_masks_new": empty,
        "seconds": {k: sum(t[k] for t in times) for k in ("load", "encode", "decode")} if times else None,
        "median_seconds_per_image": statistics.median(per_image) if per_image else None,
        "mean_seconds_per_image": seconds,
        "projected_full_s": seconds * len(stems) if seconds else None,
        "wall_s": time.perf_counter() - started,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == "cuda" else None,
        "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2 ** 30 if device.type == "cuda" else None,
        "torch": torch.__version__, "identity": identity, "gpu_lock_held": lock is not None, "exit_code": 0,
    }
    C.write_json(out / f"stage-{a.stage}.json", receipt)
    print(json.dumps({k: receipt[k] for k in ("stage", "images", "new", "mean_seconds_per_image",
                                               "peak_allocated_gib", "exit_code")}), flush=True)


if __name__ == "__main__":
    main()
