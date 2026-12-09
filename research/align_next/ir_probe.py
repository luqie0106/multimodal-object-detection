"""Scene-disjoint frozen-feature IR information probe. All numerical work runs on tx.

Commands:
  prepare --root /home/luqie/projects/mmd --out runs/research/align-ir-probe-20261208
  run     --root /home/luqie/projects/mmd --out runs/research/align-ir-probe-20261208

The prepare phase is CPU-only. The run phase extracts one frozen RGB detector-backbone feature bank from
Train1400 and performs five-fold, scene-grouped OOF linear probes. It never opens H600/Test1000 imagery.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import resource
import socket
import shutil
import subprocess
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path, PureWindowsPath

for _thread_env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_env] = "2"

import numpy as np

ROOT_DEFAULT = Path("/home/luqie/projects/mmd")
DATA = Path("datasets/Train2000")
TRAIN_MANIFEST = Path(".e02-split/multimodal_train_70.txt")
HOLDOUT_MANIFEST = Path(".e02-split/multimodal_val_30.txt")
SCENES = Path("runs/val/mmd-r4a-scene-reviewed.json")
CLASSES = ["person", "boat", "animal", "seat", "sign", "bicycle", "car", "ball", "light", "garbage can", "uav", "tricycle"]
SEED = 20261208
FOLDS = 5
INPUT_SIZE = 1024  # Inherit the detector's Train1400 input resolution.
ROI_EXPANSIONS = (1.0, 1.25, 1.5)
BOOTSTRAPS = 1000
GPU_SECONDS_CAP = int(os.environ.get("MMD_P1_GPU_SECONDS_CAP", "900"))
GPU_RUN_STARTED = None
ACTIVE_OUT: Path | None = None
EXPERIMENT_ID = "mmd-align-ir-probe-p1-20261208"
FIT_DIAGNOSTICS: list[dict] = []
SHARD_IMAGES = 20
MEM_AVAILABLE_FLOOR_MIB = 6144
MEM_RSS_CEILING_MIB = 4096
SWAP_FREE_FLOOR_MIB = 2048
PSI_AVG10_CEILING = 1.0
MEAN = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
STD = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha_json(value) -> str:
    # Normalize JSON object keys first: integer class IDs become strings on disk, changing sort order otherwise.
    normalized = json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
    return hashlib.sha256(json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def update_status(status: str, stage: str, reason: str | None = None, **extra) -> None:
    if ACTIVE_OUT is None:
        return
    payload = {"experiment": EXPERIMENT_ID, "status": status, "stage": stage,
               "reason": reason, "unix": time.time(), **extra}
    write_json(ACTIVE_OUT / "status.json", payload)


def image_stem(line: str) -> str:
    return Path(PureWindowsPath(line.strip()).name).stem


def read_names(path: Path) -> list[str]:
    return [image_stem(x) for x in path.read_text(encoding="utf-8-sig").splitlines() if x.strip()]


def read_labels(path: Path, width: int, height: int) -> tuple[list[dict], int, int]:
    boxes = []
    clipped_count = dropped_count = 0
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) < 5:
            raise ValueError(f"Malformed YOLO label {path}:{line_no}")
        cls, cx, cy, bw, bh = int(float(fields[0])), *map(float, fields[1:5])
        if cls < 0 or cls >= len(CLASSES) or not all(math.isfinite(v) for v in (cx, cy, bw, bh)):
            raise ValueError(f"Invalid class/coordinates {path}:{line_no}")
        if bw <= 0 or bh <= 0:
            raise ValueError(f"Non-positive YOLO box {path}:{line_no}")
        raw = [(cx - bw / 2) * width, (cy - bh / 2) * height,
               (cx + bw / 2) * width, (cy + bh / 2) * height]
        x1, y1 = max(0.0, raw[0]), max(0.0, raw[1])
        x2, y2 = min(float(width), raw[2]), min(float(height), raw[3])
        clipped = [x1, y1, x2, y2] != raw
        clipped_count += int(clipped)
        if x2 <= x1 or y2 <= y1:
            dropped_count += 1
            continue
        area_sqrt_1024 = math.sqrt(((x2 - x1) / width) * ((y2 - y1) / height)) * 1024
        boxes.append({"class_id": cls, "xyxy": [x1, y1, x2, y2],
                      "sqrt_area_1024": area_sqrt_1024, "was_clipped": clipped})
    return boxes, clipped_count, dropped_count


def exact_content_group(root: Path, paths: list[Path], scene_map: dict[str, str]) -> dict[str, str]:
    """Map every stem to a union-find group over reviewed scene IDs and exact duplicate RGB/IR assets."""
    parents: dict[str, str] = {}

    def find(x):
        parents.setdefault(x, x)
        while parents[x] != x:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parents[max(ra, rb)] = min(ra, rb)

    seen: dict[str, str] = {}
    for p in paths:
        stem = p.stem
        if stem not in scene_map or not scene_map[stem]:
            raise RuntimeError(f"Missing reviewed scene assignment for Train1400 image {stem}")
        base = str(scene_map[stem])
        find(base)
        union(base, f"scene:{base}")
        for modality in ("visible", "infrared"):
            q = p.parent.parent / modality / p.name
            digest = sha_file(q)
            key = f"asset:{digest}"
            union(base, key)
            if digest in seen:
                union(base, seen[digest])
            else:
                seen[digest] = base
    return {p.stem: find(str(scene_map[p.stem])) for p in paths}


def prepare(a) -> dict:
    root, out = a.root.resolve(strict=True), a.out.resolve()
    if out.exists():
        if (out / "plan.json").exists():
            raise FileExistsError(f"Refusing to overwrite an existing frozen plan: {out / 'plan.json'}")
        if not (out / "failure.json").exists():
            raise FileExistsError(f"Refusing to reuse unrelated output directory: {out}")
        attempts = out / "attempts"
        attempts.mkdir(parents=True, exist_ok=True)
        attempt_no = 1
        while (attempts / f"prepare-{attempt_no:02d}").exists():
            attempt_no += 1
        attempt = attempts / f"prepare-{attempt_no:02d}"
        attempt.mkdir(parents=True, exist_ok=False)
        for name in ("failure.json", "status.json", "exit_code.txt"):
            path = out / name
            if path.exists():
                shutil.copy2(path, attempt / name)
    visible, infrared, labels_dir = root / DATA / "visible", root / DATA / "infrared", root / DATA / "labels"
    train_list, hold_list = read_names(root / TRAIN_MANIFEST), read_names(root / HOLDOUT_MANIFEST)
    if len(train_list) != 1400 or len(set(train_list)) != 1400:
        raise RuntimeError(f"Train split must contain 1400 unique images; got {len(train_list)} / {len(set(train_list))}")
    if set(train_list) & set(hold_list):
        raise RuntimeError("Train1400 overlaps the held-out filename manifest")
    scene_map = json.loads((root / SCENES).read_text(encoding="utf-8"))["scene_groups"]
    train_paths = [visible / f"{stem}.jpg" for stem in train_list]
    # Dataset assets may use another image extension; resolve by exact stem, without broad directory traversal.
    for i, p in enumerate(train_paths):
        if not p.is_file():
            candidates = [q for q in visible.glob(f"{train_list[i]}.*") if q.is_file()]
            if len(candidates) != 1:
                raise FileNotFoundError(f"Expected one visible asset for {train_list[i]}, found {len(candidates)}")
            train_paths[i] = candidates[0]
    for stem, rgb_path in zip(train_list, train_paths):
        q = infrared / rgb_path.name
        if not q.is_file():
            raise FileNotFoundError(q)
        if stem not in scene_map:
            raise RuntimeError(f"Missing scene assignment for {stem}")
    groups = exact_content_group(root, train_paths, scene_map)

    from PIL import Image
    records = []
    hash_rows = {}
    for idx, (stem, rgb_path) in enumerate(zip(train_list, train_paths)):
        ir_path = infrared / rgb_path.name
        with Image.open(rgb_path) as im:
            width, height = im.size
        with Image.open(ir_path) as im:
            if im.size != (width, height):
                raise ValueError(f"RGB/IR resolution mismatch for {stem}: {(width, height)} vs {im.size}")
        label_path = labels_dir / f"{stem}.txt"
        boxes, clipped_count, dropped_count = read_labels(label_path, width, height)
        records.append({"index": idx, "stem": stem, "name": rgb_path.name,
                        "scene": str(scene_map[stem]), "group": groups[stem],
                        "width": width, "height": height, "boxes": boxes,
                        "clipped_annotations": clipped_count, "fully_outside_annotations_dropped": dropped_count,
                        "rgb_sha256": sha_file(rgb_path), "ir_sha256": sha_file(ir_path),
                        "label_sha256": sha_file(label_path)})
        hash_rows[stem] = dict(rgb=records[-1]["rgb_sha256"], ir=records[-1]["ir_sha256"], label=records[-1]["label_sha256"])

    try:
        from sklearn.model_selection import GroupKFold
    except ImportError as e:
        raise RuntimeError("scikit-learn is required from the existing tx environment; do not install it for this study") from e
    group_ids = np.asarray([r["group"] for r in records])
    indices = np.arange(len(records))
    split_rows = []
    valid_fold = np.full(len(records), -1, dtype=np.int16)
    for fold, (tr, va) in enumerate(GroupKFold(n_splits=FOLDS).split(indices, groups=group_ids)):
        train_ids, valid_ids = set(tr.tolist()), set(va.tolist())
        train_groups = {records[i]["group"] for i in train_ids}
        valid_groups = {records[i]["group"] for i in valid_ids}
        if train_groups & valid_groups:
            raise RuntimeError(f"Fold {fold} leaks scene/exact-duplicate groups")
        train_classes = {b["class_id"] for i in train_ids for b in records[i]["boxes"]}
        valid_classes = {b["class_id"] for i in valid_ids for b in records[i]["boxes"]}
        split_rows.append({"fold": fold, "train_image_indices": sorted(train_ids), "valid_image_indices": sorted(valid_ids),
                           "train_scenes": sorted(train_groups), "valid_scenes": sorted(valid_groups),
                           "train_classes": sorted(train_classes), "valid_classes": sorted(valid_classes)})
        valid_fold[va] = fold
    if np.any(valid_fold < 0):
        raise RuntimeError("Some Train1400 images were not assigned to a validation fold")
    for rec in records:
        rec["valid_fold"] = int(valid_fold[rec["index"]])
    donor_rng = random.Random(SEED)
    donor_assignment = []
    for rec in records:
        choices = [other["index"] for other in records
                   if other["valid_fold"] == rec["valid_fold"] and other["group"] != rec["group"]]
        if not choices:
            raise RuntimeError(f"No same-fold cross-scene IR donor available for {rec['stem']}")
        donor_assignment.append(donor_rng.choice(choices))
    if any(records[i]["group"] == records[j]["group"] or records[i]["valid_fold"] != records[j]["valid_fold"]
           for i, j in enumerate(donor_assignment)):
        raise RuntimeError("Shuffled IR donors cross a scene or outer-fold boundary")
    missing = {f["fold"]: sorted(set(range(12)) - set(f["train_classes"])) for f in split_rows}
    if any(missing.values()):
        raise RuntimeError(f"At least one training fold misses a class; probe is not estimable: {missing}")

    out.mkdir(parents=True, exist_ok=True)
    update_status("running", "cpu_prepare", "building_scene_folds")
    input_paths = [root / TRAIN_MANIFEST, root / HOLDOUT_MANIFEST, root / SCENES]
    input_paths.extend(p for r in records for p in (visible / r["name"], infrared / r["name"], labels_dir / f"{r['stem']}.txt"))
    plan = {"schema": "mmd-align-ir-probe-plan-v1", "created_unix": time.time(), "root": str(root),
            "scope": "Train1400 only; heldout manifest filenames read for split audit only; no H600/Test1000 pixels/labels/predictions",
            "protocol": {"seed": SEED, "folds": FOLDS, "group": "reviewed scene ID, unioned across exact duplicate RGB/IR asset hashes",
                         "input_size": INPUT_SIZE, "roi_expansions": list(ROI_EXPANSIONS),
                         "background": "one deterministic size/aspect-matched random ROI per positive (max 10/image), IoU < .05 to every GT",
                         "binary": "object vs background; ROI feature fixed; balanced linear logistic regression",
                         "class": "12-way GT ROI classification; macro accuracy/F1; fixed L2 logistic regression SGD alpha=1e-4, max_iter=500",
                         "difficulty": "OOF RGB-only maximum predicted class probability bottom quartile, label-independent selection",
                         "small": "sqrt GT area at 1024 input < 32 pixels",
                         "control": "same coefficient count as RGB+IR: ROI RGB DINO feature concatenated with full-image global RGB DINO pooling",
                         "ir": "PIL RGB conversion, unit range, ImageNet normalization; zero is raw black then ImageNet normalization; shuffle donor from a different scene in the same outer fold",
                         "bootstrap": f"paired scene-cluster percentile bootstrap, {BOOTSTRAPS} draws, seed {SEED}",
                         "spatial_sensitivity": "same GT boxes expanded about center by 1.0x/1.25x/1.5x and clipped; compare all modalities at each crop; ROI grid uses patch-center correction",
                         "gpu_cap_seconds": GPU_SECONDS_CAP},
            "sources": {str(p.relative_to(root)): sha_file(p) for p in input_paths},
            "inputs": {"train_images": len(records), "unique_scene_groups": len(set(group_ids.tolist())),
                       "reviewed_scenes": len({r["scene"] for r in records}),
                       "objects_by_class": dict(sorted(Counter(b["class_id"] for r in records for b in r["boxes"]).items())),
                       "exact_duplicate_scene_unions": len(set(r["scene"] for r in records)) - len(set(group_ids.tolist())),
                       "clipped_annotations": sum(r["clipped_annotations"] for r in records),
                       "fully_outside_annotations_dropped": sum(r["fully_outside_annotations_dropped"] for r in records),
                       "heldout_filename_overlap": 0, "labelled_objects": sum(len(r["boxes"]) for r in records)},
            "folds": split_rows, "records": records, "donor_assignment": donor_assignment, "hashes": hash_rows}
    plan["plan_sha256"] = sha_json(plan)
    write_json(out / "plan.json", plan)
    (out / "prepare.exit_code.txt").write_text("0\n")
    return {"out": str(out), "plan_sha256": plan["plan_sha256"], **plan["inputs"],
            "fold_summary": [{k: len(f[k]) for k in ("train_image_indices", "valid_image_indices", "train_scenes", "valid_scenes")} for f in split_rows]}


def memory_snapshot() -> dict:
    data = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(("MemAvailable:", "SwapFree:", "SwapTotal:")):
            name, value, *_ = line.split()
            data[name.rstrip(":")] = int(value) // 1024
    try:
        data["memory_psi"] = {k: float(v) for k, v in (x.split("=") for x in Path("/proc/pressure/memory").read_text().splitlines()[0].split()[1:])}
    except Exception:
        data["memory_psi"] = {}
    return data


def process_rss_mib() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) // 1024
    return 0


def trim_process_memory() -> None:
    import ctypes
    import gc
    gc.collect()
    try:
        ctypes.CDLL(None).malloc_trim(0)
    except (AttributeError, OSError):
        pass


def enforce_memory_guard(rss_mib: int, mem: dict, stage: str) -> None:
    psi = mem.get("memory_psi", {}).get("avg10", 0.0)
    swap_free = mem.get("SwapFree", 0)
    if (rss_mib > MEM_RSS_CEILING_MIB or mem.get("MemAvailable", 0) < MEM_AVAILABLE_FLOOR_MIB or
            swap_free < SWAP_FREE_FLOOR_MIB or psi > PSI_AVG10_CEILING):
        raise MemoryError(f"P1 host resource guard stopped at {stage}: rss={rss_mib}MiB, mem={mem}")


def gpu_snapshot() -> dict:
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw", "--format=csv,noheader,nounits"], text=True)
    rows = []
    for line in out.splitlines():
        name, util, used, total, power = [x.strip() for x in line.split(",", 4)]
        number = lambda value, cast: None if value in ("N/A", "[Not Supported]") else cast(value)
        rows.append({"name": name, "utilization_percent": number(util, int), "memory_used_mib": number(used, int),
                     "memory_total_mib": number(total, int), "power_w": number(power, float)})
    try:
        apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except subprocess.CalledProcessError:
        apps = ""
    return {"gpus": rows, "compute_apps": [line.strip() for line in apps.splitlines() if line.strip()]}


def expanded_boxes(boxes: np.ndarray, factor: float, width: float, height: float) -> np.ndarray:
    center = (boxes[:, :2] + boxes[:, 2:]) / 2
    half = (boxes[:, 2:] - boxes[:, :2]) * (factor / 2)
    out = np.concatenate((center - half, center + half), axis=1)
    out[:, (0, 2)] = np.clip(out[:, (0, 2)], 0, width)
    out[:, (1, 3)] = np.clip(out[:, (1, 3)], 0, height)
    return out.astype(np.float32)


def generate_backgrounds(record: dict, seed: int) -> list[dict]:
    w, h = INPUT_SIZE, INPUT_SIZE
    gt = np.asarray([b["xyxy"] for b in record["boxes"]], dtype=np.float32).reshape(-1, 4)
    sx, sy = INPUT_SIZE / record["width"], INPUT_SIZE / record["height"]
    gt[:, [0, 2]] *= sx
    gt[:, [1, 3]] *= sy
    rng = random.Random(seed + int(record["index"]))
    negatives = []
    max_n = min(len(gt), 10)
    if len(gt) == 0:
        max_n = 0
    for i in range(max_n):
        ref = gt[i]
        raw_bw, raw_bh = float(ref[2] - ref[0]), float(ref[3] - ref[1])
        bw = max(1.0, min(w, raw_bw))
        bh = max(1.0, min(h, raw_bh))
        accepted = None
        for _ in range(256):
            x1 = rng.uniform(0, max(0.0, w - bw))
            y1 = rng.uniform(0, max(0.0, h - bh))
            candidate = np.asarray([x1, y1, x1 + bw, y1 + bh], dtype=np.float32)
            if not len(gt) or float(iou_one(candidate, gt).max()) < 0.05:
                accepted = candidate
                break
        if accepted is not None:
            negatives.append({"kind": "background", "class_id": -1, "xyxy_probe": accepted.tolist(),
                              "sqrt_area_1024": math.sqrt(float(bw * bh)) * 1024 / INPUT_SIZE,
                              "source_box": i, "size_clamped_to_1px": bool(raw_bw < 1.0 or raw_bh < 1.0)})
    return negatives


def iou_one(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if not len(boxes):
        return np.zeros(0, dtype=np.float32)
    lt = np.maximum(box[:2], boxes[:, :2])
    rb = np.minimum(box[2:], boxes[:, 2:])
    inter = np.maximum(0, rb[:, 0] - lt[:, 0]) * np.maximum(0, rb[:, 1] - lt[:, 1])
    area = np.maximum(0, box[2] - box[0]) * np.maximum(0, box[3] - box[1])
    other = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area + other - inter, 1e-6)


def image_tensor(path: Path, torch):
    from PIL import Image
    with Image.open(path) as im:
        rgb = im.convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BICUBIC)
        arr = np.asarray(rgb, dtype=np.float32).copy() / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def roi_pool(features: list, boxes: np.ndarray, torch) -> np.ndarray:
    """Sample 3x3 points inside each ROI at each DINO depth, then average tap features."""
    if not len(boxes):
        return np.empty((0, int(features[0].shape[1])), dtype=np.float32)
    pooled = []
    h0 = w0 = INPUT_SIZE
    for fmap in features:
        fmap = fmap.float()
        fh, fw = fmap.shape[-2:]
        box = torch.as_tensor(boxes, dtype=torch.float32, device=fmap.device)
        q = (torch.arange(3, dtype=torch.float32, device=fmap.device) + 0.5) / 3
        xs = box[:, 0, None] + (box[:, 2] - box[:, 0])[:, None] * q[None]
        ys = box[:, 1, None] + (box[:, 3] - box[:, 1])[:, None] * q[None]
        xx = xs[:, None, :].expand(-1, 3, -1).reshape(len(box), 9) * (fw / w0)
        yy = ys[:, :, None].expand(-1, -1, 3).reshape(len(box), 9) * (fh / h0)
        gx = 2 * xx / max(fw - 1, 1) - 1
        gy = 2 * yy / max(fh - 1, 1) - 1
        grid = torch.stack((gx, gy), dim=-1).view(1, len(box), 9, 2)
        sampled = torch.nn.functional.grid_sample(fmap, grid, mode="bilinear", padding_mode="border", align_corners=True)
        values = sampled[0].mean(dim=-1).transpose(0, 1)
        pooled.append(values.float().cpu().numpy())
    if any(x.shape[1] != pooled[0].shape[1] for x in pooled):
        raise RuntimeError("DINOv3 tap feature dimensions differ")
    return np.mean(np.stack(pooled, axis=0), axis=0).astype(np.float32, copy=False)


def build_model(root: Path, out: Path, torch, device):
    import research.rpsb_train as T
    args = argparse.Namespace(workers=0, smoke_images=8)
    _, _, ctx = T.build_data(root, out, args)
    config = ctx["config"]
    # T.build_data stages the exact source tree before importing engine modules.
    from engine.backbone.dinov3.vision_transformer import DinoVisionTransformer
    from safetensors import safe_open
    recipe_path = root / "mmd_r28_deimv2_x.json"
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    init = recipe["initialization"]
    weights_path = root / init["path"]
    if not weights_path.is_file() or sha_file(weights_path) != init["sha256"]:
        raise RuntimeError("Pinned external COCO DINOv3 checkpoint is missing or fails its recorded hash")
    model_cfg = config["DINOv3STAs"]
    trunk = DinoVisionTransformer(name=model_cfg["name"])
    prefix = "backbone.dinov3."
    pretrained = {}
    with safe_open(str(weights_path), framework="pt", device="cpu") as checkpoint:
        for key in checkpoint.keys():
            if key.startswith(prefix):
                pretrained[key[len(prefix):]] = checkpoint.get_tensor(key)
    load_result = trunk.load_state_dict(pretrained, strict=True)
    if load_result.missing_keys or load_result.unexpected_keys:
        raise RuntimeError(f"Pinned COCO DINOv3 strict load mismatch: {load_result}")
    trunk.eval().to(device).requires_grad_(False)
    patch_size = int(trunk.patch_embed.patch_size[0])
    if INPUT_SIZE % patch_size:
        raise RuntimeError(f"Probe input {INPUT_SIZE} is not divisible by frozen DINOv3 patch size {patch_size}")
    taps = tuple(int(i) for i in config["DINOv3STAs"]["interaction_indexes"])
    return trunk, {"weights_path": str(init["path"]), "weights_sha256": sha_file(weights_path),
                   "weights_source_url": init.get("url"), "weights_revision": init.get("revision"),
                   "recipe_sha256": sha_file(recipe_path), "trunk_name": model_cfg["name"],
                   "dino_tap_indices": list(taps), "patch_size": patch_size,
                   "requires_grad_all_false": not any(p.requires_grad for p in trunk.parameters()),
                   "initialized_from_external_COCO_checkpoint_without_MMD_or_RPSB_state": True}


def dino_taps(trunk, x, tap_indices: tuple[int, ...]):
    """Run only the frozen DINOv3 transformer; excludes every MMD-trained STA/FPN/convolution/norm."""
    import torch
    patch = trunk.patch_embed(x)
    b, gh, gw, _ = patch.shape
    tokens = torch.cat(((trunk.cls_token + 0 * trunk.mask_token).expand(b, -1, -1),
                        trunk.storage_tokens.expand(b, -1, -1), patch.flatten(1, 2)), dim=1)
    rope = trunk.rope_embed(H=gh, W=gw) if trunk.rope_embed is not None else None
    tap_set = set(tap_indices)
    taps = []
    for i, block in enumerate(trunk.blocks):
        tokens = block(tokens, rope)
        if i in tap_set:
            z = trunk.norm(tokens)[:, trunk.n_storage_tokens + 1:]
            z = z.reshape(b, gh, gw, -1).permute(0, 3, 1, 2).contiguous()
            taps.append(z)
    if len(taps) != len(tap_indices):
        raise RuntimeError(f"Expected {len(tap_indices)} DINOv3 taps, got {len(taps)}")
    return taps


def feature_extract(a, plan: dict) -> dict:
    global GPU_RUN_STARTED
    import torch
    root, out = Path(plan["root"]), a.out.resolve()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable on tx")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    before = gpu_snapshot()
    if any(x["memory_used_mib"] is None or x["memory_used_mib"] > 1024 for x in before["gpus"]) or before["compute_apps"]:
        raise RuntimeError(f"GPU must be idle before probe: {before}")
    gpu_started = time.time()
    GPU_RUN_STARTED = gpu_started
    backbone, model_receipt = build_model(root, out, torch, device)
    records = plan["records"]
    shard_dir = out / "feature_shards"
    shard_dir.mkdir(exist_ok=True)
    visible, infrared = root / DATA / "visible", root / DATA / "infrared"
    donors = plan["donor_assignment"]
    if any(records[i]["group"] == records[j]["group"] or records[i]["valid_fold"] != records[j]["valid_fold"]
           for i, j in enumerate(donors)):
        raise RuntimeError("Cross-scene, same-fold donor assignment failed")

    # All sample/box geometry is fixed on CPU before any feature or label-dependent fitting.
    samples = []
    per_image: dict[int, list[int]] = defaultdict(list)
    for rec in records:
        wscale, hscale = INPUT_SIZE / rec["width"], INPUT_SIZE / rec["height"]
        for gi, b in enumerate(rec["boxes"]):
            box = np.asarray(b["xyxy"], dtype=np.float32)
            box[[0, 2]] *= wscale
            box[[1, 3]] *= hscale
            row = {"sample_id": len(samples), "image_index": rec["index"], "stem": rec["stem"], "scene": rec["group"],
                   "kind": "object", "class_id": int(b["class_id"]), "sqrt_area_1024": float(b["sqrt_area_1024"]),
                   "xyxy_probe": box.tolist(), "gt_index": gi}
            samples.append(row)
            per_image[rec["index"]].append(row["sample_id"])
        for neg in generate_backgrounds(rec, SEED):
            row = {"sample_id": len(samples), "image_index": rec["index"], "stem": rec["stem"], "scene": rec["group"],
                   **neg}
            samples.append(row)
            per_image[rec["index"]].append(row["sample_id"])
    if not any(r["kind"] == "background" for r in samples):
        raise RuntimeError("No background ROIs were generated")

    taps = tuple(model_receipt["dino_tap_indices"])
    # Image-level zero-normalized activation map, reused for every target ROI.
    zero = (torch.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=torch.float32, device=device) -
            torch.tensor(MEAN, device=device).view(1, 3, 1, 1)) / torch.tensor(STD, device=device).view(1, 3, 1, 1)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        zero_maps = dino_taps(backbone, zero, taps)
    setup_elapsed = time.time() - gpu_started

    feat: dict[str, dict[str, list[np.ndarray]]] = {
        str(factor): {k: [] for k in ("rgb_roi", "ir_roi", "shuffle_roi", "zero_roi", "rgb_global")}
        for factor in ROI_EXPANSIONS}
    done = 0
    reused = 0
    shard_rows = []
    stat = {"gpu_seconds_cap": GPU_SECONDS_CAP, "gpu_started_unix": gpu_started, "gpu_before": before,
            "torch_cuda_peak_allocated_mib": 0, "torch_cuda_peak_reserved_mib": 0}
    # One target image -> three 1024px inputs; conservative memory on the tx GPU.
    target_batch = 1
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    def norm(t):
        return (t.to(device) - mean) / std

    write_json(out / "samples.json", {"rows": samples, "donor_indices": donors,
        "donor_group_mismatch_all": True, "donor_same_fold_all": True})
    feature_identity = {"plan_sha256": plan["plan_sha256"], "model": model_receipt,
                        "input_size": INPUT_SIZE, "roi_expansions": list(ROI_EXPANSIONS),
                        "samples_sha256": sha_file(out / "samples.json"),
                        "precision": "BF16 autocast; FP32 ROI, unchanged roi_pool/dino_taps"}
    # Resume accepts only complete, hash-bound shards with exact frozen sample order.
    reusable = {}
    for begin in range(0, len(records), SHARD_IMAGES):
        end = min(begin + SHARD_IMAGES, len(records))
        receipt_path = shard_dir / f"{begin:04d}-{end:04d}.json"
        if receipt_path.exists():
            row = json.loads(receipt_path.read_text())
            path = shard_dir / row["file"]
            expected_rows = [sid for idx in range(begin, end) for sid in per_image[idx]]
            if row["identity"] != feature_identity or row["sample_ids"] != expected_rows or sha_file(path) != row["sha256"]:
                raise RuntimeError(f"Feature shard identity/hash differs: {receipt_path}")
            with np.load(path, allow_pickle=False) as arrays:
                if set(arrays.files) != {f"{f}__{k}" for f,g in feat.items() for k in g}:
                    raise RuntimeError(f"Feature shard keys differ: {path}")
                for key in arrays.files:
                    arr = arrays[key]
                    if arr.shape != (len(expected_rows), backbone.embed_dim) or arr.dtype != np.float32 or not np.isfinite(arr).all():
                        raise RuntimeError(f"Invalid shard array: {path} {key}")
                    del arr
            reusable[begin] = row
    for start in range(0, len(records), target_batch):
        begin = start // SHARD_IMAGES * SHARD_IMAGES
        if begin in reusable:
            done += 1
            reused += 1
            if start == begin:
                shard_rows.append(reusable[begin])
            continue
        if time.time() - gpu_started > GPU_SECONDS_CAP:
            raise TimeoutError(f"P1 IR probe reached {GPU_SECONDS_CAP}s GPU wall cap before feature extraction completed")
        chunk = records[start:start + target_batch]
        inputs, layout = [], []
        for local, rec in enumerate(chunk):
            idx = rec["index"]
            donor = records[donors[idx]]
            inputs.extend((image_tensor(visible / rec["name"], torch),
                           image_tensor(infrared / rec["name"], torch),
                           image_tensor(infrared / donor["name"], torch)))
            layout.append((idx, local * 3, local * 3 + 1, local * 3 + 2))
        batch = norm(torch.stack(inputs))
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            maps = dino_taps(backbone, batch, taps)
        for idx, rgb_i, ir_i, shuffle_i in layout:
            rec = records[idx]
            row_ids = per_image[idx]
            base_boxes = np.asarray([samples[j]["xyxy_probe"] for j in row_ids], dtype=np.float32).reshape(-1, 4)
            rgb_global = np.mean(np.stack([x[rgb_i].mean(dim=(-2, -1)).float().cpu().numpy() for x in maps]), axis=0).astype(np.float32)
            for factor in ROI_EXPANSIONS:
                boxes_for_factor = base_boxes.copy()
                if factor != 1.0:
                    obj_rows = [k for k, sid in enumerate(row_ids) if samples[sid]["kind"] == "object"]
                    if obj_rows:
                        boxes_for_factor[obj_rows] = expanded_boxes(base_boxes[obj_rows], factor, INPUT_SIZE, INPUT_SIZE)
                pooled = {"rgb_roi": roi_pool([x[rgb_i:rgb_i + 1] for x in maps], boxes_for_factor, torch),
                          "ir_roi": roi_pool([x[ir_i:ir_i + 1] for x in maps], boxes_for_factor, torch),
                          "shuffle_roi": roi_pool([x[shuffle_i:shuffle_i + 1] for x in maps], boxes_for_factor, torch),
                          "zero_roi": roi_pool(zero_maps, boxes_for_factor, torch)}
                pooled["rgb_global"] = np.broadcast_to(rgb_global[None], (len(row_ids), len(rgb_global))).copy()
                for key in feat[str(factor)]:
                    feat[str(factor)][key].append(pooled[key])
        # No dense tap, input or per-image pooled tensor crosses a batch boundary.
        del maps, batch, inputs, pooled, rgb_global
        done += len(chunk)
        if done % SHARD_IMAGES == 0 or done == len(records):
            end = done
            path = shard_dir / f"{begin:04d}-{end:04d}.npz"
            tmp = path.with_suffix(".npz.tmp")
            arrays = {f"{f}__{k}": np.concatenate(parts, axis=0) for f,g in feat.items() for k,parts in g.items()}
            with tmp.open("wb") as stream:
                np.savez(stream, **arrays)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp, path)
            row = {"identity": feature_identity, "file": path.name, "sha256": sha_file(path),
                   "start_image": begin, "end_image": end,
                   "sample_ids": [sid for idx in range(begin,end) for sid in per_image[idx]],
                   "shapes": {k: list(v.shape) for k,v in arrays.items()}}
            write_json(path.with_suffix(".json"), row)
            shard_rows.append(row)
            for group in feat.values():
                for parts in group.values():
                    parts.clear()
            del arrays
            trim_process_memory()
            enforce_memory_guard(process_rss_mib(), memory_snapshot(), f"shard-{end}")
        if done <= 8 or done % 20 == 0 or done == len(records):
            torch.cuda.synchronize()
            stat.update({"images_done": done, "total_images": len(records), "elapsed_seconds": time.time() - gpu_started,
                         "gpu": gpu_snapshot(), "memory": memory_snapshot(), "rss_mib": process_rss_mib(), "reused_images": reused,
                         "torch_cuda_peak_allocated_mib": int(torch.cuda.max_memory_allocated() / 2**20),
                         "torch_cuda_peak_reserved_mib": int(torch.cuda.max_memory_reserved() / 2**20)})
            write_json(out / "progress.json", stat)
            update_status("running", "feature_extract", "frozen_dino_features", images_done=done,
                          total_images=len(records), gpu_seconds=stat["elapsed_seconds"])
            # Bounded 8-image timing estimate prevents starting work that cannot finish inside the P1 GPU cap.
            if done - reused == 8:
                stable_rate = (time.time() - gpu_started - setup_elapsed) / (done - reused)
                estimate = setup_elapsed + stable_rate * (len(records) - reused) + 30.0  # reserve CPU npz/write/release time while GPU remains resident
                stat["pilot_images"] = done
                stat["estimated_total_gpu_seconds"] = estimate
                write_json(out / "progress.json", stat)
                if estimate > GPU_SECONDS_CAP:
                    raise TimeoutError(f"1024px pilot estimates {estimate:.1f}s, above the {GPU_SECONDS_CAP}s P1 GPU cap")

    torch.cuda.synchronize()
    stat["image_forward_count"] = 1 + 3 * len(records)
    stat["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    shard_rows.sort(key=lambda row: row["start_image"])
    write_json(out / "feature_manifest.json", {"identity": feature_identity, "shards": shard_rows,
               "sample_rows": len(samples), "images": len(records)})
    import gc
    del zero_maps, zero, backbone, mean, std
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    stat["gpu_after_release"] = gpu_snapshot()
    stat["gpu_seconds"] = time.time() - gpu_started
    stat["gpu_elapsed_wall_seconds"] = stat["gpu_seconds"]
    stat["precision"] = "BF16 autocast on frozen float32 DINOv3; ROI pooled vectors stored as float32"
    stat["setup_seconds_including_weight_load_and_zero_control"] = setup_elapsed
    if any(x["memory_used_mib"] is None or x["memory_used_mib"] > 1024 for x in stat["gpu_after_release"]["gpus"]):
        raise RuntimeError(f"CUDA memory remained above 1024MiB before CPU fitting: {stat['gpu_after_release']}")
    if stat["gpu_seconds"] > GPU_SECONDS_CAP:
        raise TimeoutError(f"P1 feature export and CUDA release exceeded {GPU_SECONDS_CAP}s: {stat['gpu_seconds']:.1f}s")
    write_json(out / "feature_receipt.json", {"schema": "mmd-align-ir-probe-features-v1", "plan_sha256": plan["plan_sha256"],
        "script_sha256": sha_file(Path(__file__)), "model": model_receipt,
        "extractor": "pure frozen DINOv3 trunk and three intermediate taps only; excludes MMD-trained STA/FPN/convs/norms",
        "input_size": INPUT_SIZE, "roi_expansions": list(ROI_EXPANSIONS), "conditions": ["rgb", "ir", "rgb_real", "rgb_shuffle", "rgb_zero", "rgb_capacity_control"],
        "sample_rows": len(samples), "objects": sum(r["kind"] == "object" for r in samples),
        "backgrounds": sum(r["kind"] == "background" for r in samples), "stats": stat,
        "feature_manifest_sha256": sha_file(out / "feature_manifest.json"), "reused_images": reused, "samples_sha256": sha_file(out / "samples.json")})
    return {"gpu_seconds": stat["gpu_seconds"], "peak_allocated_mib": stat["torch_cuda_peak_allocated_mib"],
            "peak_reserved_mib": stat["torch_cuda_peak_reserved_mib"], "sample_rows": len(samples)}


def fit_oof(features: np.ndarray, labels: np.ndarray, images: np.ndarray, folds: list[dict], metric: str,
            status_phase: str = "probe_fit", condition: str = "unknown"):
    import warnings
    from sklearn.linear_model import SGDClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.exceptions import ConvergenceWarning
    n = len(labels)
    if features.shape[0] != n:
        raise ValueError("feature/label row count mismatch")
    if metric == "binary":
        oof = np.full(n, np.nan, dtype=np.float64)
    else:
        oof = np.full((n, 12), np.nan, dtype=np.float64)
    for fold in folds:
        update_status("running", f"{status_phase}-{metric}-fold-{fold['fold']}", "scene_disjoint_oof")
        train_img = set(fold["train_image_indices"])
        valid_img = set(fold["valid_image_indices"])
        tr = np.asarray([i for i, image in enumerate(images) if int(image) in train_img], dtype=np.int64)
        va = np.asarray([i for i, image in enumerate(images) if int(image) in valid_img], dtype=np.int64)
        if len(np.unique(labels[tr])) < (2 if metric == "binary" else 12):
            raise RuntimeError(f"Fold {fold['fold']} training classes insufficient for {metric} probe")
        scaler = StandardScaler()
        xtr = scaler.fit_transform(features[tr])
        xva = scaler.transform(features[va])
        model = SGDClassifier(loss="log_loss", penalty="l2", alpha=1e-4, max_iter=500, tol=1e-3,
                              class_weight="balanced", random_state=SEED + int(fold["fold"]))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(xtr, labels[tr])
        conv = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
        n_iter = int(np.max(np.asarray(model.n_iter_)))
        FIT_DIAGNOSTICS.append({"metric": metric, "roi_factor": status_phase.removeprefix("roi-"),
            "condition": condition, "fold": int(fold["fold"]), "n_iter": n_iter, "max_iter": 500,
            "convergence_warning": bool(conv), "warning_messages": [str(w.message) for w in conv],
            "converged": bool(not conv and n_iter < 500)})
        if metric == "binary":
            oof[va] = model.predict_proba(xva)[:, list(model.classes_).index(1)]
        else:
            # sklearn's OvR log-loss probabilities normalize sigmoids. When all
            # 12 margins are very negative, every sigmoid can underflow to zero.
            # Evaluate that SAME normalization in log space only for affected rows.
            with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
                proba = model.predict_proba(xva)
            underflow = ~np.isfinite(proba).all(axis=1)
            FIT_DIAGNOSTICS[-1]["ovr_probability_underflow_rows"] = int(underflow.sum())
            if underflow.any():
                from scipy.special import log_expit, logsumexp
                margins = model.decision_function(xva[underflow])
                if not np.isfinite(margins).all():
                    raise RuntimeError("Non-finite fitted classifier margins")
                logp = log_expit(margins)
                proba[underflow] = np.exp(logp - logsumexp(logp, axis=1, keepdims=True))
            for col, cls in enumerate(model.classes_):
                oof[va, int(cls)] = proba[:, col]
    if not np.isfinite(oof).all():
        raise RuntimeError("OOF prediction array has unfilled or non-finite values")
    return oof


def metrics_for(y: np.ndarray, p: np.ndarray, metric: str) -> dict:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
    if metric == "binary":
        return {"roc_auc": float(roc_auc_score(y, p)),
                "balanced_accuracy": float(balanced_accuracy_score(y, p >= 0.5))}
    pred = p.argmax(axis=1)
    present = sorted(set(int(x) for x in y.tolist()))
    per_class = {str(c): float(accuracy_score(y[y == c], pred[y == c])) for c in present}
    return {"macro_accuracy": float(np.mean(list(per_class.values()))),
            "macro_f1": float(f1_score(y, pred, labels=present, average="macro", zero_division=0)),
            "per_class_accuracy": per_class}


def scene_bootstrap(y: np.ndarray, ps: dict[str, np.ndarray], scenes: np.ndarray, metric: str,
                    pairs: list[tuple[str, str]], seed: int, status_phase: str = "scene_bootstrap") -> dict:
    rng = np.random.default_rng(seed)
    scene_ids = np.unique(scenes)
    scene_to_index = {s: i for i, s in enumerate(scene_ids)}
    scene_row = np.asarray([scene_to_index[s] for s in scenes], dtype=np.int32)
    weights_by_scene = np.zeros((len(scene_ids), 12 if metric == "class" else 2), dtype=np.float64)
    label_col = y.astype(np.int64)
    np.add.at(weights_by_scene, (scene_row, label_col), 1.0)
    correct_by_scene = {}
    if metric == "class":
        for name, pred in ps.items():
            correct = (pred.argmax(axis=1) == y).astype(np.float64)
            matrix = np.zeros((len(scene_ids), 12), dtype=np.float64)
            np.add.at(matrix, (scene_row, label_col), correct)
            correct_by_scene[name] = matrix
    names = ["macro_accuracy"] if metric == "class" else ["roc_auc", "balanced_accuracy"]
    boot = {condition: {name: [] for name in names} for condition in ps}
    from sklearn.metrics import roc_auc_score
    for draw_idx in range(BOOTSTRAPS):
        if draw_idx % 100 == 0:
            update_status("running", f"{status_phase}-{metric}", "paired_scene_bootstrap", bootstrap_draw=draw_idx,
                          bootstrap_total=BOOTSTRAPS)
        draw_weights = np.bincount(rng.integers(0, len(scene_ids), size=len(scene_ids)), minlength=len(scene_ids)).astype(np.float64)
        if metric == "class":
            denom = draw_weights @ weights_by_scene
            mask = denom > 0
            for condition in ps:
                correct = draw_weights @ correct_by_scene[condition]
                boot[condition]["macro_accuracy"].append(float(np.mean(correct[mask] / denom[mask])))
        else:
            # Compute every condition once for this shared scene draw, then form all paired contrasts.
            sample_weights = draw_weights[scene_row].astype(np.int64)
            idx = np.repeat(np.arange(len(y), dtype=np.int64), sample_weights)
            if not len(idx) or len(np.unique(y[idx])) < 2:
                continue
            ydraw = y[idx]
            for condition, prediction in ps.items():
                pdraw = prediction[idx]
                auc = float(roc_auc_score(ydraw, pdraw))
                hard = pdraw >= .5
                bacc = float(np.mean([np.mean(hard[ydraw == c] == c) for c in (0, 1)]))
                boot[condition]["roc_auc"].append(auc)
                boot[condition]["balanced_accuracy"].append(bacc)
    output = {}
    point = {condition: metrics_for(y, prediction, metric) for condition, prediction in ps.items()}
    for lhs, rhs in pairs:
        output[f"{lhs}_minus_{rhs}"] = {}
        for name in names:
            count = min(len(boot[lhs][name]), len(boot[rhs][name]))
            if not count:
                continue
            values = np.asarray(boot[lhs][name][:count]) - np.asarray(boot[rhs][name][:count])
            output[f"{lhs}_minus_{rhs}"][name] = {"delta": float(point[lhs][name] - point[rhs][name]),
                "ci95": [float(np.quantile(values, .025)), float(np.quantile(values, .975))], "bootstrap_valid": int(count)}
    return output


class FeatureStore:
    """Read one FP32 design at a time; never retain dense maps or all conditions."""
    def __init__(self, out):
        self.out = out
        self.manifest_sha = sha_file(out / "feature_manifest.json")
        receipt = json.loads((out / "feature_receipt.json").read_text())
        if receipt["feature_manifest_sha256"] != self.manifest_sha:
            raise RuntimeError("Feature manifest hash mismatch")
        self.manifest = json.loads((out / "feature_manifest.json").read_text())
        self.width = self.manifest["shards"][0]["shapes"]["1.0__rgb_roi"][1]
        cursor = 0
        for row in self.manifest["shards"]:
            if row["sample_ids"] != list(range(cursor, cursor + len(row["sample_ids"]))):
                raise RuntimeError("Shard sample order mismatch")
            cursor += len(row["sample_ids"])
            if sha_file(out / "feature_shards" / row["file"]) != row["sha256"]:
                raise RuntimeError("Feature shard hash mismatch")
        if cursor != self.manifest["sample_rows"]:
            raise RuntimeError("Feature rows incomplete")

    def design(self, factor, keys):
        result = np.empty((self.manifest["sample_rows"], self.width * len(keys)), dtype=np.float32)
        for row in self.manifest["shards"]:
            ids = row["sample_ids"]
            with np.load(self.out / "feature_shards" / row["file"], allow_pickle=False) as data:
                for col,key in enumerate(keys):
                    result[ids[0]:ids[-1]+1, col*self.width:(col+1)*self.width] = data[f"{factor}__{key}"]
        return result


def analyze(a, plan: dict) -> dict:
    out = a.out.resolve()
    features = FeatureStore(out)
    sample_rows = json.loads((out / "samples.json").read_text())["rows"]
    image_idx = np.asarray([r["image_index"] for r in sample_rows], dtype=np.int64)
    scene = np.asarray([r["scene"] for r in sample_rows])
    obj = np.asarray([r["kind"] == "object" for r in sample_rows], dtype=bool)
    kind = np.asarray([1 if x else 0 for x in obj], dtype=np.int64)
    cls = np.asarray([r["class_id"] for r in sample_rows], dtype=np.int64)
    area = np.asarray([r["sqrt_area_1024"] for r in sample_rows], dtype=np.float64)
    folds = plan["folds"]
    results = {"schema": "mmd-align-ir-probe-results-v1", "plan_sha256": plan["plan_sha256"],
               "protocol": plan["protocol"], "scope": plan["scope"],
               "sample_counts": {"total": len(sample_rows), "objects": int(obj.sum()), "backgrounds": int((~obj).sum()),
                                 "scenes": int(len(set(scene.tolist()))), "small_objects_lt32px_1024eq": int(((area < 32) & obj).sum())},
               "fold_metrics": {}, "contrasts": {}, "decisions": {}}
    results["sample_counts"]["background_rois_clamped_to_1px"] = int(sum(bool(r.get("size_clamped_to_1px", False)) for r in sample_rows))
    all_oof = {}
    factors = [str(x) for x in ROI_EXPANSIONS]
    for factor in factors:
        update_status("running", f"cpu-probe-fit-roi-{factor}", "training_out_of_fold_linear_probes",
                      gpu_complete=True, plan_sha256=plan["plan_sha256"])
        designs = {
            "rgb": ("rgb_roi",), "ir": ("ir_roi",), "rgb_real": ("rgb_roi", "ir_roi"),
            "rgb_shuffle": ("rgb_roi", "shuffle_roi"), "rgb_zero": ("rgb_roi", "zero_roi"),
            "rgb_capacity_control": ("rgb_roi", "rgb_global")}
        dims = {k: len(v) * features.width for k,v in designs.items()}
        def fit_condition(name, metric, mask=None):
            trim_process_memory()
            enforce_memory_guard(process_rss_mib(), memory_snapshot(), f"fit-{factor}-{name}-{metric}")
            cache = out / "fit_cache" / f"{factor}-{name}-{metric}.npz"
            metadata = cache.with_suffix(".json")
            identity = {"plan_sha256": plan["plan_sha256"], "manifest_sha256": features.manifest_sha,
                        "factor": factor, "condition": name, "metric": metric, "seed": SEED}
            if metadata.exists():
                rec = json.loads(metadata.read_text())
                if rec["identity"] != identity or sha_file(cache) != rec["sha256"]:
                    raise RuntimeError(f"Fit cache identity differs: {cache}")
                FIT_DIAGNOSTICS.extend(rec["diagnostics"])
                with np.load(cache, allow_pickle=False) as data:
                    return data["oof"].copy()
            x = features.design(factor, designs[name])
            if mask is not None:
                x = x[mask]
            before_fit = len(FIT_DIAGNOSTICS)
            pred = fit_oof(x, kind if metric == "binary" else cls[obj],
                           image_idx if metric == "binary" else image_idx[obj],
                           folds, metric, f"roi-{factor}", name)
            del x
            cache.parent.mkdir(exist_ok=True)
            with cache.with_suffix(".tmp").open("wb") as stream:
                np.savez(stream, oof=pred)
            os.replace(cache.with_suffix(".tmp"), cache)
            write_json(metadata, {"identity": identity, "sha256": sha_file(cache),
                                 "diagnostics": FIT_DIAGNOSTICS[before_fit:]})
            return pred
        # Binary target/background OOF metrics use only the unexpanded crop factor to keep one primary endpoint.
        if factor == "1.0":
            bin_oof = {}
            for name in designs:
                pred = fit_condition(name, "binary")
                bin_oof[name] = pred
            all_oof["binary"] = bin_oof
            rows = {name: metrics_for(kind, p, "binary") for name, p in bin_oof.items()}
            results["fold_metrics"]["object_vs_background"] = {"feature_dim": dims, "metrics": rows}
            comparisons = [("rgb_real", "rgb"), ("rgb_real", "rgb_shuffle"), ("rgb_real", "rgb_zero"),
                           ("rgb_real", "rgb_capacity_control"), ("ir", "rgb")]
            results["contrasts"]["object_vs_background"] = scene_bootstrap(
                kind, bin_oof, scene, "binary", comparisons, SEED, f"binary-roi-{factor}")
            small_bin = area < 32.0
            if int(small_bin.sum()) >= 40 and len(np.unique(kind[small_bin])) == 2:
                results["fold_metrics"]["object_vs_background"]["small_object_matched_rois_lt32px_1024eq"] = {
                    name: metrics_for(kind[small_bin], p[small_bin], "binary") for name, p in bin_oof.items()}
                results["contrasts"]["object_vs_background"]["small_object_matched_rois_lt32px_1024eq"] = scene_bootstrap(
                    kind[small_bin], {k: v[small_bin] for k, v in bin_oof.items()}, scene[small_bin], "binary", comparisons,
                    SEED + 21, f"small-binary-roi-{factor}")

        object_labels, object_images, object_scenes = cls[obj], image_idx[obj], scene[obj]
        cls_oof = {name: fit_condition(name, "class", obj) for name in designs}
        all_oof[f"class_{factor}"] = cls_oof
        class_metrics = {name: metrics_for(object_labels, p, "class") for name, p in cls_oof.items()}
        entry = {"feature_dim": dims, "metrics": class_metrics}
        # Small-object metrics use the same OOF predictions and predeclared size threshold.
        small = area[obj] < 32.0
        if int(small.sum()) >= 20:
            entry["small_objects_lt32px_1024eq"] = {name: metrics_for(object_labels[small], p[small], "class") for name, p in cls_oof.items()}
        # The low-confidence slice is defined only by held-out RGB OOF outputs, without the true label.
        rgb_conf = cls_oof["rgb"].max(axis=1)
        threshold = float(np.quantile(rgb_conf, .25))
        hard = rgb_conf <= threshold
        entry["rgb_oof_low_confidence_threshold"] = threshold
        entry["rgb_oof_low_confidence_count"] = int(hard.sum())
        entry["rgb_oof_low_confidence_bottom_quartile"] = {name: metrics_for(object_labels[hard], p[hard], "class") for name, p in cls_oof.items()}
        results["fold_metrics"][f"gt_classification_roi_{factor}x"] = entry
        comparisons = [("rgb_real", "rgb"), ("rgb_real", "rgb_shuffle"), ("rgb_real", "rgb_zero"),
                       ("rgb_real", "rgb_capacity_control"), ("ir", "rgb")]
        contrasts = {"all_objects": scene_bootstrap(object_labels, cls_oof, object_scenes, "class", comparisons,
                         SEED + int(float(factor) * 100), f"class-all-roi-{factor}"),
                     "low_confidence_bottom_quartile": scene_bootstrap(object_labels[hard], {k: v[hard] for k, v in cls_oof.items()},
                         object_scenes[hard], "class", comparisons, SEED + 11 + int(float(factor) * 100),
                         f"class-low-confidence-roi-{factor}")}
        if int(small.sum()) >= 20:
            contrasts["small_objects_lt32px_1024eq"] = scene_bootstrap(object_labels[small], {k: v[small] for k, v in cls_oof.items()},
                object_scenes[small], "class", comparisons, SEED + 17 + int(float(factor) * 100),
                f"class-small-roi-{factor}")
        results["contrasts"][f"gt_classification_roi_{factor}x"] = contrasts

    # Frozen OOF predictions support audit and the low-confidence selection; no training scores are reported.
    np.savez_compressed(out / "oof_predictions.npz",
        **{f"{task}__{name}": values for task, group in all_oof.items() for name, values in group.items()})
    class_contrasts = results["contrasts"].get("gt_classification_roi_1.0x", {}).get("all_objects", {})
    binary_contrasts = results["contrasts"].get("object_vs_background", {})
    class_primary = class_contrasts.get("rgb_real_minus_rgb_shuffle", {}).get("macro_accuracy", {})
    binary_primary = binary_contrasts.get("rgb_real_minus_rgb_shuffle", {}).get("roc_auc", {})
    class_small = results["contrasts"].get("gt_classification_roi_1.0x", {}).get("small_objects_lt32px_1024eq", {}).get("rgb_real_minus_rgb_shuffle", {}).get("macro_accuracy", {})
    binary_small = binary_contrasts.get("small_object_matched_rois_lt32px_1024eq", {}).get("rgb_real_minus_rgb_shuffle", {}).get("roc_auc", {})
    class_rgb = class_contrasts.get("rgb_real_minus_rgb", {}).get("macro_accuracy", {})
    class_capacity = class_contrasts.get("rgb_real_minus_rgb_capacity_control", {}).get("macro_accuracy", {})
    binary_rgb = binary_contrasts.get("rgb_real_minus_rgb", {}).get("roc_auc", {})
    binary_capacity = binary_contrasts.get("rgb_real_minus_rgb_capacity_control", {}).get("roc_auc", {})
    primary_conditions = {"rgb", "rgb_real", "rgb_shuffle", "rgb_capacity_control"}
    primary_fits = [d for d in FIT_DIAGNOSTICS if d["roi_factor"] == "1.0" and d["condition"] in primary_conditions]
    class_converged = bool([d for d in primary_fits if d["metric"] == "class"] and
                           all(d["converged"] for d in primary_fits if d["metric"] == "class"))
    binary_converged = bool([d for d in primary_fits if d["metric"] == "binary"] and
                            all(d["converged"] for d in primary_fits if d["metric"] == "binary"))
    raw_class_signal = bool(class_primary and class_primary.get("ci95", [0])[0] > 0 and class_small and class_small.get("delta", -1) >= 0)
    raw_binary_signal = bool(binary_primary and binary_primary.get("ci95", [0])[0] > 0 and binary_small and binary_small.get("delta", -1) >= 0)
    class_signal = raw_class_signal and class_converged
    binary_signal = raw_binary_signal and binary_converged
    class_increment = bool(class_rgb and class_capacity and class_rgb.get("delta", -1) > 0 and class_capacity.get("delta", -1) > 0)
    binary_increment = bool(binary_rgb and binary_capacity and binary_rgb.get("delta", -1) > 0 and binary_capacity.get("delta", -1) > 0)
    results["fit_convergence"] = {"fit_count": len(FIT_DIAGNOSTICS),
        "non_converged_count": sum(not d["converged"] for d in FIT_DIAGNOSTICS),
        "primary_class_fits_converged": class_converged, "primary_binary_fits_converged": binary_converged,
        "details": FIT_DIAGNOSTICS}
    write_json(out / "fit_diagnostics.json", results["fit_convergence"])
    results["decisions"] = {"pre_registered_gate": "P1 probe signal requires a positive 95% scene-bootstrap lower bound for RGB+real minus RGB+shuffle on at least one primary task (12-class macro accuracy or object/background ROC-AUC), and the corresponding small-object point delta must be non-negative. Primary RGB/real/shuffle/equal-capacity fits must converge. For P2, the same task must also have positive point deltas versus RGB-only and the equal-parameter RGB control.",
                            "class_primary_real_minus_shuffle": class_primary, "class_small_real_minus_shuffle": class_small,
                            "binary_primary_real_minus_shuffle": binary_primary, "binary_small_real_minus_shuffle": binary_small,
                            "class_real_minus_rgb": class_rgb, "class_real_minus_equal_parameter_rgb": class_capacity,
                            "binary_real_minus_rgb": binary_rgb, "binary_real_minus_equal_parameter_rgb": binary_capacity,
                            "class_raw_signal_before_convergence_check": raw_class_signal,
                            "binary_raw_signal_before_convergence_check": raw_binary_signal,
                            "class_primary_fits_converged": class_converged,
                            "binary_primary_fits_converged": binary_converged,
                            "class_probe_signal": class_signal, "binary_probe_signal": binary_signal,
                            "p1_probe_signal": class_signal or binary_signal,
                            "p2_increment_candidate": (class_signal and class_increment) or (binary_signal and binary_increment),
                            "interpretation_limit": "A negative result only bounds this external COCO-pretrained frozen DINOv3 feature, linear ROI readout and current paired crop protocol. It does not rule out trainable IR encoders, independent IR detectors, multimodal fine-tuning, or target-aligned crops. P0-B local target status was mostly indeterminate (28.5% passed); 6d global matching was unreliable (37%), so a crop-based null is alignment-sensitive.",
                            "ci_note": "CI containing zero is inconclusive and is not statistical equivalence; a positive shuffle contrast alone does not establish an increment over RGB."}
    write_json(out / "results.json", results)
    return results


def run_all(a) -> dict:
    out = a.out.resolve(strict=True)
    plan_path = out / "plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    expected = plan.pop("plan_sha256")
    actual = sha_json(plan)
    plan["plan_sha256"] = expected
    if actual != expected:
        raise RuntimeError("Frozen plan SHA mismatch")
    # Verify source bytes before GPU use; this reads only Train1400 assets and manifests.
    update_status("running", "input_hash_verify", "checking_train1400_sources", plan_sha256=expected)
    for index, (rel, digest) in enumerate(plan["sources"].items(), 1):
        if index == 1 or index % 200 == 0:
            update_status("running", "input_hash_verify", "checking_train1400_sources",
                          inputs_checked=index, inputs_total=len(plan["sources"]), plan_sha256=expected)
        if sha_file(Path(plan["root"]) / rel) != digest:
            raise RuntimeError(f"Input changed since CPU preparation: {rel}")
    if (out / "feature_receipt.json").exists():
        receipt = json.loads((out / "feature_receipt.json").read_text())
        if receipt["plan_sha256"] != plan["plan_sha256"] or receipt["samples_sha256"] != sha_file(out / "samples.json"):
            raise RuntimeError("Completed feature receipt identity mismatch")
        FeatureStore(out)  # Hash and coverage verification; never reload the GPU.
    elif a.command != "fit":
        enforce_memory_guard(process_rss_mib(), memory_snapshot(), "before-gpu-extraction")
        update_status("running", "gpu_feature_extract", "frozen_dino_forward", plan_sha256=plan["plan_sha256"])
        feature_extract(a, plan)
    else:
        raise FileNotFoundError("CPU fitting requires completed feature extraction")
    if a.command == "extract":
        return json.loads((out / "feature_receipt.json").read_text())
    feature_receipt = json.loads((out / "feature_receipt.json").read_text(encoding="utf-8"))
    cpu_started = time.time()
    update_status("running", "cpu_probe_fit", "gpu_released", gpu_complete=True, plan_sha256=plan["plan_sha256"])
    result = analyze(a, plan)
    result["resources"] = {"gpu_seconds_including_model_load_export_and_release": feature_receipt["stats"]["gpu_seconds"],
                            "gpu_peak_allocated_mib": feature_receipt["stats"]["torch_cuda_peak_allocated_mib"],
                            "gpu_peak_reserved_mib": feature_receipt["stats"]["torch_cuda_peak_reserved_mib"],
                            "gpu_memory_after_release": feature_receipt["stats"]["gpu_after_release"],
                            "gpu_precision": feature_receipt["stats"]["precision"],
                            "cpu_fit_and_bootstrap_seconds": time.time() - cpu_started,
                            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                            "memory_after_fit": memory_snapshot()}
    write_json(out / "results.json", result)
    return result


def main():
    global GPU_RUN_STARTED, ACTIVE_OUT, FIT_DIAGNOSTICS
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("prepare", "run", "extract", "fit"))
    p.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if sys.platform != "linux" or socket.gethostname() != "luqie-TX-linux":
        raise RuntimeError("All P1 numerical work is restricted to tx")
    if a.command == "fit" and os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", "-1"):
        raise RuntimeError("Fit must run in a new CPU-only process")
    out = a.out.resolve()
    ACTIVE_OUT = out
    started = time.time()
    GPU_RUN_STARTED = None
    FIT_DIAGNOSTICS = []
    try:
        if a.command == "prepare":
            result = prepare(a)
            write_json(out / "complete.json", {"exit_code": 0, "stage": "prepare", "plan_sha256": result["plan_sha256"],
                                                "finished_unix": time.time(), "summary": result})
            (out / "exit_code.txt").write_text("0\n")
        else:
            result = run_all(a)
            if a.command == "extract":
                write_json(out / "extract_complete.json", {"exit_code": 0, "stage": "extract", **result})
                update_status("completed", "extract", "gpu_released_cpu_fit_pending", exit_code=0)
                return
            write_json(out / "complete.json", {"exit_code": 0, "stage": "run", "plan_sha256": result["plan_sha256"],
                                                "finished_unix": time.time(), "p1_probe_signal": result["decisions"]["p1_probe_signal"],
                                                "p2_increment_candidate": result["decisions"]["p2_increment_candidate"],
                                                "fit_convergence": {"fit_count": result["fit_convergence"]["fit_count"],
                                                    "non_converged_count": result["fit_convergence"]["non_converged_count"],
                                                    "primary_class_fits_converged": result["fit_convergence"]["primary_class_fits_converged"],
                                                    "primary_binary_fits_converged": result["fit_convergence"]["primary_binary_fits_converged"]},
                                                "resources": result["resources"]})
            (out / "exit_code.txt").write_text("0\n")
        update_status("completed", a.command, "experiment_complete", exit_code=0)
        if a.command == "prepare":
            summary = result
        else:
            summary = {"plan_sha256": result["plan_sha256"], "p1_probe_signal": result["decisions"]["p1_probe_signal"],
                       "p2_increment_candidate": result["decisions"]["p2_increment_candidate"],
                       "fit_convergence": {"fit_count": result["fit_convergence"]["fit_count"],
                           "non_converged_count": result["fit_convergence"]["non_converged_count"],
                           "primary_class_fits_converged": result["fit_convergence"]["primary_class_fits_converged"],
                           "primary_binary_fits_converged": result["fit_convergence"]["primary_binary_fits_converged"]},
                       "resources": result["resources"]}
        print(json.dumps({"status": "complete", "result": summary}, ensure_ascii=False, separators=(",", ":")))
    except BaseException as e:
        if isinstance(e, FileExistsError) and (out / "plan.json").exists() and a.command == "prepare":
            raise
        out.mkdir(parents=True, exist_ok=True)
        try:
            gpu_now = gpu_snapshot() if sys.platform.startswith("linux") else None
        except Exception:
            gpu_now = None
        elapsed = time.time() - GPU_RUN_STARTED if GPU_RUN_STARTED is not None else 0.0
        failure_path = out / "failure.json"
        if failure_path.exists():
            attempt_failures = out / "attempts"
            attempt_failures.mkdir(parents=True, exist_ok=True)
            failure_path = attempt_failures / f"failure-{int(time.time())}.json"
        write_json(failure_path, {"status": "failed", "error": repr(e), "traceback": traceback.format_exc(),
                                          "time_unix": time.time(), "host": socket.gethostname(),
                                          "gpu_elapsed_wall_seconds": elapsed, "gpu": gpu_now,
                                          "memory": memory_snapshot() if sys.platform.startswith("linux") else None})
        (out / "exit_code.txt").write_text("1\n")
        update_status("failed", a.command, str(e), exit_code=1, gpu_elapsed_wall_seconds=elapsed)
        raise


if __name__ == "__main__":
    main()
