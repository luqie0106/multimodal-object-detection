"""Bounded, read-only diagnostics for RGB/IR/depth inputs in Train2000.

The default source is the official Train2000 ZIP. Only a deterministic 32-image
sample is decoded; no files are extracted and no labels are modified.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import random
import statistics
import zipfile

import numpy as np
from PIL import Image
try:
    import cv2
except ImportError:  # Pillow fallback keeps unit tests usable in minimal environments.
    cv2 = None


DEFAULT_SEED = 11027
DEFAULT_SAMPLES = 32
MODALITIES = ("visible", "infrared", "depth")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sample_names(names: list[str], count: int, seed: int) -> list[str]:
    """Choose fixed-seed quantile positions from a shuffled training-only list."""
    ordered = sorted(names)
    if not ordered or count < 1:
        raise ValueError("Need at least one common image and a positive sample count")
    rng = random.Random(seed)
    rng.shuffle(ordered)
    count = min(count, len(ordered))
    # Evenly spaced positions over the seeded permutation avoid taking only a prefix.
    indexes = [min(len(ordered) - 1, math.floor((i + 0.5) * len(ordered) / count)) for i in range(count)]
    return [ordered[i] for i in indexes]


def grayscale(bgr: np.ndarray) -> np.ndarray:
    """Convert BGR pixels with the same coefficients as OpenCV BGR2GRAY."""
    if bgr.ndim == 2:
        return bgr.astype(np.float32)
    bgr = bgr[..., :3].astype(np.float32)
    return (0.114 * bgr[..., 0] + 0.587 * bgr[..., 1] + 0.299 * bgr[..., 2]).astype(np.float32)


def loader_depth(gray: np.ndarray) -> tuple[np.ndarray, dict]:
    """Mirror `ultralytics/data/multimodal.py` depth-to-uint8 behavior."""
    raw = np.asarray(gray)
    before_dtype = str(raw.dtype)
    source_levels = int(np.unique(raw).size)
    if raw.dtype == np.uint16:
        converted = np.right_shift(raw, 8).astype(np.uint8)
        conversion = "uint16 >> 8"
    elif np.issubdtype(raw.dtype, np.integer) and raw.dtype != np.uint8:
        max_value = int(np.iinfo(raw.dtype).max)
        converted = np.clip(raw // max(1, max_value // 255), 0, 255).astype(np.uint8)
        conversion = f"integer // {max(1, max_value // 255)}, clip [0,255]"
    elif raw.dtype == np.uint8:
        converted = raw.copy()
        conversion = "uint8 unchanged"
    else:
        converted = np.clip(raw, 0.0, 255.0).astype(np.uint8)
        conversion = "float clip [0,255], cast uint8"
    transformed_levels = int(np.unique(converted).size)
    return converted, {
        "source_dtype": before_dtype,
        "source_unique_levels": source_levels,
        "loader_unique_levels": transformed_levels,
        "unique_level_loss": source_levels - transformed_levels,
        "conversion": conversion,
        "source_fraction_over_255": float((raw > 255).mean()),
        "source_fraction_zero": float((raw == 0).mean()),
        "loader_fraction_zero": float((converted == 0).mean()),
        "loader_fraction_255": float((converted == 255).mean()),
    }


def image_stats(array: np.ndarray) -> dict:
    array = np.asarray(array)
    gray = grayscale(array)
    q = np.quantile(gray.reshape(-1)[::64], [0, 0.01, 0.5, 0.99, 1]).tolist()
    return {
        "width": int(array.shape[1]), "height": int(array.shape[0]),
        "shape": list(array.shape), "dtype": str(array.dtype),
        "channels": 1 if array.ndim == 2 else int(array.shape[2]),
        "min": float(array.min()), "max": float(array.max()),
        "mean_gray": float(gray.mean()), "gray_q0_q1_q50_q99_q100_sampled_1_in_64": q,
        "unique_levels_gray_sampled_1_in_64": int(np.unique(gray.reshape(-1)[::64]).size),
        "three_channels_identical": bool(array.ndim == 3 and array.shape[2] >= 3 and
                                          np.array_equal(array[..., 0], array[..., 1]) and
                                          np.array_equal(array[..., 1], array[..., 2])),
    }


def edge_map(gray: np.ndarray) -> np.ndarray:
    """A simple normalized gradient magnitude map for descriptive comparison."""
    gy, gx = np.gradient(gray.astype(np.float32))
    magnitude = np.hypot(gx, gy)
    nonzero = magnitude[magnitude > 0]
    if nonzero.size == 0:
        return np.zeros_like(magnitude, dtype=np.float32)
    threshold = float(np.quantile(nonzero, 0.85))
    edges = (magnitude >= threshold).astype(np.float32)
    return edges


def bounded_edge_shift(reference: np.ndarray, moving: np.ndarray, radius: int = 4) -> dict:
    """Find the best small translation of binary edge maps by overlap correlation."""
    a, b = edge_map(reference), edge_map(moving)
    h = min(a.shape[0], b.shape[0]); w = min(a.shape[1], b.shape[1])
    a, b = a[:h, :w], b[:h, :w]
    best = {"dx": 0, "dy": 0, "score": -1.0}
    zero_score = None
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            ay0, ay1 = max(0, dy), min(h, h + dy)
            ax0, ax1 = max(0, dx), min(w, w + dx)
            by0, by1 = max(0, -dy), min(h, h - dy)
            bx0, bx1 = max(0, -dx), min(w, w - dx)
            x, y = a[ay0:ay1, ax0:ax1], b[by0:by1, bx0:bx1]
            denom = float(np.linalg.norm(x) * np.linalg.norm(y))
            score = float((x * y).sum() / denom) if denom else 0.0
            if dx == 0 and dy == 0:
                zero_score = score
            if score > best["score"]:
                best = {"dx": dx, "dy": dy, "score": score}
    return {**best, "zero_shift_score": zero_score, "bounded_radius_px": radius}


def read_labels(data: bytes, width: int, height: int) -> list[float]:
    """Return GT sqrt-area box sides in source-image pixels."""
    sides = []
    for row in data.decode("utf-8-sig").splitlines():
        fields = row.split()
        if len(fields) < 5:
            continue
        _, _, _, wn, hn = fields[:5]
        sides.append(math.sqrt(max(0.0, float(wn) * width * float(hn) * height)))
    return sides


def percentile_summary(values: list[float]) -> dict | None:
    if not values:
        return None
    q = np.quantile(np.asarray(values, dtype=np.float64), [0, .1, .25, .5, .75, .9, 1])
    return dict(zip(("min", "p10", "p25", "p50", "p75", "p90", "max"), map(float, q)))


def decode_rgb(data: bytes) -> tuple[np.ndarray, dict]:
    with Image.open(io.BytesIO(data)) as image:
        metadata = {"format": image.format, "mode": image.mode, "size": list(image.size)}
    if cv2 is not None:
        array = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if array is None:
            raise ValueError("OpenCV could not decode a visible/infrared image")
        metadata["loader_decoder"] = "OpenCV IMREAD_COLOR (BGR)"
    else:
        array = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))[..., ::-1]
        metadata["loader_decoder"] = "Pillow RGB converted to BGR fallback"
    return array, metadata


def decode_depth(data: bytes) -> tuple[np.ndarray, dict]:
    """Preserve native depth dtype/shape as IMREAD_UNCHANGED is required to do."""
    with Image.open(io.BytesIO(data)) as image:
        metadata = {"format": image.format, "mode": image.mode, "size": list(image.size)}
        pillow_array = np.asarray(image).copy()
    if cv2 is not None:
        array = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if array is None:
            raise ValueError("OpenCV could not decode a depth image")
        metadata["loader_decoder"] = "OpenCV IMREAD_UNCHANGED"
        if array.ndim == 3 and array.shape[2] == 1:
            array = array[:, :, 0]
        elif array.ndim == 3 and array.shape[2] == 3:
            array = cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)
        elif array.ndim == 3 and array.shape[2] == 4:
            array = cv2.cvtColor(array, cv2.COLOR_BGRA2GRAY)
    else:
        array = pillow_array
        metadata["loader_decoder"] = "Pillow native mode fallback"
        if array.ndim == 3:
            if array.shape[2] not in (3, 4):
                raise ValueError(f"Unsupported depth array shape {array.shape}")
            array = grayscale(array[..., :3][..., ::-1] if array.shape[2] >= 3 else array)
    if array.ndim != 2:
        raise ValueError(f"Unsupported depth array shape {array.shape}")
    return array, metadata


def diagnose_zip(zip_path: Path, out_dir: Path, count: int = DEFAULT_SAMPLES, seed: int = DEFAULT_SEED) -> dict:
    zip_path = zip_path.resolve(strict=True)
    if "test1000" in str(zip_path).lower():
        raise ValueError("Refusing Test1000 input; this diagnostic is Train2000-only")
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        names_by_modality = {
            modality: {Path(name).name for name in archive.namelist()
                       if name.startswith(f"{modality}/") and not name.endswith("/")}
            for modality in MODALITIES
        }
        common = sorted(set.intersection(*(names_by_modality[m] for m in MODALITIES)))
        selected = sample_names(common, count, seed)
        # Build archive lookup by exact relative paths and require root-level official layout.
        lookup = {Path(name).as_posix(): name for name in archive.namelist() if not name.endswith("/")}
        if any(f"visible/{name}" not in lookup or f"infrared/{name}" not in lookup or f"depth/{name}" not in lookup for name in selected):
            raise ValueError("Archive must contain visible/, infrared/, and depth/ folders at ZIP root")

        per_image, edge_rows, all_sizes = [], [], []
        for name in selected:
            arrays, raw_arrays, source_meta, source_hashes = {}, {}, {}, {}
            for modality in MODALITIES:
                key = f"{modality}/{name}"
                blob = archive.read(lookup[key])
                if modality == "depth":
                    arr, metadata = decode_depth(blob)
                else:
                    arr, metadata = decode_rgb(blob)
                source_meta[modality] = metadata
                source_hashes[modality] = sha256_bytes(blob)
                raw_arrays[modality] = arr
                if modality == "depth":
                    arr, dmeta = loader_depth(arr)
                    source_meta[modality]["loader_depth"] = dmeta
                arrays[modality] = arr
            shapes = {m: list(arrays[m].shape[:2]) for m in MODALITIES}
            aligned_dimensions = len({tuple(v) for v in shapes.values()}) == 1
            if not aligned_dimensions:
                # Comparisons use each modality's native shape and are omitted for this sample.
                shifts = {}
            else:
                rgb_gray = grayscale(arrays["visible"])
                ir_gray = grayscale(arrays["infrared"])
                shifts = {
                    "rgb_ir": bounded_edge_shift(rgb_gray, ir_gray),
                    "rgb_depth": bounded_edge_shift(rgb_gray, arrays["depth"]),
                    "ir_depth": bounded_edge_shift(ir_gray, arrays["depth"]),
                }
            label_key = f"labels/{Path(name).stem}.txt"
            label_archive_name = lookup.get(label_key)
            sizes = []
            if label_archive_name:
                rgb_h, rgb_w = arrays["visible"].shape[:2]
                sizes = read_labels(archive.read(label_archive_name), rgb_w, rgb_h)
                all_sizes.extend(sizes)
            box_min = min(sizes) if sizes else None
            for pair, result in shifts.items():
                shift_norm = math.hypot(result["dx"], result["dy"])
                edge_rows.append({
                    "image": name, "pair": pair, **result,
                    "shift_magnitude_px": shift_norm,
                    "smallest_gt_box_side_px": box_min,
                    "shift_over_smallest_gt_side": shift_norm / box_min if box_min else None,
                    "edge_disagreement_zero_shift": 1.0 - (result["zero_shift_score"] or 0.0),
                    "edge_disagreement_best_shift": 1.0 - result["score"],
                })
            per_image.append({
                "image": name, "source_zip_members": {m: f"{m}/{name}" for m in MODALITIES},
                "source_sha256": source_hashes, "source_decode": source_meta,
                "decoded_image_stats": {m: image_stats(raw_arrays[m]) for m in MODALITIES},
                "loader_image_stats": {m: image_stats(arrays[m]) for m in MODALITIES},
                "dimensions_by_modality": shapes, "aligned_dimensions": aligned_dimensions,
                "label_member": label_key if label_archive_name else None,
                "gt_count": len(sizes), "gt_box_sqrt_area_px": sizes,
                "smallest_gt_box_side_px": box_min, "median_gt_box_side_px": statistics.median(sizes) if sizes else None,
                "rgb_ir_mean_gray_difference": float(grayscale(arrays["visible"]).mean() - grayscale(arrays["infrared"]).mean()),
                "rgb_mean_gray": float(grayscale(arrays["visible"]).mean()),
                "edge_shifts": shifts,
            })

    rgb_luma = [row["rgb_mean_gray"] for row in per_image]
    low_light_cutoff = float(np.quantile(rgb_luma, .25))
    low_light_images = [row["image"] for row, value in zip(per_image, rgb_luma) if value <= low_light_cutoff]
    all_edges = edge_rows
    shifts = [float(row["shift_magnitude_px"]) for row in all_edges]
    shift_ratios = [float(row["shift_over_smallest_gt_side"]) for row in all_edges
                    if row["shift_over_smallest_gt_side"] is not None]
    edge_scores = [float(row["score"]) for row in all_edges]
    at_boundary = [abs(int(row["dx"])) == 4 or abs(int(row["dy"])) == 4 for row in all_edges]
    box_sizes = all_sizes
    summary = {
        "sample_count": len(selected), "training_archive_images_common_to_all_modalities": len(common),
        "seed": seed, "selection": "fixed-seed shuffle then equally spaced quantile positions",
        "selected_images": selected,
        "resolution_counts_by_modality": {
            modality: {f"{w}x{h}": sum(1 for row in per_image if row["source_decode"][modality]["size"] == [w, h])
                       for w, h in sorted({tuple(row["source_decode"][modality]["size"]) for row in per_image})}
            for modality in MODALITIES
        },
        "dimension_mismatch_images": [row["image"] for row in per_image if not row["aligned_dimensions"]],
        "source_bit_depth_modes": {m: dict((mode, sum(1 for row in per_image if row["source_decode"][m]["mode"] == mode))
                                           for mode in sorted({row["source_decode"][m]["mode"] for row in per_image})) for m in MODALITIES},
        "depth_loader_conversion_counts": {conv: sum(1 for row in per_image if row["source_decode"]["depth"]["loader_depth"]["conversion"] == conv)
                                            for conv in sorted({row["source_decode"]["depth"]["loader_depth"]["conversion"] for row in per_image})},
        "depth_loader_unique_level_loss_total": sum(row["source_decode"]["depth"]["loader_depth"]["unique_level_loss"] for row in per_image),
        "depth_loader_zero_fraction_mean": float(np.mean([row["source_decode"]["depth"]["loader_depth"]["loader_fraction_zero"] for row in per_image])),
        "depth_loader_saturation_255_fraction_mean": float(np.mean([row["source_decode"]["depth"]["loader_depth"]["loader_fraction_255"] for row in per_image])),
        "label_count": sum(row["gt_count"] for row in per_image), "gt_box_sqrt_area_px": percentile_summary(box_sizes),
        "rgb_luma_mean_by_image": {row["image"]: float(value) for row, value in zip(per_image, rgb_luma)},
        "low_light_definition": "bottom quartile of mean grayscale luma within this fixed Train2000 sample",
        "low_light_rgb_mean_gray_cutoff": low_light_cutoff, "low_light_images": low_light_images,
        "low_light_count": len(low_light_images), "edge_shift_summary_px": percentile_summary(shifts),
        "edge_shift_over_smallest_gt_side": percentile_summary(shift_ratios),
        "edge_best_score_summary": percentile_summary(edge_scores),
        "edge_search_boundary_fraction": float(np.mean(at_boundary)) if at_boundary else None,
        "edge_shift_radius_px": 4,
        "edge_shift_limitations": "Gradient-edge cross-correlation within +/-4 pixels is descriptive only; weak best-match scores and shifts at the search boundary make a true translation indeterminate. This is not ground-truth registration or a registration error measurement.",
        "raw_source": str(zip_path), "source_zip_sha256": sha256_file(zip_path),
        "source_zip_bytes": zip_path.stat().st_size,
        "loader_source": "ultralytics/data/multimodal.py read_modal_image",
        "channel_order": "visible BGR (3), infrared BGR (3), depth grayscale (1), concatenated uint8",
    }
    config = {
        "source": str(zip_path), "source_sha256": summary["source_zip_sha256"],
        "sample_count": len(selected), "seed": seed,
        "selection": summary["selection"], "forbidden_sources": ["Test1000"],
        "no_extract": True, "no_label_writes": True,
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "per_image.json").write_text(json.dumps(per_image, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out_dir / "edge_shift.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(edge_rows[0]) if edge_rows else ["image", "pair"])
        writer.writeheader(); writer.writerows(edge_rows)
    with (out_dir / "sample_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f); writer.writerow(["image", "visible_member", "infrared_member", "depth_member", "label_member"])
        for name in selected:
            label = f"labels/{Path(name).stem}.txt"
            writer.writerow([name, f"visible/{name}", f"infrared/{name}", f"depth/{name}", label])
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-zip", type=Path, default=Path.home() / "Downloads/Train2000.zip")
    parser.add_argument("--output", type=Path, default=Path("runs/val/mmd-r11-data"))
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    result = diagnose_zip(args.train_zip, args.output, args.samples, args.seed)
    print(json.dumps({"sample_count": result["sample_count"], "depth_modes": result["source_bit_depth_modes"]["depth"],
                      "dimension_mismatches": len(result["dimension_mismatch_images"]),
                      "low_light_count": result["low_light_count"], "edge_pairs": len(result["selected_images"]) * 3}, ensure_ascii=False))


if __name__ == "__main__":
    main()
