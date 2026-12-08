"""Bounded Train2000-only depth and cross-modal geometry inventory.

This is a descriptive CPU audit, not a calibration tool. The edge-registration
estimate uses gradient magnitudes at a small fixed resolution and can confuse
parallax, modality-specific edges, texture and invalid depth holes with sensor
misalignment. It never reads labels or Test1000.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
import time


MODALITIES = ("visible", "infrared", "depth")
R46_MANIFEST_SHA256 = "eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa"
R46_FALLBACK_NAMES = (
    "002687.png", "hehe_278_000002_066_00000050.png", "002060.png",
    "000032_003_00000066.png", "000744.png", "shuming_440_00000022.png",
    "shuming_425_00000056.png", "hehe_296_000002_074_00000001.png",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def quantiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {k: None for k in ("min", "p10", "p50", "p90", "max", "mean")}
    ordered = sorted(values)

    def q(p: float) -> float:
        at = (len(ordered) - 1) * p
        lo = int(at)
        hi = min(lo + 1, len(ordered) - 1)
        frac = at - lo
        return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)

    return {"min": float(ordered[0]), "p10": q(.10), "p50": q(.50), "p90": q(.90),
            "max": float(ordered[-1]), "mean": float(statistics.fmean(ordered))}


def png_ihdr_bit_depth(path: Path) -> int | None:
    try:
        with path.open("rb") as f:
            header = f.read(26)
        if header[:8] == b"\x89PNG\r\n\x1a\n" and header[12:16] == b"IHDR":
            return int(header[24])
    except OSError:
        pass
    return None


def read_image(path: Path, modality: str):
    """Decode with the same OpenCV flags as the project's data loader.

    Pillow is opened only for header-level mode/format metadata so the Tianxuan
    receipt can expose version-specific 16-bit PNG mode behavior.
    """
    import cv2
    from PIL import Image

    with Image.open(path) as image:
        pillow = {"mode": image.mode, "format": image.format, "size": list(image.size)}
    flag = cv2.IMREAD_UNCHANGED if modality == "depth" else cv2.IMREAD_COLOR
    arr = cv2.imread(str(path), flag)
    if arr is None:
        raise ValueError(f"OpenCV could not decode {modality}: {path}")
    return arr, pillow


def as_gray(arr, modality: str):
    import numpy as np

    import cv2
    if arr.ndim == 2:
        gray = arr.astype(np.float32)
        valid = gray > 0 if modality == "depth" else np.ones(arr.shape, dtype=bool)
        return gray, valid
    if arr.ndim != 3:
        raise ValueError(f"unsupported {modality} shape: {arr.shape}")
    if arr.shape[2] == 1:
        gray = arr[..., 0]
    elif arr.shape[2] == 3:
        gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    elif arr.shape[2] == 4:
        gray = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError(f"unsupported {modality} channel count: {arr.shape}")
    valid = np.ones(gray.shape, dtype=bool)
    if modality == "depth":
        # Existing depth preprocessing treats zero as empty, but sensor meaning
        # remains undocumented; this mask is a loader-compatible convention.
        valid = gray > 0
    return gray.astype(np.float32), valid


def raw_summary(arr, modality: str) -> dict:
    import numpy as np

    gray, valid = as_gray(arr, modality)
    vals = gray[valid] if modality == "depth" else gray.reshape(-1)
    if vals.size:
        unique = int(np.unique(vals).size)
        lo, p2, p50, p98, hi = np.percentile(vals, [0, 2, 50, 98, 100]).tolist()
    else:
        unique, lo, p2, p50, p98, hi = 0, None, None, None, None, None
    d8 = np.right_shift(vals.astype(np.uint16), 8) if arr.dtype == np.uint16 else vals.astype(np.uint8)
    return {
        "shape": list(arr.shape), "dtype": str(arr.dtype),
        "gray_min_p2_p50_p98_max": [float(x) if x is not None else None for x in (lo, p2, p50, p98, hi)],
        "unique_levels_gray": unique,
        "unique_levels_after_existing_uint16_shift": int(np.unique(d8).size) if d8.size else 0,
        "zero_fraction_gray": float((gray == 0).mean()),
        "depth_valid_fraction_zero_is_invalid": float(valid.mean()) if modality == "depth" else None,
        "valid_depth_quantiles": [float(x) for x in np.percentile(vals, [2, 50, 98]).tolist()] if modality == "depth" and vals.size else None,
    }


def resize_small(array, width: int = 160):
    from PIL import Image
    import numpy as np

    h, w = array.shape
    new_w = min(width, w)
    new_h = max(1, round(h * new_w / w))
    image = Image.fromarray(array.astype(np.float32), mode="F")
    return np.asarray(image.resize((new_w, new_h), Image.Resampling.BILINEAR), dtype=np.float32)


def edge_signal(gray, valid, width: int = 160):
    import numpy as np

    small = resize_small(gray, width)
    mask = resize_small(valid.astype(np.float32), width) > .5
    gy, gx = np.gradient(small)
    edge = np.hypot(gx, gy)
    # Exclude invalid areas and a one-pixel ring to avoid treating a hole's
    # boundary as a sensor feature.
    interior = mask.copy()
    interior[1:, :] &= mask[:-1, :]
    interior[:-1, :] &= mask[1:, :]
    interior[:, 1:] &= mask[:, :-1]
    interior[:, :-1] &= mask[:, 1:]
    if interior.sum() < 100:
        return edge, np.zeros_like(interior)
    vals = edge[interior]
    center = float(vals.mean())
    scale = float(vals.std())
    if scale < 1e-6:
        return edge, np.zeros_like(interior)
    signal = (edge - center) / scale
    signal[~interior] = 0
    return signal.astype(np.float32), interior


def shift_corr(a, ma, b, mb, max_shift: int = 8) -> dict:
    """Bounded normalized correlation of edge maps; shifts are B relative to A."""
    import numpy as np

    h, w = a.shape
    rows = []
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            ay0, ay1 = max(0, -dy), min(h, h - dy)
            ax0, ax1 = max(0, -dx), min(w, w - dx)
            by0, by1 = ay0 + dy, ay1 + dy
            bx0, bx1 = ax0 + dx, ax1 + dx
            if ay1 <= ay0 or ax1 <= ax0:
                continue
            mask = ma[ay0:ay1, ax0:ax1] & mb[by0:by1, bx0:bx1]
            if int(mask.sum()) < max(100, int(.03 * mask.size)):
                continue
            av = a[ay0:ay1, ax0:ax1][mask].astype(np.float64)
            bv = b[by0:by1, bx0:bx1][mask].astype(np.float64)
            av -= av.mean()
            bv -= bv.mean()
            denom = float(np.linalg.norm(av) * np.linalg.norm(bv))
            corr = float(np.dot(av, bv) / denom) if denom > 1e-12 else 0.0
            rows.append((corr, dx, dy))
    if not rows:
        return {"status": "insufficient_overlap", "shift_small_pixels": None, "zero_shift_corr": None,
                "peak_corr": None, "peak_to_second_ratio": None, "shift_full_pixels": None}
    zero = max((r[0] for r in rows if r[1] == 0 and r[2] == 0), default=None)
    rows.sort(reverse=True)
    peak = rows[0]
    second = next((r[0] for r in rows[1:] if abs(r[1] - peak[1]) > 1 or abs(r[2] - peak[2]) > 1), None)
    ratio = (peak[0] + 1.000001) / (second + 1.000001) if second is not None and second > -1 else None
    status = "weak_or_ambiguous"
    if peak[0] >= .25 and ratio is not None and ratio >= 1.03:
        status = "edge_translation_proxy"
    return {"status": status, "shift_small_pixels": [int(peak[1]), int(peak[2])],
            "peak_corr": peak[0], "zero_shift_corr": zero,
            "peak_improvement_over_zero": peak[0] - zero if zero is not None else None,
            "peak_to_second_ratio": ratio,
            "shift_full_pixels": None}  # caller supplies original-resolution scale


def load_r46(names: list[str], results_dirs: list[Path]) -> dict:
    by_image = {}
    files = []
    for directory in results_dirs:
        p = directory / "Final100-diagnostics.json"
        if not p.is_file():
            continue
        files.append({"path": str(p), "sha256": sha256(p)})
        rows = json.loads(p.read_text(encoding="utf-8"))
        for row in rows:
            if row.get("mode") != "actual" or row.get("image") not in names:
                continue
            for scale in row.get("scales", []):
                stride = str(scale.get("stride"))
                points = scale.get("points", [])
                if not points:
                    continue
                by_image.setdefault(row["image"], {})[stride] = {
                    "saturated_fraction_ge_095_mean_over_xy_points": statistics.fmean(
                        float(p["bound_fraction_ge_095"]) for p in points if "bound_fraction_ge_095" in p),
                    "saturated_fraction_ge_099_mean_over_xy_points": statistics.fmean(
                        float(p["bound_fraction_ge_099"]) for p in points if "bound_fraction_ge_099" in p),
                    "sampled_validity_mean_over_points": statistics.fmean(
                        float(p["sampled_validity"]["mean"]) for p in points if p.get("sampled_validity", {}).get("mean") is not None),
                    "offset_limit_input_pixels": 80,
                }
    return {"records": by_image, "diagnostic_files": files}


def rank_corr(xs: list[float], ys: list[float]) -> float | None:
    import numpy as np

    if len(xs) != len(ys) or len(xs) < 4:
        return None

    def ranks(vals):
        vals = np.asarray(vals)
        order = np.argsort(vals, kind="mergesort")
        out = np.empty(len(vals), dtype=np.float64)
        i = 0
        while i < len(vals):
            j = i + 1
            while j < len(vals) and vals[order[j]] == vals[order[i]]:
                j += 1
            out[order[i:j]] = (i + j - 1) / 2
            i = j
        return out

    rx, ry = ranks(xs), ranks(ys)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def sample_names(root: Path, limit: int) -> list[str]:
    visible = root / "visible"
    allowed = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    names = sorted(p.name for p in visible.iterdir() if p.is_file() and p.suffix.lower() in allowed)
    if not names:
        raise ValueError("Train2000/visible contains no files")
    if len(names) < limit:
        raise ValueError(f"Train2000/visible has {len(names)} supported images, fewer than requested {limit}")
    # Deterministic evenly spaced coverage across sorted stems, independent of
    # labels or model outcomes.
    if len(names) <= limit:
        return names
    import numpy as np
    ix = np.linspace(0, len(names) - 1, limit, dtype=int)
    return [names[i] for i in ix]


def main(args) -> None:
    if not sys.platform.startswith("linux"):
        raise RuntimeError("This CPU data survey must run on Tianxuan Linux")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be the empty string")
    if args.sample_images < 8 or args.sample_images > 128:
        raise ValueError("sample-images must be between 8 and 128")
    root = args.dataset.resolve(strict=True)
    if root.name != "Train2000" or any(part.lower().startswith("test1000") for part in root.parts):
        raise ValueError("dataset path must be the Train2000 root; Test1000 is forbidden")
    for modality in MODALITIES:
        if not (root / modality).is_dir():
            raise FileNotFoundError(root / modality)
    out = args.output.resolve()
    if root in out.parents or out == root:
        raise ValueError("output directory must be outside the dataset")
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    started = time.monotonic()
    names = sample_names(root, args.sample_images)
    r46_names = list(R46_FALLBACK_NAMES)
    source_manifest_sha = R46_MANIFEST_SHA256
    if args.r46_cpu02 and args.r46_cpu03:
        selected = []
        for path in (args.r46_cpu02 / "inputs.json", args.r46_cpu03 / "inputs.json"):
            if not path.is_file():
                raise FileNotFoundError(path)
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("manifest_sha256") != R46_MANIFEST_SHA256:
                raise ValueError(f"unexpected R46 manifest SHA in {path}")
            selected.extend(data["selected"])
        r46_names = list(dict.fromkeys(selected))
    selected_r46 = set(r46_names)
    all_names = list(dict.fromkeys(names + r46_names))

    rows = []
    file_hashes = {}
    raw_by_name = {}
    keep_arrays = set(r46_names)
    for name in all_names:
        item = {"name": name, "modalities": {}}
        retained = {} if name in keep_arrays else None
        for modality in MODALITIES:
            path = root / modality / name
            if not path.is_file():
                raise FileNotFoundError(f"missing paired {modality}: {path}")
            arr, pillow = read_image(path, modality)
            stats = raw_summary(arr, modality)
            stats["pillow_mode"] = pillow["mode"]
            stats["pillow_format"] = pillow["format"]
            stats["pillow_size"] = pillow["size"]
            stats["png_ihdr_bit_depth"] = png_ihdr_bit_depth(path)
            item["modalities"][modality] = stats
            item["modalities"][modality]["sha256"] = sha256(path)
            file_hashes[f"{modality}/{name}"] = item["modalities"][modality]["sha256"]
            if retained is not None:
                retained[modality] = arr
        dims = {m: item["modalities"][m]["shape"][:2] for m in MODALITIES}
        item["same_spatial_shape"] = len({tuple(x) for x in dims.values()}) == 1
        item["spatial_shapes"] = dims
        rows.append(item)
        if retained is not None:
            raw_by_name[name] = retained
    sample_set = set(names)
    summary = {"population_images": len([p for p in (root / "visible").iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}]),
               "sample_images": len(names), "deterministic_selection": "evenly spaced indices across sorted Train2000/visible filenames",
               "paired_files_read": len(all_names), "r46_overlap_in_distribution_sample": len(sample_set & selected_r46),
               "by_modality": {}}
    for modality in MODALITIES:
        entries = [r["modalities"][modality] for r in rows if r["name"] in sample_set]
        summary["by_modality"][modality] = {
            "files": len(entries), "dtypes": dict(Counter(e["dtype"] for e in entries)),
            "pillow_modes": dict(Counter(e["pillow_mode"] for e in entries)),
            "png_ihdr_bit_depths": dict(Counter(str(e["png_ihdr_bit_depth"]) for e in entries if e["png_ihdr_bit_depth"] is not None)),
            "opencv_decoded_dtypes": dict(Counter(e["dtype"] for e in entries)),
            "resolutions": dict(Counter(f"{e['shape'][1]}x{e['shape'][0]}" for e in entries)),
            "zero_fraction_per_image": quantiles([e["zero_fraction_gray"] for e in entries]),
            "unique_levels_per_image": quantiles([e["unique_levels_gray"] for e in entries]),
            "unique_levels_after_loader_shift_per_image": quantiles([e["unique_levels_after_existing_uint16_shift"] for e in entries]),
            "depth_valid_fraction_per_image": quantiles([e["depth_valid_fraction_zero_is_invalid"] for e in entries if e["depth_valid_fraction_zero_is_invalid"] is not None]),
            "depth_valid_quantiles_by_pixel_samples": {"p2_median": quantiles([e["valid_depth_quantiles"][0] for e in entries if e["valid_depth_quantiles"]])["p50"],
                                                       "p50_median": quantiles([e["valid_depth_quantiles"][1] for e in entries if e["valid_depth_quantiles"]])["p50"],
                                                       "p98_median": quantiles([e["valid_depth_quantiles"][2] for e in entries if e["valid_depth_quantiles"]])["p50"]},
        }

    registration = []
    reg_names = [n for n in r46_names if n in raw_by_name]
    for name in reg_names:
        item = {"name": name, "pairs": {}}
        gray, valid = {}, {}
        for modality in MODALITIES:
            gray[modality], valid[modality] = as_gray(raw_by_name[name][modality], modality)
        base_shape = gray["visible"].shape
        item["same_spatial_shape"] = all(gray[m].shape == base_shape for m in MODALITIES)
        if item["same_spatial_shape"]:
            small, masks = {}, {}
            for modality in MODALITIES:
                small[modality], masks[modality] = edge_signal(gray[modality], valid[modality])
            for a, b in (("visible", "infrared"), ("visible", "depth"), ("infrared", "depth")):
                result = shift_corr(small[a], masks[a], small[b], masks[b])
                if result["shift_small_pixels"] is not None:
                    sw = min(160, base_shape[1])
                    sh = max(1, round(base_shape[0] * sw / base_shape[1]))
                    result["shift_full_pixels"] = [round(result["shift_small_pixels"][0] * base_shape[1] / sw, 2),
                                                   round(result["shift_small_pixels"][1] * base_shape[0] / sh, 2)]
                item["pairs"][f"{a}_to_{b}"] = result
        else:
            item["pairs"] = {"status": "spatial_shape_mismatch"}
        registration.append(item)

    r46 = load_r46(r46_names, [args.r46_cpu02, args.r46_cpu03] if args.r46_cpu02 and args.r46_cpu03 else [])
    joined = []
    for row in registration:
        scale_info = r46["records"].get(row["name"], {})
        joined.append({"name": row["name"], "registration": row["pairs"], "offsets_by_stride": scale_info})
    correlation = {}
    for pair in ("visible_to_infrared", "visible_to_depth", "infrared_to_depth"):
        observations = []
        for row in joined:
            reg = row["registration"].get(pair, {})
            shift = reg.get("shift_full_pixels")
            if reg.get("status") not in ("edge_translation_proxy", "weak_or_ambiguous") or shift is None:
                continue
            for stride, values in row["offsets_by_stride"].items():
                observations.append((math.hypot(*shift), float(values["saturated_fraction_ge_095_mean_over_xy_points"]), stride))
        correlation[pair] = {}
        for stride in ("8", "16", "32"):
            pairs = [(x, y) for x, y, s in observations if s == stride]
            correlation[pair][stride] = {"n_images": len(pairs), "spearman_abs_proxy_shift_vs_saturation": rank_corr([p[0] for p in pairs], [p[1] for p in pairs]),
                                         "interpretation": "descriptive only; n is at most 8 and edge shift is not physical calibration error"}

    source_paths = [root / modality / name for name in all_names for modality in MODALITIES]
    import cv2
    import PIL
    report = {
        "schema": "mmd-r47-depth-geometry-v1", "status": "complete", "created_unix": time.time(),
        "scope": {"dataset_root": str(root), "dataset_name_required": "Train2000", "test1000_read": False,
                  "labels_read": False, "model_or_checkpoint_loaded": False, "cuda_used": False,
                  "sample_limit": args.sample_images, "r46_names": r46_names, "r46_manifest_sha256": source_manifest_sha,
                  "r46_cpu_diagnostic_sources": r46["diagnostic_files"]},
        "runtime": {"platform": platform.platform(), "python": sys.version.split()[0],
                    "pillow_version": PIL.__version__, "opencv_version": cv2.__version__,
                    "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                    "numeric_threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS")},
                    "elapsed_seconds": round(time.monotonic() - started, 3)},
        "sampling_summary": summary,
        "per_image": rows,
        "cross_modal_edge_translation_proxies": registration,
        "r46_offset_saturation_join": joined,
        "proxy_shift_saturation_rank_correlations": correlation,
        "input_sha256": file_hashes,
        "input_hash_manifest_sha256": hashlib.sha256(json.dumps(file_hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "limitations": [
            "Depth units, calibration, sensor identity, acquisition registration and the meaning of zero are not established by image arrays.",
            "Evenly spaced filename sampling is descriptive, not a scene-stratified or random estimate; R46 registration uses only its fixed eight images.",
            "Gradient-magnitude correlation is an alignment proxy. Parallax, moving objects, modality-specific texture, depth holes, resolution and resize can change the peak.",
            "The offset-versus-shift correlation has at most eight observations per stride and cannot establish that physical misalignment caused learned offset saturation.",
            "R46 offset saturation is a learned response of frozen RGBIR checkpoints, not a measured sensor displacement; source-image shift and learned sampling offset need not match.",
        ],
    }
    report["source_manifest_sha256"] = hashlib.sha256("\n".join(f"{p.relative_to(root)} {file_hashes[str(p.relative_to(root))]}" for p in source_paths).encode()).hexdigest()
    save(out / "depth_geometry.json", report)
    print(json.dumps({"status": "complete", "output": str(out / "depth_geometry.json"),
                      "sample_images": len(names), "r46_images": len(registration),
                      "elapsed_seconds": report["runtime"]["elapsed_seconds"]}, ensure_ascii=False), flush=True)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, required=True, help="Train2000 directory only")
    ap.add_argument("--output", type=Path, required=True, help="New output directory outside dataset")
    ap.add_argument("--sample-images", type=int, default=64, help="Deterministic evenly spaced train image sample, 8..128")
    ap.add_argument("--r46-cpu02", type=Path, help="R46 cpu-02 results directory on Tianxuan")
    ap.add_argument("--r46-cpu03", type=Path, help="R46 cpu-03 results directory on Tianxuan")
    args = ap.parse_args()
    if bool(args.r46_cpu02) != bool(args.r46_cpu03):
        ap.error("provide both --r46-cpu02 and --r46-cpu03, or neither")
    return args


if __name__ == "__main__":
    main(parse_args())
