"""Read-only statistics of the labeled Train2000 set, plus input consistency of Test1000 when requested."""

import argparse
from collections import Counter
import json
from pathlib import Path, PureWindowsPath
from statistics import median, quantiles
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e05_competition_eval import CLASSES  # noqa: E402

SIZE_BUCKETS = (("small", 32), ("medium", 96), ("large", float("inf")))  # COCO bounds on sqrt(area) in pixels


def read_lines(path):
    return [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def percentiles(values):
    cuts = quantiles(values, n=100, method="inclusive")
    return {"min": min(values), "p5": cuts[4], "p50": cuts[49], "p95": cuts[94], "max": max(values)}


def label_stats(dataset, splits):
    """Per class instance and image counts per split, pixel-size buckets, boxes per image, resolutions."""
    from PIL import Image

    per_split = {name: {"instances": Counter(), "images": Counter()} for name in (*splits, "all")}
    sizes = {name: Counter() for name in CLASSES}
    pixel_w, pixel_h, per_image, resolutions = [], [], [], Counter()
    members = {}
    for split, lines in splits.items():
        for line in lines:
            members.setdefault(PureWindowsPath(line).name, []).append(split)
    for name, memberships in sorted(members.items()):
        with Image.open(dataset / "visible" / name) as image:
            width, height = image.size
        resolutions[f"{width}x{height}"] += 1
        rows = [row.split() for row in (dataset / "labels" / f"{Path(name).stem}.txt").read_text().splitlines() if row.strip()]
        per_image.append(len(rows))
        classes = {int(row[0]) for row in rows}
        for split in (*memberships, "all"):
            per_split[split]["images"].update(CLASSES[c] for c in classes)
            per_split[split]["instances"].update(CLASSES[int(row[0])] for row in rows)
        for row in rows:
            w, h = float(row[3]) * width, float(row[4]) * height
            pixel_w.append(w)
            pixel_h.append(h)
            side = (w * h) ** 0.5
            sizes[CLASSES[int(row[0])]][next(label for label, bound in SIZE_BUCKETS if side < bound)] += 1
    overall = Counter()
    for counts in sizes.values():
        overall.update(counts)
    return {
        "images": len(members), "boxes": sum(per_image), "resolutions": dict(resolutions),
        "per_split": {k: {m: dict(c) for m, c in v.items()} for k, v in per_split.items()},
        "size_buckets_by_class": {k: dict(v) for k, v in sizes.items()}, "size_buckets": dict(overall),
        "box_width_px": percentiles(pixel_w), "box_height_px": percentiles(pixel_h),
        "boxes_per_image": {**percentiles(per_image), "images_over_100": sum(n > 100 for n in per_image)},
    }


def depth_stats(files):
    """Raw range and the information kept by the training loader's conversion (uint16 >> 8) versus min-max."""
    import cv2
    import numpy as np

    dtypes, channels = Counter(), Counter()
    low, high, zero, raw, shifted, minmax = [], [], [], [], [], []
    for file in files:
        depth = cv2.imread(str(file), cv2.IMREAD_UNCHANGED)
        dtypes[str(depth.dtype)] += 1
        channels[1 if depth.ndim == 2 else depth.shape[2]] += 1
        if depth.ndim == 3:
            depth = cv2.cvtColor(depth, cv2.COLOR_BGR2GRAY if depth.shape[2] == 3 else cv2.COLOR_BGRA2GRAY)
        low.append(int(depth.min()))
        high.append(int(depth.max()))
        zero.append(float((depth == 0).mean()))
        raw.append(len(np.unique(depth)))
        shifted.append(len(np.unique(depth >> 8 if depth.dtype == np.uint16 else depth)))
        span = max(int(depth.max()) - int(depth.min()), 1)
        minmax.append(len(np.unique(((depth.astype(np.float64) - int(depth.min())) * 255 / span).astype(np.uint8))))
    return {
        "files": len(files), "dtypes": dict(dtypes), "channels": dict(channels),
        "per_image_min": percentiles(low), "per_image_max": percentiles(high), "zero_fraction_mean": sum(zero) / len(zero),
        "unique_levels_median": {"raw": median(raw), "after_loader_shift": median(shifted), "after_minmax_255": median(minmax)},
        "images_with_at_most_16_levels_after_loader_shift": sum(n <= 16 for n in shifted),
    }


def infrared_stats(files):
    import cv2
    import numpy as np

    identical = single = 0
    for file in files:
        image = cv2.imread(str(file), cv2.IMREAD_UNCHANGED)
        if image.ndim == 2:
            single += 1
        else:
            identical += bool(np.array_equal(image[..., 0], image[..., 1]) and np.array_equal(image[..., 1], image[..., 2]))
    return {"files": len(files), "single_channel_files": single, "three_identical_channels": identical}


def test_stats(test, limit):
    """Only input format consistency; no label or class statistics exist for the test set."""
    import cv2
    from PIL import Image

    result = {}
    for modality in ("visible", "infrared", "depth"):
        files = sorted((test / modality).iterdir())
        sample = files[:limit] if limit else files
        resolutions = Counter()
        for file in sample:
            with Image.open(file) as image:
                resolutions[f"{image.size[0]}x{image.size[1]}"] += 1
        result[modality] = {"files": len(files), "resolutions": dict(resolutions)}
    result["depth_dtypes"] = dict(Counter(
        str(cv2.imread(str(f), cv2.IMREAD_UNCHANGED).dtype) for f in (sorted((test / "depth").iterdir())[:limit] if limit else sorted((test / "depth").iterdir()))
    ))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Train2000")
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--test-dataset", type=Path, help="Test1000, input format checks only")
    parser.add_argument("--limit", type=int, default=0, help="Cap image-reading statistics at N files (0 = all)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dataset = args.dataset.resolve(strict=True)
    splits = {"train": read_lines(args.split_dir / "multimodal_train_70.txt"), "val": read_lines(args.split_dir / "multimodal_val_30.txt")}
    names = sorted({PureWindowsPath(line).name for lines in splits.values() for line in lines})
    sample = names[:args.limit] if args.limit else names
    report = {
        "labels": label_stats(dataset, splits),
        "depth": depth_stats([dataset / "depth" / n for n in sample]),
        "infrared": infrared_stats([dataset / "infrared" / n for n in sample]),
    }
    if args.test_dataset:
        report["test_inputs"] = test_stats(args.test_dataset.resolve(strict=True), args.limit)
    args.output.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
