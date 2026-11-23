"""Write a training list that approximately balances per-class instance counts (same row format as make_rfs_list.py).

Each image gets a scale x = max over its classes of target / class_instances, capped at --max-repeat. By default
x = max(1, scale): rare-class images repeat up to the cap, nothing is dropped, so rows >= images. With --downsample
the floor is removed: head-class-only images are kept with probability x < 1 (seeded, deterministic). Images without
labels are kept once either way. An image holding both a rare and a head class follows the rare class, so head
classes can still overshoot the target; the printed before/after counts show how close it got.
"""

import argparse
from collections import Counter
from pathlib import Path, PureWindowsPath
from random import Random
from statistics import median


def read_lines(path):
    return [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def image_counts(dataset, line):
    """Instances per class in one image's label file; a missing file raises instead of reading as empty."""
    label = dataset / "labels" / f"{PureWindowsPath(line).stem}.txt"
    return Counter(int(row.split()[0]) for row in label.read_text(encoding="utf-8").splitlines() if row.strip())


def class_totals(counts_per_image):
    totals = Counter()
    for counts in counts_per_image:
        totals.update(counts)
    return totals


def repeat_counts(counts_per_image, target=None, max_repeat=4, seed=0, downsample=False):
    """Per image row count. target defaults to the median class instance count; only downsample=True can yield 0."""
    if max_repeat < 1:
        raise ValueError("max_repeat must be at least 1")
    totals = class_totals(counts_per_image)
    if target is None:
        target = median(totals.values()) if totals else 1
    scale = {c: target / n for c, n in totals.items()}
    rng = Random(seed)
    repeats = []
    for counts in counts_per_image:
        x = min(float(max_repeat), max((scale[c] for c in counts), default=1.0))
        if not downsample:
            x = max(1.0, x)
        repeats.append(int(x) + (rng.random() < x - int(x)))
    return repeats


def resulting_totals(counts_per_image, repeats):
    totals = Counter()
    for counts, n in zip(counts_per_image, repeats):
        for c, k in counts.items():
            totals[c] += k * n
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Train2000")
    parser.add_argument("--train-list", type=Path, required=True, help="Training split only; never include the holdout")
    parser.add_argument("--target", type=float, help="Instances per class to aim for (default: median class count)")
    parser.add_argument("--max-repeat", type=int, default=4, help="Most rows one image may produce")
    parser.add_argument("--downsample", action="store_true", help="Also thin images of over-represented classes")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lines = read_lines(args.train_list)
    dataset = args.dataset.resolve(strict=True)
    counts = [image_counts(dataset, line) for line in lines]
    repeats = repeat_counts(counts, args.target, args.max_repeat, args.seed, args.downsample)
    args.output.write_text("".join(f"{line}\n" * n for line, n in zip(lines, repeats)), encoding="utf-8")
    print(f"{len(lines)} images -> {sum(repeats)} rows, repeat histogram {dict(sorted(Counter(repeats).items()))}")
    before, after = class_totals(counts), resulting_totals(counts, repeats)
    print("class instances before -> after:", {c: f"{before[c]}->{after[c]}" for c in sorted(before)})


if __name__ == "__main__":
    main()
