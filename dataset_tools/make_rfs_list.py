"""Write a training list with repeated rows for images that contain rare classes (repeat factor sampling)."""

import argparse
from collections import Counter
from math import sqrt
from pathlib import Path, PureWindowsPath


def read_lines(path):
    return [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def image_classes(dataset, line):
    label = dataset / "labels" / f"{PureWindowsPath(line).stem}.txt"
    return {int(row.split()[0]) for row in label.read_text(encoding="utf-8").splitlines() if row.strip()}


def repeat_counts(classes_per_image, threshold):
    """Per image repeat count: round(max over its classes of max(1, sqrt(threshold / class image frequency)))."""
    frequency = Counter(c for classes in classes_per_image for c in classes)
    total = len(classes_per_image)
    factor = {c: max(1.0, sqrt(threshold / (n / total))) for c, n in frequency.items()}
    return [round(max((factor[c] for c in classes), default=1.0)) for classes in classes_per_image]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Train2000")
    parser.add_argument("--train-list", type=Path, required=True, help="Training split only; never include the holdout")
    parser.add_argument("--threshold", type=float, required=True, help="Class image frequency below which rows repeat")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lines = read_lines(args.train_list)
    dataset = args.dataset.resolve(strict=True)
    repeats = repeat_counts([image_classes(dataset, line) for line in lines], args.threshold)
    args.output.write_text("".join(f"{line}\n" * n for line, n in zip(lines, repeats)), encoding="utf-8")
    print(f"{len(lines)} images -> {sum(repeats)} rows, repeat histogram {dict(sorted(Counter(repeats).items()))}")


if __name__ == "__main__":
    main()
