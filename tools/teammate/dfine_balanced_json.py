"""Class-balanced (upsample-only) COCO train json for D-FINE, using exactly the E4 recipe of make_balanced_list.py.

Same rule as E4 (target = median class instances, max_repeat 4, no downsampling, seed 0), applied to the SAME 1400-image train list, so the
row count must equal E4's 2158. Repeated images get fresh image ids and copies of their annotations. Holdout images are never touched
(verify_split + disjointness check). Optional --verify-only prints counts without writing.
"""

import argparse
import json
from collections import Counter
from pathlib import Path, PureWindowsPath

from make_balanced_list import class_totals, image_counts, read_lines, repeat_counts, resulting_totals

E4_ROWS = 2158


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=Path("datasets/Train2000"))
    p.add_argument("--split-dir", type=Path, default=Path(".e02-split"))
    p.add_argument("--coco-train", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    dataset = a.dataset.resolve(strict=True)
    names = [PureWindowsPath(x).name for x in read_lines(a.split_dir / "multimodal_train_70.txt")]
    val = {PureWindowsPath(x).name.casefold() for x in read_lines(a.split_dir / "multimodal_val_30.txt")}
    if len(names) != 1400 or {n.casefold() for n in names} & val:
        raise ValueError("Expected the disjoint fixed 1400/600 split")
    counts = [image_counts(dataset, n) for n in names]
    repeats = repeat_counts(counts, None, 4, 0, False)
    if sum(repeats) != E4_ROWS:
        raise ValueError(f"row count {sum(repeats)} differs from the E4 list ({E4_ROWS})")
    coco = json.loads(a.coco_train.read_text(encoding="utf-8"))
    by_name = {im["file_name"]: im for im in coco["images"]}
    anns = {}
    for an in coco["annotations"]:
        anns.setdefault(an["image_id"], []).append(an)
    images, annotations, next_img, next_ann = [], [], 1, 1
    for name, n in zip(names, repeats):
        src = by_name[name]
        for _ in range(n):
            images.append({**src, "id": next_img})
            for an in anns.get(src["id"], []):
                annotations.append({**an, "id": next_ann, "image_id": next_img})
                next_ann += 1
            next_img += 1
    out = {"images": images, "annotations": annotations, "categories": coco["categories"]}
    a.output.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    before = Counter(an["category_id"] for an in coco["annotations"])
    after = Counter(an["category_id"] for an in annotations)
    print(f"{len(names)} images -> {len(images)} rows, {len(annotations)} annotations (was {len(coco['annotations'])})")
    print("instances per class before -> after:", {c: f"{before[c]}->{after[c]}" for c in sorted(before)})
    print("label-file totals check:", dict(sorted(resulting_totals(counts, repeats).items())) == dict(sorted(after.items())))


if __name__ == "__main__":
    main()
