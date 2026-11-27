"""Convert the fixed 1400/600 split (YOLO labels) into COCO JSON for the original D-FINE, plus its custom config.

Reads the same .e02-split lists and Train2000 labels as train_bt.py, so the split is identical. Category ids are the 12
contest class ids 0..11 in CLASSES order (remap_mscoco_category stays False). Images are referenced by file name inside
datasets/Train2000/visible, so nothing is copied. Test1000 is never touched.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path, PureWindowsPath

import cv2

from e05_competition_eval import CLASSES
from train_bt import verify_split


def read_lines(path):
    return [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def build(names, dataset, first_image_id=1):
    images, annotations = [], []
    ann_id = 1
    for offset, name in enumerate(names):
        image_id = first_image_id + offset
        frame = cv2.imread(str(dataset / "visible" / name), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"Cannot decode {name}")
        height, width = frame.shape[:2]
        images.append({"id": image_id, "file_name": name, "width": width, "height": height})
        for line in (dataset / "labels" / f"{Path(name).stem}.txt").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            cls, cx, cy, bw, bh = line.split()[:5]
            w, h = float(bw) * width, float(bh) * height
            x, y = float(cx) * width - w / 2, float(cy) * height - h / 2
            x1, y1, x2, y2 = max(0.0, x), max(0.0, y), min(float(width), x + w), min(float(height), y + h)
            if x2 - x1 < 1e-3 or y2 - y1 < 1e-3:
                continue
            annotations.append({"id": ann_id, "image_id": image_id, "category_id": int(cls),
                                "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1), "iscrowd": 0})
            ann_id += 1
    return {"images": images, "annotations": annotations,
            "categories": [{"id": i, "name": name} for i, name in enumerate(CLASSES)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/Train2000"))
    parser.add_argument("--split-dir", type=Path, default=Path(".e02-split"))
    parser.add_argument("--output", type=Path, required=True, help="New directory for train.json / val.json")
    args = parser.parse_args()
    verify_split(args.split_dir)
    dataset = args.dataset.resolve(strict=True)
    train = [PureWindowsPath(x).name for x in read_lines(args.split_dir / "multimodal_train_70.txt")]
    val = [PureWindowsPath(x).name for x in read_lines(args.split_dir / "multimodal_val_30.txt")]
    if len(train) != 1400 or len(val) != 600 or {n.casefold() for n in train} & {n.casefold() for n in val}:
        raise ValueError("Expected the disjoint fixed 1400/600 split")
    args.output.mkdir(parents=True)
    record = {"dataset": dataset.as_posix(), "classes": list(CLASSES)}
    for name, names in (("train", train), ("val", val)):
        data = build(names, dataset)
        path = args.output / f"{name}.json"
        path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        record[name] = {"images": len(data["images"]), "annotations": len(data["annotations"]),
                        "sha256": sha256(path.read_bytes()).hexdigest()}
        print(f"{name}: {record[name]}", flush=True)
    (args.output / "conversion.json").write_text(json.dumps(record, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
