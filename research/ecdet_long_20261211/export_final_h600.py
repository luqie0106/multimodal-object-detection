"""Final-EMA H600 export + unified scoring, called in-process by train_formal.py.

Runs under the formal entrypoint's GPU lock (no lock gap between training and
export). Same arithmetic as the admitted final06 export: BF16 autocast forward,
FP32 outputs into the native PostProcessor, native->normalized rows via
``ecdet_adapter.native_to_rows``. Raw Top300 rows are always persisted; the
primary scored view is class-aware NMS 0.7 -> Top100 (frozen protocol).
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

from ecdet_adapter import NMS_IOU, native_to_rows, nms_top100

CONF_FLOOR = 0.001  # e06_inference_eval PRIMARY collection threshold


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run_export(module, postprocessor, val_loader, ann_path: Path, out_dir: Path, *, torch,
               repo_root: Path, expected_images: int = 600, max_images: int | None = None,
               label: str = "final_ema_h600", ir_mode: str = "real") -> dict[str, Any]:
    sys.path.insert(0, str(repo_root))
    import e05_competition_eval as Eval

    annotation = json.loads(ann_path.read_text(encoding="utf-8"))
    images = {int(r["id"]): r for r in annotation["images"]}
    if max_images is None and len(images) != expected_images:
        raise ValueError(f"annotation has {len(images)} images, expected {expected_images}")
    truth, raw_rows, seen = {}, {}, {}
    from irx_data import ir_stem, IMAGENET_MEAN, IMAGENET_STD
    if ir_mode not in ("real", "zero", "shuffle") or val_loader.persistent_workers:
        raise ValueError("unexpected H600 view or a stale-worker permutation risk")
    val_loader.dataset.permute_ir = ir_mode == "shuffle"
    module.eval()
    started = time.perf_counter()
    with torch.inference_mode():
        for samples, targets in val_loader:
            if tuple(samples.shape[:2]) != (1, 6):
                raise ValueError(f"expected one RGB+IR image per batch, got {tuple(samples.shape)}")
            image_id = int(targets[0]["image_id"].item())
            image = images.get(image_id)
            if image is None or image_id in seen:
                raise ValueError(f"unknown or duplicate image_id {image_id}")
            width, height = float(image["width"]), float(image["height"])
            orig = targets[0]["orig_size"].tolist()  # dataset convention [w, h]
            if [float(orig[0]), float(orig[1])] != [width, height]:
                raise ValueError(f"orig_size {orig} != annotation (w,h) {(width, height)} for {image_id}")
            if ir_mode == "zero":
                ir_stem.black_ir_(samples, IMAGENET_MEAN, IMAGENET_STD)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = module(samples.to("cuda"))
            logits, boxes = outputs["pred_logits"].float(), outputs["pred_boxes"].float()
            if not (torch.isfinite(logits).all() and torch.isfinite(boxes).all()):
                raise FloatingPointError(f"non-finite raw output for image_id={image_id}")
            size = torch.tensor([[width, height]], dtype=torch.float32, device="cuda")
            result = postprocessor({"pred_logits": logits, "pred_boxes": boxes}, size)[0]
            name = str(image["file_name"])
            seen[image_id] = name
            raw_rows[Path(name).stem] = native_to_rows(result, width, height)
            truth[Path(name).stem] = []
            if max_images is not None and len(seen) >= max_images:
                break
    elapsed = time.perf_counter() - started
    if max_images is None:
        if set(seen) != set(images) or len(set(seen.values())) != expected_images:
            raise ValueError("exported image identities do not match the H600 annotation exactly")
    for row in annotation["annotations"]:
        image_id = int(row["image_id"])
        if image_id not in seen:
            continue
        image = images[image_id]
        x, y, w, h = (float(v) for v in row["bbox"])
        iw, ih = float(image["width"]), float(image["height"])
        truth[Path(seen[image_id]).stem].append(
            Eval.Box(int(row["category_id"]), ((x + w / 2) / iw, (y + h / 2) / ih, w / iw, h / ih)))
    nms_rows = {k: nms_top100([r for r in v if r[5] >= CONF_FLOOR], torch) for k, v in raw_rows.items()}

    def boxes_of(rows_by_image):
        return {k: [Eval.Box(int(r[0]), tuple(r[1:5]), float(r[5])) for r in v]
                for k, v in rows_by_image.items()}

    primary = Eval.score_competition(truth, boxes_of(nms_rows))
    raw_view = Eval.score_competition(truth, boxes_of(raw_rows))
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path, nms_path = out_dir / f"{label}_raw_top300.json", out_dir / f"{label}_nms70_top100.json"
    for path, payload in ((raw_path, raw_rows), (nms_path, nms_rows)):
        path.write_text(json.dumps({"images": seen_names(seen), "rows": payload}) + "\n", encoding="utf-8")
    receipt = {
        "status": "scored", "label": label, "images": len(seen), "full_h600": max_images is None,
        "ground_truth_boxes": sum(len(v) for v in truth.values()),
        "raw_top300_rows": sum(len(v) for v in raw_rows.values()),
        "nms70_top100_rows": sum(len(v) for v in nms_rows.values()),
        "protocol": {"nms_iou": NMS_IOU, "class_aware": True, "conf_floor": CONF_FLOOR, "max_boxes": 100,
                     "scorer": "e05_competition_eval.score_competition"},
        "primary_metrics_nms70_top100": primary, "diagnostic_metrics_raw_top300_scorer_top100": raw_view,
        "inference_seconds": elapsed, "annotation_sha256": _sha256(ann_path),
        "raw_sha256": _sha256(raw_path), "nms_sha256": _sha256(nms_path),
        "ema_used": True, "ir_mode": ir_mode, "test1000_read": False,
    }
    (out_dir / f"{label}_score.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def seen_names(seen: dict[int, str]) -> dict[str, str]:
    return {str(k): v for k, v in sorted(seen.items())}
