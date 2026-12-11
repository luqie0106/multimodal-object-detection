"""Pure conversion from native ECDet PostProcessor output to MMD normalized rows.

``native_to_rows`` is the same clamp/normalize arithmetic used by the admitted
final06 export (export_score_archive.py), kept here as a pure function so it
can be tested end to end against the unified scorer. ``nms_top100`` applies the
frozen protocol (class-aware NMS IoU 0.7, then Top100 by confidence).
"""
from __future__ import annotations

import math

NMS_IOU = 0.7
MAX_BOXES = 100


def native_to_rows(result: dict, width: float, height: float) -> list[list[float]]:
    """result: native {'labels','boxes'(xyxy px, W x H frame),'scores'} for ONE image."""
    labels = result["labels"].detach().cpu().tolist()
    boxes = result["boxes"].detach().float().cpu().tolist()
    scores = result["scores"].detach().float().cpu().tolist()
    rows = []
    for label, box, score in zip(labels, boxes, scores):
        values = [float(v) for v in (*box, score)]
        if not all(math.isfinite(v) for v in values):
            raise FloatingPointError("non-finite postprocessor output")
        x1, y1, x2, y2, confidence = values
        x1, x2 = max(0.0, min(width, x1)), max(0.0, min(width, x2))
        y1, y2 = max(0.0, min(height, y1)), max(0.0, min(height, y2))
        if not (0 <= int(label) < 12 and x2 > x1 and y2 > y1 and 0.0 <= confidence <= 1.0):
            continue
        rows.append([int(label), (x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
                     (x2 - x1) / width, (y2 - y1) / height, confidence])
    return rows


def nms_top100(rows: list[list[float]], torch, iou: float = NMS_IOU,
               max_boxes: int = MAX_BOXES) -> list[list[float]]:
    """Class-aware NMS (frozen iou=0.7) then Top100; raw Top300 rows stay with the caller."""
    import torchvision

    if not rows:
        return []
    data = torch.tensor(rows, dtype=torch.float32)
    cx, cy, w, h = data[:, 1], data[:, 2], data[:, 3], data[:, 4]
    xyxy = torch.stack((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), dim=1)
    keep = torchvision.ops.batched_nms(xyxy, data[:, 5], data[:, 0].long(), iou)
    keep = keep[torch.argsort(data[keep, 5], descending=True, stable=True)][:max_boxes]
    return [rows[int(i)] for i in keep.tolist()]
