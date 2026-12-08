"""Small numpy helpers shared by the R9 CPU diagnostics (no GPU, no Test1000)."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SCENES = Path("runs/val/mmd-r4a-scene-reviewed.json")
SCENE_LISTS = Path("runs/val/mmd-r4-claude-diagnostics/scene_lists.json")
CLASSES = ("person", "boat", "animal", "seat", "sign", "bicycle", "car", "ball", "light", "garbage can", "uav", "tricycle")


def arr(rows):
    """Box list -> (cls[n], xyxy[n,4], conf[n])."""
    if not rows:
        return np.zeros(0, int), np.zeros((0, 4)), np.zeros(0)
    c = np.array([b.category for b in rows])
    xyxy = np.array([b.xyxy for b in rows], float)
    s = np.array([b.confidence for b in rows], float)
    return c, xyxy, s


def iou_matrix(a, b):
    """a[n,4], b[m,4] xyxy -> iou[n,m]."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = aa[:, None] + ab[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def same_class_iou(gt_rows, pred_rows):
    """IoU[n_pred, n_gt], zero where class differs."""
    gc, gx, _ = arr(gt_rows)
    pc, px, _ = arr(pred_rows)
    m = iou_matrix(px, gx)
    if m.size:
        m = m * (pc[:, None] == gc[None, :])
    return m


def scene_map():
    return json.loads(SCENES.read_bytes())["scene_groups"]


def novel_set():
    return set(json.loads(SCENE_LISTS.read_bytes())["novel"])


def gt_area_band(box):
    """Normalized-area bands (resolution-free proxy); thresholds are fixed, not fitted."""
    area = (box.xyxy[2] - box.xyxy[0]) * (box.xyxy[3] - box.xyxy[1])
    return "small" if area < 0.001 else ("medium" if area < 0.01 else "large")


def spearman(x, y):
    from scipy.stats import spearmanr

    if len(x) < 3:
        return None
    return float(spearmanr(x, y).statistic)


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
