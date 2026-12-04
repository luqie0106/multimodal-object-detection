"""Reusable NumPy box-level diagnostics for fixed prediction banks.

For each GT and bank, the helper selects its highest same-class-IoU candidate.
These independent GT-wise maxima describe available geometry; they do not form
one-to-one detections, attainable recall/AP, or evidence that two banks are
independent or that their gains add under fusion. Residual correlations are
conditional diagnostics and cannot establish causal complementarity.
"""
from __future__ import annotations

import numpy as np

from r9_cpu.util import same_class_iou

IOU_MATCH = 0.5
RESIDUAL_NAMES = (
    "dx_over_gt_width",
    "dy_over_gt_height",
    "log_width_ratio",
    "log_height_ratio",
    "dx_pixels",
    "dy_pixels",
)


def _finite_float(value):
    value = float(value)
    return value if np.isfinite(value) else None


def _summary(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"count": 0, "mean": None, "median": None, "p10": None,
                "p90": None, "signed_bias": None, "mean_absolute": None,
                "median_absolute": None}
    absolute = np.abs(values)
    return {
        "count": int(len(values)),
        "mean": _finite_float(np.mean(values)),
        "median": _finite_float(np.median(values)),
        "p10": _finite_float(np.percentile(values, 10)),
        "p90": _finite_float(np.percentile(values, 90)),
        "signed_bias": _finite_float(np.mean(values)),
        "mean_absolute": _finite_float(np.mean(absolute)),
        "median_absolute": _finite_float(np.median(absolute)),
    }


def _pearson(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return _finite_float(np.corrcoef(x, y)[0, 1])


def localization(truth, banks, dims):
    """Summarize per-GT best-box localization and pairwise residual relations.

    Args:
        truth: ``{stem: [Box, ...]}`` ground-truth rows.
        banks: ``{bank_name: {stem: [Box, ...]}}`` raw or processed prediction banks.
        dims: ``{stem: (image_width, image_height)}`` in original image pixels.

    Returns:
        ``(summary, arrays)``. Arrays are aligned to deterministic flattened GT
        order and use ``stems``, ``gt_index``, ``gt_image_index``, and nested
        per-bank ``iou``, ``residual`` (N x 4), and ``residual_pixels`` (N x 2)
        mappings. Residual arrays contain NaN where best same-class IoU is below
        0.5; callers may save them to NPZ while keeping summary JSON finite.

    Each GT independently chooses its best candidate, so several GTs can select
    the same prediction. This intentionally measures candidate geometry and must
    not be interpreted as one-to-one recall, a realizable fused output, or
    independent evidence. Correlations and directional agreement are descriptive;
    they do not establish that gains are causal or additive after WBF/reranking.
    """
    stems = []
    gt_image_index = []
    gt_local_index = []
    gt_rows = []
    dimensions = []
    image_index = {}
    for stem, rows in truth.items():
        if stem not in dims:
            raise KeyError(f"Missing original image dimensions: {stem}")
        width, height = map(float, dims[stem])
        if not np.isfinite(width) or not np.isfinite(height) or width <= 0 or height <= 0:
            raise ValueError(f"Invalid original image dimensions: {stem}")
        image_index[stem] = len(image_index)
        for local_index, box in enumerate(rows):
            stems.append(str(stem))
            gt_image_index.append(image_index[stem])
            gt_local_index.append(local_index)
            gt_rows.append(box)
            dimensions.append((width, height))

    count = len(gt_rows)
    gt_image_index = np.asarray(gt_image_index, dtype=np.int32)
    gt_local_index = np.asarray(gt_local_index, dtype=np.int32)
    dims_by_gt = np.asarray(dimensions, dtype=float).reshape((-1, 2))
    summary = {
        "protocol": "independent_gt_best_same_class_iou_v1",
        "iou_match_threshold": IOU_MATCH,
        "gt_count": count,
        "interpretation": (
            "Each GT independently selects its best same-class candidate. This is a geometry diagnostic, "
            "not one-to-one recall/AP or realizable fusion. Residual correlation is descriptive and "
            "does not prove independent or additive gains."
        ),
        "banks": {},
        "pairwise": {},
    }
    arrays = {
        "stems": np.asarray(stems, dtype=str),
        "gt_index": gt_local_index,
        "gt_image_index": gt_image_index,
        "iou": {},
        "residual": {},
        "residual_pixels": {},
    }
    best_ious = {}
    residuals = {}

    for bank_name, bank in banks.items():
        ious = np.zeros(count, dtype=float)
        residual = np.full((count, 4), np.nan, dtype=float)
        residual_pixels = np.full((count, 2), np.nan, dtype=float)
        for stem, image_i in image_index.items():
            indices = np.flatnonzero(gt_image_index == image_i)
            if not len(indices):
                continue
            gt_for_image = [gt_rows[i] for i in indices]
            predictions = bank.get(stem, [])
            if not predictions:
                continue
            matrix = same_class_iou(gt_for_image, predictions)  # prediction x GT
            local_best = matrix.argmax(axis=0)
            local_iou = matrix[local_best, np.arange(len(indices))]
            ious[indices] = local_iou
            matched = local_iou >= IOU_MATCH
            if not np.any(matched):
                continue
            chosen = [predictions[int(j)] for j in local_best[matched]]
            selected_indices = indices[matched]
            for out_i, gt_i, pred in zip(selected_indices, selected_indices, chosen):
                gt = gt_rows[gt_i]
                gx, gy, gw, gh = map(float, gt.xywh)
                px, py, pw, ph = map(float, pred.xywh)
                dx = px - gx
                dy = py - gy
                if min(gw, gh, pw, ph) <= 0:
                    raise ValueError(f"Nonpositive box dimensions in bank {bank_name}, image {stem}")
                residual[out_i] = (dx / gw, dy / gh, np.log(pw / gw), np.log(ph / gh))
                residual_pixels[out_i] = (dx * dims_by_gt[out_i, 0], dy * dims_by_gt[out_i, 1])
        matched = ious >= IOU_MATCH
        bank_summary = {
            "matched_gt_at_iou_ge_0_5": int(matched.sum()),
            "unmatched_gt_at_iou_lt_0_5": int((~matched).sum()),
            "best_iou": _summary(ious),
            "residuals": {
                **{name: _summary(residual[matched, column])
                   for column, name in enumerate(RESIDUAL_NAMES[:4])},
                "dx_pixels": _summary(residual_pixels[matched, 0]),
                "dy_pixels": _summary(residual_pixels[matched, 1]),
            },
        }
        summary["banks"][bank_name] = bank_summary
        arrays["iou"][bank_name] = ious
        arrays["residual"][bank_name] = residual
        arrays["residual_pixels"][bank_name] = residual_pixels
        best_ious[bank_name] = ious
        residuals[bank_name] = residual

    bank_names = list(banks)
    for left_i, left_name in enumerate(bank_names):
        for right_name in bank_names[left_i + 1:]:
            left_iou = best_ious[left_name]
            right_iou = best_ious[right_name]
            common = (left_iou >= IOU_MATCH) & (right_iou >= IOU_MATCH)
            left_residual = residuals[left_name][common]
            right_residual = residuals[right_name][common]
            pearson = {
                name: _pearson(left_residual[:, column], right_residual[:, column])
                for column, name in enumerate(RESIDUAL_NAMES[:4])
            }
            direction_cosines = []
            for a, b in zip(left_residual[:, :2], right_residual[:, :2]):
                norm_a, norm_b = float(np.linalg.norm(a)), float(np.linalg.norm(b))
                if norm_a == 0 or norm_b == 0:
                    continue
                direction_cosines.append(float(np.dot(a, b) / (norm_a * norm_b)))
            pair_key = f"{left_name}__vs__{right_name}"
            summary["pairwise"][pair_key] = {
                "all_gt_iou_pearson": _pearson(left_iou, right_iou),
                "common_matched_gt_count": int(common.sum()),
                "residual_pearson_on_common_matched_gt": pearson,
                "center_error_direction_cosine": {
                    **_summary(direction_cosines),
                    "zero_norm_pairs_skipped": int(common.sum() - len(direction_cosines)),
                },
                "best_iou_wins_all_gt": {
                    left_name: int(np.sum(left_iou > right_iou)),
                    right_name: int(np.sum(right_iou > left_iou)),
                    "ties": int(np.sum(left_iou == right_iou)),
                },
            }

    return summary, arrays
