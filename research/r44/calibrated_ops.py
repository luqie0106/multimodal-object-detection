"""Cache-level quality-aware suppression and local score voting for R44.

These are deployable box-only operators. ``score_vote`` is an adaptation of
MoCaE-style local score voting with an optional family capacity cap; that cap
is an R44-specific correlation control, not part of the MoCaE method.
"""
from __future__ import annotations

import math
from numbers import Integral

import numpy as np

from e05_competition_eval import Box, valid_box
from r9_cpu.util import arr, iou_matrix


def _validated_rows(rows, name):
    rows = list(rows)
    for index, row in enumerate(rows):
        if not isinstance(row, Box) or not valid_box(row):
            raise ValueError(f"{name}[{index}] is not a valid normalized detection Box")
        if not math.isfinite(float(row.confidence)):
            raise ValueError(f"{name}[{index}] has nonfinite confidence")
    return rows


def linear_soft_nms(rows, threshold=0.65, min_score=0.001, max_output=100):
    """Class-aware linear Soft-NMS with dynamic global ranking.

    Every step emits the remaining candidate with highest current score. Only
    same-class candidates with IoU strictly greater than ``threshold`` have
    their score multiplied by ``1 - IoU``. Ties keep input order. Returned
    boxes retain their source geometry and carry their decayed scores.
    """
    rows = _validated_rows(rows, "rows")
    threshold = float(threshold)
    min_score = float(min_score)
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be finite and in [0, 1]")
    if not math.isfinite(min_score) or min_score < 0:
        raise ValueError("min_score must be finite and nonnegative")
    if isinstance(max_output, bool) or not isinstance(max_output, Integral) or max_output < 0:
        raise ValueError("max_output must be a nonnegative integer")
    if max_output == 0 or not rows:
        return []

    categories, xyxy, confidence = arr(rows)
    scores = confidence.astype(float, copy=True)
    remaining = np.ones(len(rows), dtype=bool)
    emitted = []

    while remaining.any() and len(emitted) < max_output:
        eligible = np.flatnonzero(remaining & (scores >= min_score))
        if not len(eligible):
            break
        # np.argmax is stable and therefore resolves equal scores by source order.
        chosen = int(eligible[int(np.argmax(scores[eligible]))])
        emitted.append(Box(rows[chosen].category, rows[chosen].xywh, float(scores[chosen])))
        remaining[chosen] = False

        overlap = iou_matrix(xyxy[chosen:chosen + 1], xyxy)[0]
        rivals = remaining & (categories == categories[chosen]) & (overlap > threshold)
        scores[rivals] *= 1.0 - overlap[rivals]

    return emitted


def score_vote(selected, proposals, family_ids=None, sigma=0.04):
    """Refine selected coordinates with local, score-weighted box voting.

    Each selected box votes with proposals of the same class and IoU > .01,
    using ``proposal_confidence * exp(-(1-IoU)^2 / sigma)``. Selected scores
    are preserved exactly. If ``family_ids`` is supplied, each family's sum
    of vote mass is capped at that family's largest individual vote mass.
    """
    selected = _validated_rows(selected, "selected")
    proposals = _validated_rows(proposals, "proposals")
    sigma = float(sigma)
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and positive")
    if family_ids is not None:
        family_ids = list(family_ids)
        if len(family_ids) != len(proposals):
            raise ValueError("family_ids must align with proposals")
        if any(fid is None for fid in family_ids):
            raise ValueError("family_ids entries must identify a family")

    if not selected or not proposals:
        return list(selected)

    proposal_classes, proposal_xyxy, proposal_scores = arr(proposals)
    proposal_xywh = np.asarray([row.xywh for row in proposals], dtype=float)
    family_slots = None
    if family_ids is not None:
        family_slots = {}
        for index, family in enumerate(family_ids):
            family_slots.setdefault(family, []).append(index)
        family_slots = [np.asarray(indices, dtype=int) for indices in family_slots.values()]
    voted = []
    for box in selected:
        iou = iou_matrix(np.asarray([box.xyxy], dtype=float), proposal_xyxy)[0]
        eligible = (proposal_classes == box.category) & (iou > 0.01)
        weights = np.zeros(len(proposals), dtype=float)
        weights[eligible] = proposal_scores[eligible] * np.exp(-np.square(1.0 - iou[eligible]) / sigma)

        if family_slots is not None:
            for indices in family_slots:
                mass = float(weights[indices].sum())
                cap = float(weights[indices].max(initial=0.0))
                if mass > cap and mass > 0:
                    weights[indices] *= cap / mass

        total = float(weights.sum())
        if total <= 0 or not math.isfinite(total):
            xywh = box.xywh
        else:
            xywh = tuple((weights[:, None] * proposal_xywh).sum(axis=0) / total)
        voted.append(Box(box.category, tuple(float(v) for v in xywh), box.confidence))
    return voted


def contract_checks():
    """Check deterministic operator contracts using tiny synthetic boxes."""
    first = Box(0, (0.30, 0.30, 0.20, 0.20), 0.90)
    overlapping = Box(0, (0.31, 0.30, 0.20, 0.20), 0.89)
    separate = Box(0, (0.65, 0.30, 0.20, 0.20), 0.86)
    soft = linear_soft_nms([first, overlapping, separate], threshold=0.5, min_score=0.0)
    assert [round(row.xywh[0], 2) for row in soft] == [0.30, 0.65, 0.31]
    assert soft[2].confidence < overlapping.confidence

    other_class = Box(1, first.xywh, 0.80)
    cross_class = linear_soft_nms([first, other_class], threshold=0.1)
    assert len(cross_class) == 2 and cross_class[1].confidence == other_class.confidence

    singleton = score_vote([first], [first])
    assert np.allclose(singleton[0].xywh, first.xywh, rtol=0, atol=1e-15)
    assert singleton[0].confidence == first.confidence
    repeated = Box(0, first.xywh, first.confidence)
    partner = Box(0, (0.32, 0.30, 0.20, 0.20), 0.70)
    base = score_vote([first], [first, partner], family_ids=["view", "other"])[0]
    duplicated = score_vote([first], [first, repeated, partner], family_ids=["view", "view", "other"])[0]
    assert np.allclose(base.xywh, duplicated.xywh, rtol=0, atol=1e-15)
    assert duplicated.confidence == first.confidence

    for result in (soft, cross_class, singleton, [base, duplicated]):
        assert all(valid_box(row) and all(math.isfinite(v) for v in row.xywh)
                   and math.isfinite(row.confidence) for row in result)
    return {
        "soft_nms_dynamic_ranking": True,
        "class_aware_suppression": True,
        "selected_scores_preserved": True,
        "singleton_vote_identity": True,
        "family_duplicate_cap_invariance": True,
        "finite_valid_outputs": True,
        "exit_code": 0,
    }
