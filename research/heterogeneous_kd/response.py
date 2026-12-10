"""Small GT-anchored response-KD prototype; not a production trainer.

Boxes are normalized xyxy. Query identities are bridged ONLY via GT indices:
teacher->GT one-to-one assignment, then the student's native GT assignment.
No H600/Test cache reader, pseudo-GT insertion, or cross-architecture bin KL.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def check_manifest(manifest, allowed_stems, student_sha, excluded_families, expected_class_order, annotation_sha):
    """Call before reading shards. Metadata is necessary, not proof of provenance."""
    required = {"split", "stems", "checkpoint_sha256", "family", "coordinate_contract",
                "annotation_sha256", "class_order", "fields", "preprocessing"}
    if not required <= manifest.keys():
        raise ValueError("Incomplete teacher identity")
    if manifest["split"] != "Train1400" or set(manifest["stems"]) != set(allowed_stems):
        raise ValueError("Only the exact approved Train1400 identity is accepted")
    if len(manifest["stems"]) != 1400 or len(set(allowed_stems)) != 1400:
        raise ValueError("Duplicate/incomplete Train1400 image identity")
    if manifest["checkpoint_sha256"] == student_sha or manifest["family"] in excluded_families:
        raise ValueError("Self/correlated-family teacher is excluded")
    if manifest["coordinate_contract"] != "original_image_normalized_xyxy":
        raise ValueError("Convert and verify coordinates before KD")
    if len(manifest["class_order"]) != 12 or len(set(manifest["class_order"])) != 12:
        raise ValueError("Explicit twelve-class order required")
    if manifest["class_order"] != expected_class_order or manifest["annotation_sha256"] != annotation_sha:
        raise ValueError("Class order or annotation identity differs")
    if not {"boxes", "labels", "scores"} <= set(manifest["fields"]):
        raise ValueError("Native detection fields missing")


def validate_boxes(boxes):
    if boxes.ndim != 2 or boxes.shape[1] != 4 or not torch.isfinite(boxes).all():
        raise ValueError("Expected finite Nx4 xyxy")
    if ((boxes < 0) | (boxes > 1)).any() or (boxes[:, 2:] <= boxes[:, :2]).any():
        raise ValueError("Out-of-image or degenerate boxes")


def pair_iou(a, b):
    lo = torch.maximum(a[:, None, :2], b[None, :, :2])
    hi = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (hi - lo).clamp_min(0).prod(-1)
    aa = (a[:, 2:] - a[:, :2]).clamp_min(0).prod(-1)
    bb = (b[:, 2:] - b[:, :2]).clamp_min(0).prod(-1)
    union = aa[:, None] + bb[None, :] - inter
    return inter / union.clamp_min(1e-8)


def aligned_geometry(a, b):
    """Per-instance L1+GIoU in common image coordinates, FP32 loss domain."""
    lo, hi = torch.maximum(a[:, :2], b[:, :2]), torch.minimum(a[:, 2:], b[:, 2:])
    inter = (hi - lo).clamp_min(0).prod(-1)
    union = ((a[:, 2:] - a[:, :2]).clamp_min(0).prod(-1)
             + (b[:, 2:] - b[:, :2]).clamp_min(0).prod(-1) - inter)
    cover = (torch.maximum(a[:, 2:], b[:, 2:]) - torch.minimum(a[:, :2], b[:, :2])).clamp_min(0).prod(-1)
    giou = inter / union.clamp_min(1e-8) - (cover - union) / cover.clamp_min(1e-8)
    return (a-b).abs().sum(-1) + 1-giou


@torch.no_grad()
def build_targets(gt_boxes, gt_labels, teachers, *, min_iou=.5, consensus_iou=.7):
    """One family, one vote. No scores->missing-logits reconstruction.

    Teachers contain native boxes/labels/scores and optionally all 12 independent
    sigmoid class probabilities for the SAME native instance. Candidate rows
    with repeated query IDs must be collapsed before entering this interface.
    """
    from scipy.optimize import linear_sum_assignment
    validate_boxes(gt_boxes)
    if len({t["family"] for t in teachers}) != len(teachers):
        raise ValueError("Correlated teachers must not multiply family votes")
    groups = [[] for _ in gt_boxes]
    for t in teachers:
        boxes, labels, scores = t["boxes"].detach().float(), t["labels"], t["scores"]
        validate_boxes(boxes)
        ids = t.get("instance_ids")
        if (not isinstance(ids, (list, tuple)) or any(not isinstance(x, (int, str)) for x in ids)
                or len(ids) != len(boxes) or len(set(ids)) != len(ids)):
            raise ValueError("Unique native instance IDs required before GT matching")
        if labels.shape != scores.shape or len(labels) != len(boxes):
            raise ValueError("Teacher row mismatch")
        if labels.dtype not in (torch.int32, torch.int64) or ((labels < 0) | (labels >= 12)).any():
            raise ValueError("Teacher labels must be native integer class IDs")
        if not torch.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
            raise ValueError("Scores must be finite probabilities")
        probs = t.get("class_probs")
        if probs is not None:
            if probs.shape != (len(boxes), 12) or not torch.isfinite(probs).all():
                raise ValueError("Full class responses must be Nx12, never a scattered top-k vector")
            if ((probs < 0) | (probs > 1)).any():
                raise ValueError("Invalid independent class probabilities")
            if not torch.equal(probs.argmax(-1), labels):
                raise ValueError("Native query labels differ from full-response argmax")
        if not len(boxes) or not len(gt_boxes):
            continue
        ious = pair_iou(boxes, gt_boxes)
        legal = (labels[:, None] == gt_labels[None]) & (ious >= min_iou)
        # Invalid assignments have a large penalty; valid count dominates IoU.
        rows, cols = linear_sum_assignment(torch.where(legal, 1-ious, 1e6).cpu().numpy())
        for r, g in zip(rows.tolist(), cols.tolist()):
            if legal[r, g]:
                groups[g].append((boxes[r], None if probs is None else probs[r].detach().float()))
    result = []
    for g, members in enumerate(groups):
        if len(members) < 2:
            result.append(None)
            continue
        boxes = torch.stack([m[0] for m in members])
        # All-pairs agreement, not number of highly correlated candidates.
        agreement = pair_iou(boxes, boxes).min()
        if agreement < consensus_iou:
            result.append(None)
            continue
        target = boxes.mean(0)
        probs = None
        # Missing full responses means geometry-only, never fake response KD.
        if all(m[1] is not None and m[1].argmax() == gt_labels[g] for m in members):
            probs = torch.stack([m[1] for m in members]).mean(0)
            probs = probs / probs.sum().clamp_min(1e-8)
        result.append(dict(box=target, class_conditional=probs,
                           gt_iou=pair_iou(target[None], gt_boxes[g:g+1])[0, 0],
                           disagreement=(boxes-target).square().mean(), families=len(members)))
    return result


def kd_loss(student_xyxy, student_logits, gt_boxes, indices, teacher_targets, *, margin=.02, normalizer=None):
    """Additional FINAL-query loss, preserving the entire native criterion.

    `indices` is native (student_query, GT_id), never teacher query index equality.
    Return unweighted losses; proposed pilot weights are in protocol.json.
    """
    zero = student_xyxy.sum()*0 + student_logits.sum()*0
    selected = [(q, g, teacher_targets[g]) for q, g in zip(*[x.tolist() for x in indices])
                if teacher_targets[g] is not None]
    if not selected:
        return {"kd_geometry": zero, "kd_class_conditional": zero, "kd_quality_floor": zero}, {"eligible": 0, "geometry": 0, "responses": 0}
    q = torch.tensor([x[0] for x in selected], device=student_xyxy.device)
    g = torch.tensor([x[1] for x in selected], device=student_xyxy.device)
    s = student_xyxy[q].float()
    t = torch.stack([x[2]["box"] for x in selected]).detach().to(s)
    gt = gt_boxes[g].detach().to(s)
    gt_losses, teacher_losses = aligned_geometry(s, gt), aligned_geometry(s, t)
    # Exact gradient agreement in BOX space only. This does not guarantee
    # agreement in parameter space, which must be measured during GPU admission.
    gg = torch.autograd.grad(gt_losses.sum(), s, retain_graph=True)[0].detach()
    tg = torch.autograd.grad(teacher_losses.sum(), s, retain_graph=True)[0].detach()
    with torch.no_grad():
        better = pair_iou(t, gt).diag() > pair_iou(s.detach(), gt).diag() + margin
        safe = better & ((gg*tg).sum(-1) >= 0)
    # Denominator is matched GT count: low coverage must not inflate gradient.
    denom = max(len(indices[0]) if normalizer is None else normalizer, 1)
    loc = (teacher_losses * safe).sum()/denom
    # Teacher's measured GT IoU is a quality floor, NOT a recovered quality logit.
    # Gradient goes through student IoU to its box, not through teacher or GT.
    quality_floor = ((pair_iou(t, gt).diag().detach()-pair_iou(s, gt).diag()).clamp_min(0).square()*safe).sum()/denom
    response = zero
    count = 0
    for j, (query, _, target) in enumerate(selected):
        if safe[j] and target["class_conditional"] is not None:
            p = target["class_conditional"].detach().to(student_logits).float().clamp_min(1e-8)
            p = p/p.sum()
            # Conditional normalized sigmoid response, NOT categorical softmax logits.
            log_s = F.logsigmoid(student_logits[query].float())
            log_s = log_s-torch.logsumexp(log_s, -1)
            response = response+(p*(p.log()-log_s)).sum()/denom
            count += 1
    return {"kd_geometry": loc, "kd_class_conditional": response, "kd_quality_floor": quality_floor}, {
        "eligible": len(selected), "geometry": int(safe.sum()), "responses": count}


def horizontal_flip(boxes):
    """A legal first-pilot augmentation; GT and teacher boxes use this same map."""
    return torch.stack([1-boxes[:, 2], boxes[:, 1], 1-boxes[:, 0], boxes[:, 3]], -1)


def cxcywh_to_xyxy(boxes):
    return torch.cat([boxes[..., :2]-boxes[..., 2:]/2, boxes[..., :2]+boxes[..., 2:]/2], -1)


class NativeCriterionWithKD(torch.nn.Module):
    """Training-only wrapper. Native MAL/FGL/DDF/aux/DN are called unchanged.

    This is an integration seam, NOT a claim of real-detector admission. Caller
    supplies per-image targets built after the exact joint augmentation.
    """
    def __init__(self, native, geometry_weight=.25, response_weight=.1, quality_weight=.1):
        super().__init__()
        self.native = native
        self.geometry_weight = geometry_weight
        self.response_weight = response_weight
        self.quality_weight = quality_weight
        self.last_detail = []

    def forward(self, outputs, targets, teacher_targets, epoch=100, **kwargs):
        losses = self.native(outputs, targets, epoch=epoch, **kwargs)
        self.last_detail = []
        if self.geometry_weight == self.response_weight == self.quality_weight == 0:
            return losses
        if len(targets) != len(teacher_targets):
            raise ValueError("Teacher/student image identity mismatch")
        # Reuse final native assignment semantics, do not alter its union set.
        matching = self.native.matcher({k:outputs[k].detach() for k in ("pred_boxes", "pred_logits")},
                                       targets, epoch=epoch)["indices"]
        summed = {}
        normalizer = sum(len(index[0]) for index in matching)
        for i, (target, teachers, index) in enumerate(zip(targets, teacher_targets, matching)):
            extra, detail = kd_loss(cxcywh_to_xyxy(outputs["pred_boxes"][i]), outputs["pred_logits"][i],
                                    cxcywh_to_xyxy(target["boxes"]), index, teachers, normalizer=normalizer)
            detail["matched"] = len(index[0])
            self.last_detail.append(detail)
            for key, value in extra.items():
                summed[key] = summed.get(key, 0)+value
        weights = dict(kd_geometry=self.geometry_weight, kd_class_conditional=self.response_weight,
                       kd_quality_floor=self.quality_weight)
        losses.update({key:value*weights[key] for key,value in summed.items()})
        return losses
