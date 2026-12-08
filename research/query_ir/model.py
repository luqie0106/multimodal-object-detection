"""Frozen Final60 query retrieval. No source patches or RGB training state.

The optional corner head is a zero-initialized residual in the mother's native
FDR distribution coordinates. Local-cost logits and an IR tap transform have
explicit insertion points; neither is enabled by this implementation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class HeadConfig:
    feature_dim: int = 384
    query_dim: int = 256
    width: int = 128
    heads: int = 4
    grid: int = 9
    expansion: float = 1.5
    min_window_px: float = 64.0
    classes: int = 12
    reg_max: int = 32
    aux_topk: int = 8
    corners: bool = False

    def validate(self):
        if self.width % self.heads or min(self.grid, self.aux_topk) < 1:
            raise ValueError("Invalid retrieval dimensions")
        if self.expansion <= 0 or self.min_window_px <= 0:
            raise ValueError("Window sizes must be positive")


class QueryResidual(nn.Module):
    def __init__(self, config: HeadConfig):
        super().__init__()
        config.validate()
        self.config = config
        d = config.width
        self.norm = nn.LayerNorm(config.feature_dim)
        self.project = nn.Linear(config.feature_dim, d)
        self.query = nn.Sequential(nn.LayerNorm(config.query_dim), nn.Linear(config.query_dim, d))
        self.key, self.value = nn.Linear(d, d), nn.Linear(d, d)
        self.null_logit = nn.Parameter(torch.zeros(config.heads))
        self.refine = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU())
        self.class_residual = nn.Linear(d, config.classes)
        self.aux_classifier = nn.Conv2d(d, config.classes, 1)
        self.corner_residual = nn.Linear(d, 4 * (config.reg_max + 1)) if config.corners else None
        for layer in (self.class_residual, self.corner_residual):
            if layer is not None:
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, q, boxes, tap, valid, image_hw, *, attention_bias=None):
        c = self.config
        b, nq, _ = q.shape
        feat = self.project(self.norm(tap.permute(0, 2, 3, 1))).permute(0, 3, 1, 2)
        v16 = F.interpolate(valid.float(), size=feat.shape[-2:], mode="area")
        maps = (feat, F.avg_pool2d(feat, 2))
        masks = (v16, F.avg_pool2d(v16, 2))
        # Unit coordinates denote input patch centers; align_corners=False is
        # the corresponding grid_sample convention (x=0.5/W is center 0).
        minimum = boxes.new_tensor([c.min_window_px / image_hw[1], c.min_window_px / image_hw[0]])
        half = torch.maximum(boxes[..., 2:] * c.expansion, minimum) / 2
        lo = (boxes[..., :2] - half).clamp(0, 1)
        hi = (boxes[..., :2] + half).clamp(0, 1)
        t = (torch.arange(c.grid, device=q.device, dtype=torch.float32) + .5) / c.grid
        yy, xx = torch.meshgrid(t, t, indexing="ij")
        unit = torch.stack((xx, yy), -1).reshape(1, 1, -1, 2)
        grid = 2 * (lo[:, :, None].float() + (hi-lo)[:, :, None].float() * unit) - 1
        samples, masses = [], []
        for memory, mask in zip(maps, masks):
            # FP32 sampling/softmax avoids BF16 coordinate quantization at 1024+.
            samples.append(F.grid_sample(memory.float(), grid, align_corners=False).permute(0, 2, 3, 1))
            masses.append(F.grid_sample(mask, grid, align_corners=False).squeeze(1))
        x = torch.cat(samples, 2)
        mass = torch.cat(masses, 2).clamp(0, 1)
        h, dh = c.heads, c.width // c.heads
        query = self.query(q).reshape(b, nq, h, dh)
        key = self.key(x).reshape(b, nq, -1, h, dh)
        value = self.value(x).reshape(b, nq, -1, h, dh)
        logits = torch.einsum("bqhd,bqkhd->bqhk", query.float(), key.float()) / math.sqrt(dh)
        logits = logits + mass[:, :, None].clamp_min(1e-12).log()
        logits = logits.masked_fill(mass[:, :, None] <= 0, -torch.inf)
        if attention_bias is not None:
            if attention_bias.shape != logits.shape:
                raise ValueError("Cost-volume bias must match B,Q,heads,positions")
            logits = logits + attention_bias.float()
        null = self.null_logit.float().view(1, 1, h, 1).expand(b, nq, -1, -1)
        probabilities = torch.softmax(torch.cat((logits, null), -1), -1)
        spatial, p_null = probabilities[..., :-1], probabilities[..., -1]
        accepted = 1 - p_null
        # Conditional content and explicit acceptance are separated. Fully
        # invalid queries have gate 0 even after output biases become nonzero.
        weights = spatial / accepted[..., None].clamp_min(1e-12)
        content = torch.einsum("bqhk,bqkhd->bqhd", weights, value.float()).reshape(b, nq, -1)
        gate = accepted.mean(-1, keepdim=True)
        hidden = self.refine(content)
        delta = self.class_residual(hidden) * gate
        corner_delta = self.corner_residual(hidden) * gate if self.corner_residual is not None else None

        # This branch receives no RGB query, no fusion gate, and no null value.
        dense_aux = self.aux_classifier(feat).float().flatten(2)
        flat_valid = v16.flatten(2) > 0
        masked_aux = dense_aux.masked_fill(~flat_valid, -torch.inf)
        top = masked_aux.topk(min(c.aux_topk, masked_aux.shape[-1]), -1).values
        finite = torch.isfinite(top)
        aux_logits = top.masked_fill(~finite, 0).sum(-1) / finite.sum(-1).clamp_min(1)
        return {"delta_logits": delta, "delta_corners": corner_delta,
                "aux_logits": aux_logits, "aux_valid": flat_valid.any(-1).squeeze(1),
                "null_probability": p_null, "accepted": gate,
                "config": asdict(c)}


class FrozenQueryDetector(nn.Module):
    MODES = ("real", "off", "zero_keepmask", "shuffle_keepmask")

    def __init__(self, mother, head, source="ir"):
        super().__init__()
        if source not in ("ir", "rgb"):
            raise ValueError("source must be ir or rgb (equal-capacity control)")
        self.mother = mother.requires_grad_(False).eval()
        self.head, self.source = head, source
        self.tap_transform = None  # reserved for an explicitly trained IR adapter
        self._capture = {}
        native = mother.detector.decoder
        self._hooks = [
            native.dec_score_head[native.decoder.eval_idx].register_forward_pre_hook(self._query_hook),
            native.decoder.register_forward_hook(self._decoder_hook),
        ]

    def _query_hook(self, _module, args):
        self._capture["queries"] = args[0].detach()

    def _decoder_hook(self, _module, _args, output):
        self._capture["corners"] = output[2][-1].detach()
        self._capture["refs"] = output[3][-1].detach()

    def train(self, mode=True):
        super().train(mode)
        self.mother.eval()
        return self

    def close(self):
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()

    @torch.no_grad()
    def extract(self, rgb, ir, mode="real", donor=None):
        if mode not in self.MODES:
            raise ValueError(mode)
        self.mother.eval()
        self._capture.clear()
        original = self.mother(rgb, ir)
        native = self.mother.detector.decoder
        if original["pred_logits"].shape[1:] != (300, 12) or original["pred_boxes"].shape[1:] != (300, 4):
            raise RuntimeError("Native 300-query/12-class contract differs")
        state = {"mother": original, **self._capture, "image_hw": rgb.shape[-2:]}
        self._capture.clear()
        if mode == "off":
            return state
        # Both capacity arms receive the same IR-validity metadata. Content is
        # the sole difference; shuffle always requires an explicit scene donor.
        valid = (ir.mean(1, keepdim=True) > 8 / 255).float()
        content = ir if self.source == "ir" else rgb
        if mode == "zero_keepmask":
            content = torch.zeros_like(content)
        elif mode == "shuffle_keepmask":
            if donor is None:
                raise ValueError("Shuffle requires an explicit cross-scene donor")
            content = donor
        x = (content - self.mother.rgb_mean) / self.mother.rgb_std
        trunk = self.mother.detector.backbone.dinov3
        tap = trunk.get_intermediate_layers(x, n=[len(trunk.blocks)-1], reshape=True)[0]
        state.update(tap=tap.detach(), valid=valid)
        return state

    def fuse(self, state, *, head=None, attention_bias=None):
        native = self.mother.detector.decoder
        if "tap" not in state:
            return dict(state["mother"]), None
        tap = state["tap"]
        if self.tap_transform is not None:
            # A future top-block LoRA needs a separate gradient-enabled extractor;
            # silently attaching it below no_grad would be a false implementation.
            raise NotImplementedError("IR semantic adaptation requires a new admitted extractor")
        module = self.head if head is None else head
        result = module(state["queries"], state["mother"]["pred_boxes"], tap,
                        state["valid"], state["image_hw"], attention_bias=attention_bias)
        out = {"pred_logits": state["mother"]["pred_logits"].float() + result["delta_logits"].float(),
               "pred_boxes": state["mother"]["pred_boxes"]}
        if result["delta_corners"] is not None:
            from engine.deim.dfine_utils import distance2bbox, weighting_function
            corners = state["corners"].float() + result["delta_corners"].float()
            project = weighting_function(native.reg_max, native.up, native.reg_scale)
            boxes = distance2bbox(state["refs"], native.integral(corners, project), native.reg_scale)
            # Retain the exact original box for zero delta while allowing the
            # native FDR decoder's derivative for learning nonzero corrections.
            base_boxes = distance2bbox(state["refs"], native.integral(state["corners"], project), native.reg_scale)
            out["pred_boxes"] = state["mother"]["pred_boxes"] + (boxes-base_boxes)
            out.update(pred_corners=corners, ref_points=state["refs"], up=native.up, reg_scale=native.reg_scale)
            lqe = native.decoder.lqe_layers[native.decoder.eval_idx]
            zeros = torch.zeros_like(out["pred_logits"])
            out["pred_logits"] = out["pred_logits"] + (lqe(zeros, corners) - lqe(zeros, state["corners"]))
        return out, result

    def forward(self, rgb, ir, mode="real", donor=None, *, head=None):
        state = self.extract(rgb, ir, mode, donor)
        out, detail = self.fuse(state, head=head)
        return out, detail, state


def training_loss(criterion, out, detail, original, targets, *, aux_weight=.1):
    """Use native MAL/FGL/geometry; mother matching is shared across arms."""
    count = max(sum(len(t["labels"]) for t in targets), 1)
    epoch = criterion.matcher.matcher_change_epoch
    indices = criterion.matcher(original, targets, epoch=epoch)
    # Some pinned versions return a dict carrying the primary matching.
    if isinstance(indices, dict):
        indices = indices["indices"]
    losses = criterion.loss_labels_mal(out, targets, indices, count)
    if "pred_corners" in out:
        criterion.fgl_targets = criterion.fgl_targets_dn = None
        losses.update(criterion.loss_boxes(out, targets, indices, count))
        losses.update(criterion.loss_local(out, targets, indices, count))
    labels = torch.zeros_like(detail["aux_logits"])
    for i, target in enumerate(targets):
        labels[i, target["labels"].long().unique()] = 1
    weak = F.binary_cross_entropy_with_logits(detail["aux_logits"], labels * .9 + .05, reduction="none").mean(-1)
    eligible = detail["aux_valid"].to(weak.dtype)
    losses["loss_ir_weak"] = (weak * eligible).sum() / eligible.sum().clamp_min(1)
    total = sum(v * (aux_weight if k == "loss_ir_weak" else criterion.weight_dict[k]) for k, v in losses.items())
    return total, losses
