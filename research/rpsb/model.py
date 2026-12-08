"""Minimal RGB-led, pretrained-semantic RGB/IR bridge prototype.

The shared DINOv3 transformer is frozen. RGB uses the admitted DEIMv2
DINOv3STAs backbone; IR has a trainable copy of the RGB mother's patch embed and
passes its tokens through the same frozen DINOv3 transformer, norms, RoPE,
class token, and storage tokens. The R46 bounded sampler structure injects IR
features through zero-initialized projections with effective-mask bias handling.

This is an architecture preflight, not a training recipe or production model.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Sequence
import weakref

import torch
from torch import Tensor, nn
import torch.nn.functional as F

class SharedDinoIRBranch(nn.Module):
    """IR patch embedding followed by the same frozen DINOv3 trunk as RGB."""

    def __init__(self, trunk: nn.Module, interaction_indexes: Sequence[int] = (5, 8, 11)):
        super().__init__()
        # A weak reference keeps the pretrained trunk shared with the RGB
        # parent without registering a second copy in state_dict().
        object.__setattr__(self, "_trunk_ref", weakref.ref(trunk))
        self.ir_patch_embed = deepcopy(trunk.patch_embed)
        # The shared trunk may already have been frozen by the RGB mother
        # lifecycle. The modality-specific embedding remains trainable.
        self.ir_patch_embed.requires_grad_(True)
        self.interaction_indexes = tuple(int(i) for i in interaction_indexes)
        self.patch_size = int(trunk.patch_embed.patch_size[0])
        if not self.interaction_indexes or max(self.interaction_indexes) >= len(trunk.blocks):
            raise ValueError("interaction indexes must refer to existing DINOv3 blocks")
        trunk.requires_grad_(False)
        trunk.eval()

    @property
    def trunk(self) -> nn.Module:
        trunk = self._trunk_ref()
        if trunk is None:
            raise RuntimeError("shared RGB DINOv3 trunk was released")
        return trunk

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep frozen transformer and stateful shared tokens in inference mode.
        self.trunk.eval()
        return self

    def forward(self, ir: Tensor) -> list[Tensor]:
        if ir.ndim != 4 or ir.shape[1] != self.ir_patch_embed.in_chans:
            raise ValueError("IR input must be Bx3xHxW for the admitted DINOv3 patch embed")
        if ir.shape[-2] % self.patch_size or ir.shape[-1] % self.patch_size:
            raise ValueError("IR height and width must be divisible by patch size")

        # Match DinoVisionTransformer.prepare_tokens_with_masks(), replacing
        # only its modality-specific patch embedding.
        patches = self.ir_patch_embed(ir)
        batch, grid_h, grid_w, _ = patches.shape
        patches = patches.flatten(1, 2)
        tokens = torch.cat((
            (self.trunk.cls_token + 0 * self.trunk.mask_token).expand(batch, -1, -1),
            self.trunk.storage_tokens.expand(batch, -1, -1),
            patches,
        ), dim=1)

        taps: list[Tensor] = []
        tap_set = set(self.interaction_indexes)
        rope = self.trunk.rope_embed(H=grid_h, W=grid_w) if self.trunk.rope_embed is not None else None
        for index, block in enumerate(self.trunk.blocks):
            tokens = block(tokens, rope)
            if index in tap_set:
                # DINOv3.get_intermediate_layers() applies the same norm, then
                # removes CLS + four storage/register tokens before reshape.
                normalized = self.trunk.norm(tokens)
                patch_tokens = normalized[:, self.trunk.n_storage_tokens + 1:]
                feature = patch_tokens.reshape(batch, grid_h, grid_w, -1).permute(0, 3, 1, 2).contiguous()
                taps.append(feature)
        if len(taps) != len(self.interaction_indexes):
            raise RuntimeError("DINOv3 semantic tap count differs")

        # Match DINOv3STAs' three semantic maps at strides 8/16/32.
        base_h, base_w = ir.shape[-2] // self.patch_size, ir.shape[-1] // self.patch_size
        num_scales = len(taps) - 2
        return [
            F.interpolate(feature, size=(int(base_h * 2 ** (num_scales - i)),
                                         int(base_w * 2 ** (num_scales - i))),
                          mode="bilinear", align_corners=False)
            for i, feature in enumerate(taps)
        ]


class RPSBSemanticBridge(nn.Module):
    """Project shared DINOv3 IR semantics into the current bounded sampler."""

    def __init__(self, trunk: nn.Module, rgb_channels: Sequence[int],
                 strides: Sequence[int] = (8, 16, 32), max_shift_px: int = 80,
                 points: int = 4, interaction_indexes: Sequence[int] = (5, 8, 11),
                 imagenet_normalize: bool = True):
        super().__init__()
        if len(rgb_channels) != 3 or tuple(strides) != (8, 16, 32):
            raise ValueError("RPSB currently expects three stride-8/16/32 features")
        dim = int(trunk.embed_dim)
        self.semantic = SharedDinoIRBranch(trunk, interaction_indexes)
        self.semantic_projection = nn.ModuleList(
            nn.Conv2d(dim, int(c), kernel_size=1) for c in rgb_channels
        )
        self.fusion = nn.ModuleList(
            EffectiveScaleFusion(int(c), int(c), int(stride), max_shift_px, points=points)
            for c, stride in zip(rgb_channels, strides)
        )
        self.imagenet_normalize = bool(imagenet_normalize)
        self.register_buffer("mean", torch.tensor((.485, .456, .406)).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor((.229, .224, .225)).view(1, 3, 1, 1), persistent=False)

    def forward(self, rgb_features: Sequence[Tensor], ir: Tensor,
                valid: Tensor | None = None) -> list[Tensor]:
        if len(rgb_features) != 3:
            raise ValueError("RGB backbone must return three feature maps")
        if valid is None:
            valid = (ir.mean(1, keepdim=True) > 8 / 255).to(ir.dtype)
        if valid.ndim != 4 or valid.shape[0] != ir.shape[0] or valid.shape[1] != 1:
            raise ValueError("validity mask must be Bx1xHxW")

        # RGB and IR raw tensors are both unit-range. This deliberately reuses
        # the RGB/ImageNet input contract as the minimal candidate assumption;
        # valid remains measured on the original IR signal.
        ir_input = (ir - self.mean.to(ir.dtype)) / self.std.to(ir.dtype) if self.imagenet_normalize else ir
        semantic = self.semantic(ir_input)
        output: list[Tensor] = []
        for rgb, ir_semantic, project, fuse in zip(rgb_features, semantic,
                                                    self.semantic_projection, self.fusion):
            ir_feature = project(ir_semantic)
            valid_scale = F.interpolate(valid, size=rgb.shape[-2:], mode="area")
            output.append(fuse(rgb, ir_feature, valid_scale))
        return output

    def train(self, mode: bool = True):
        super().train(mode)
        self.semantic.trunk.eval()
        return self


class EffectiveScaleFusion(nn.Module):
    """R46 bounded point sampler with effective-domain projection bias."""

    def __init__(self, c_rgb: int, c_ir: int, stride: int, max_shift_px: int,
                 points: int = 4, mid: int = 32):
        super().__init__()
        self.points = int(points)
        self.limit = float(max_shift_px) / int(stride)
        self.rgb_red = nn.Conv2d(c_rgb, mid, 1)
        self.offset = nn.Conv2d(mid + c_ir, 2 * points, 3, 1, 1)
        self.weight = nn.Conv2d(mid + c_ir, points, 3, 1, 1)
        self.gate = nn.Conv2d(mid + c_ir, 1, 1)
        self.proj = nn.Conv2d(c_ir, c_rgb, 1, bias=True)
        for layer in (self.offset, self.weight):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        directions = torch.tensor([
            (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0),
            (0.7, 0.7), (-0.7, -0.7), (0.7, -0.7), (-0.7, 0.7),
        ])
        with torch.no_grad():
            self.offset.bias.copy_(.2 * directions[torch.arange(points) % len(directions)].reshape(-1))
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, 2.0)

    def forward(self, f_rgb: Tensor, f_ir: Tensor, valid: Tensor) -> Tensor:
        batch, _, h, w = f_rgb.shape
        joint = torch.cat((self.rgb_red(f_rgb), f_ir), dim=1)
        offsets = torch.tanh(self.offset(joint)).view(batch, self.points, 2, h, w) * self.limit
        weights = torch.softmax(self.weight(joint), dim=1)
        ys, xs = torch.meshgrid(torch.arange(h, device=f_rgb.device),
                                torch.arange(w, device=f_rgb.device), indexing="ij")
        base = torch.stack((xs, ys), dim=-1).to(dtype=torch.float32)
        sampled = torch.zeros_like(f_ir)
        valid_mass = torch.zeros((batch, 1, h, w), dtype=f_ir.dtype, device=f_ir.device)
        for k in range(self.points):
            pos = base[None] + offsets[:, k].permute(0, 2, 3, 1)
            grid = torch.stack((2 * pos[..., 0] / max(w - 1, 1) - 1,
                                2 * pos[..., 1] / max(h - 1, 1) - 1), dim=-1)
            v_k = F.grid_sample(valid.to(f_ir.dtype), grid, mode="bilinear",
                                padding_mode="zeros", align_corners=True)
            wk = weights[:, k:k + 1]
            sampled = sampled + wk * v_k * F.grid_sample(
                f_ir, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
            valid_mass = valid_mass + wk * v_k

        # W * sum(w*v*f) + b * sum(w*v). The R46 correction prevents a
        # projection bias leaking into fully invalid/out-of-image samples.
        residual = F.conv2d(sampled, self.proj.weight, bias=None)
        if self.proj.bias is not None:
            residual = residual + self.proj.bias.view(1, -1, 1, 1) * valid_mass
        return f_rgb + residual * torch.sigmoid(self.gate(joint))

