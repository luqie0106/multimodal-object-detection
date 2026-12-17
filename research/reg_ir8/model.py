"""One-sided block-8 bridge on the pinned DEIMv2 native detector."""
from __future__ import annotations

import torch
from torch import nn

ARMS = ("I", "R", "P")
# DINOv3's own tap indices are zero based. This is the output of blocks[8].
LAYER = 8


def quadrant_indices(h: int, w: int) -> tuple[int, ...]:
    if h < 4 or w < 4:
        raise ValueError("quadrant queries require at least a 4x4 patch grid")
    return tuple(y * w + x for y in (h // 4, 3 * h // 4) for x in (w // 4, 3 * w // 4))


def donor_features(trunk, x):
    """Native token prep and RoPE recurrence, truncated after block index 8."""
    with torch.no_grad():
        tokens, (h, w) = trunk.prepare_tokens_with_masks(x)
        for block in trunk.blocks[:LAYER + 1]:
            rope = trunk.rope_embed(H=h, W=w) if trunk.rope_embed is not None else None
            tokens = block(tokens, rope)
    return tokens[:, 5:], (h, w)


class RegisterBridge(nn.Module):
    def __init__(self, d: int = 384, rank: int = 96):
        super().__init__()
        self.q = nn.Linear(d, rank, bias=False)
        self.k = nn.Linear(d, rank, bias=False)
        self.v = nn.Linear(d, rank, bias=False)
        self.out = nn.Linear(rank, d, bias=False)
        nn.init.zeros_(self.out.weight)
        self.scale = rank ** -0.5

    def forward(self, tokens, donor, hw, arm):
        if arm not in ARMS:
            raise ValueError(arm)
        patches = tokens[:, 5:]
        if patches.shape != donor.shape or patches.shape[1] != hw[0] * hw[1]:
            raise ValueError(f"RGB/donor patch grids differ: {patches.shape} / {donor.shape} / {hw}")
        source = tokens[:, 1:5]
        if arm == "P":
            source = patches[:, quadrant_indices(*hw)]
        q, k, v = self.q(source), self.k(donor), self.v(donor)
        with torch.autocast(tokens.device.type, enabled=False):
            weights = ((q.float() @ k.float().transpose(-1, -2)) * self.scale).softmax(-1)
            values = weights @ v.float()
        # No norm/bias/dropout on residual: zero out.weight preserves the parent exactly.
        delta = self.out(values).to(tokens.dtype)
        return torch.cat((tokens[:, :1], tokens[:, 1:5] + delta, patches), dim=1)


class RegIR8(nn.Module):
    def __init__(self, native, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.native = native.requires_grad_(False)
        self.arm = arm
        if len(self.trunk.blocks) != 12 or self.trunk.n_storage_tokens != 4:
            raise ValueError("expected the pinned 12-block, four-storage-token trunk")
        self.bridge = RegisterBridge(int(self.trunk.storage_tokens.shape[-1]))
        self.register_buffer("mean", torch.tensor((.485, .456, .406))[None, :, None, None], persistent=False)
        self.register_buffer("std", torch.tensor((.229, .224, .225))[None, :, None, None], persistent=False)
        self.eval()

    @property
    def trunk(self):
        return self.native.backbone.dinov3

    def train(self, mode=True):
        super().train(mode)
        # Freeze mutable state; only activate decoder's native DN/aux output contract.
        self.native.eval()
        if mode:
            self.native.decoder.train()
            for m in self.native.decoder.modules():
                if isinstance(m, (nn.modules.batchnorm._BatchNorm, nn.modules.dropout._DropoutNd, nn.MultiheadAttention)) or type(m).__name__ == "DropPath":
                    m.eval()
        return self

    def forward(self, rgb, ir, targets=None, *, enabled=True):
        if (rgb.ndim != 4 or rgb.shape[1] != 3 or rgb.shape != ir.shape
                or rgb.shape[-2] % 16 or rgb.shape[-1] % 16):
            raise ValueError(f"expected aligned paired NCHW RGB/IR with patch16 geometry: {rgb.shape}, {ir.shape}")
        x = (rgb.contiguous() - self.mean) / self.std
        if not enabled:
            return self.native(x, targets=targets)
        donor = None
        hw = (rgb.shape[-2] // 16, rgb.shape[-1] // 16)
        if self.arm != "R":
            donor, hw = donor_features(self.trunk, (ir.contiguous() - self.mean) / self.std)
        called = 0

        def inject(_layer, _inputs, output):
            nonlocal called
            called += 1
            if not torch.is_tensor(output) or output.ndim != 3:
                raise TypeError("native DINOv3 intermediate-layer path changed")
            return self.bridge(output, output[:, 5:] if donor is None else donor, hw, self.arm)

        # Donor is computed before hook registration. The callback cannot modify the IR branch.
        handle = self.trunk.blocks[LAYER].register_forward_hook(inject)
        try:
            result = self.native(x, targets=targets)
        finally:
            handle.remove()
        if called != 1:
            raise RuntimeError(f"expected exactly one active RGB block-8 bridge, saw {called}")
        return result
