"""9423ebc §4. F_A-only adapter; no data access or launch side effects."""
import copy

import torch
from torch import nn
from torch.nn import functional as F


class Retrieval(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q = nn.Linear(d, 16, bias=False)
        self.k = nn.Linear(d, 16, bias=False)
        self.v = nn.Linear(d, 64, bias=False)
        self.out = nn.Linear(64, d, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, rgb, aux, *, global_query=False, shift_query=False, valid=None):
        # Native cf.Wrapped interface: BCHW, fused RGB and frozen patch features.
        def tokens(t):
            return F.adaptive_avg_pool2d(t, (12, 12)).flatten(2).transpose(1, 2)

        q = self.q(tokens(rgb))
        if global_query:
            q = q.mean(1, keepdim=True).expand_as(q)
        elif shift_query:
            # Half-grid horizontal cycle of Q only, no K/V or RGB bypass movement.
            q = q.unflatten(1, (12, 12)).roll(6, dims=2).flatten(1, 2)
        if valid is not None:
            # Only authoritative Bx1xHxW aux mask, never infer from intensity.
            if valid.shape != (aux.size(0), 1, *aux.shape[2:]):
                raise ValueError("expected authoritative patch-grid validity")
            m = valid.bool()
            coverage = tokens(m.float())
            a = tokens(aux.masked_fill(~m, 0).float()) / coverage.clamp_min(1e-8)
        else:
            a = tokens(aux)
        k, v = self.k(a), self.v(a)
        with torch.autocast(device_type=q.device.type, enabled=False):
            logits = (q.float() @ k.float().transpose(-1, -2)) * 0.25
            if valid is not None:
                keep = (coverage > 0).transpose(1, 2)
                logits = logits.masked_fill(~keep, -torch.inf)
                logits = torch.where(keep.any(-1, keepdim=True), logits, 0.)
            y = logits.softmax(-1) @ v.float()
        # No biases: an empty aux mask produces an exact zero residual.
        b = self.out(y).transpose(1, 2).unflatten(2, (12, 12))
        return F.interpolate(b, size=rgb.shape[-2:], mode="bilinear",
                             align_corners=False).to(rgb.dtype)


class FrozenECDet(nn.Module):
    """F_A ema.module loaded by DC-R's loader; optimizer + EMA own only adapter."""
    def __init__(self, native, arm, normalized_black):
        super().__init__()
        if arm not in ("I", "R", "C"):
            raise ValueError(arm)
        self.arm = arm
        self.register_buffer('black', normalized_black.reshape(1, 3, 1, 1))
        self.base = native.requires_grad_(False)
        backbone = native.backbone.backbone
        assert list(backbone.return_layers) == [10, 11] and native.backbone.patch_size == 16
        self.stem = copy.deepcopy(backbone.patch_embed).requires_grad_(False)
        self.adapter = Retrieval(self.stem.proj.out_channels)
        self.eval()

    def train(self, mode=True):
        super().train(mode)
        self.stem.eval()
        self.base.backbone.eval()
        # Match CF's native decoder/DN mode while keeping frozen buffers intact.
        for m in self.base.modules():
            if isinstance(m, (nn.modules.batchnorm._BatchNorm, nn.modules.dropout._DropoutNd,
                              nn.MultiheadAttention)) or type(m).__name__ == "DropPath":
                m.eval()
        return self

    def forward(self, x, targets=None, *, donor_ir=None, shift_query=False, valid=None):
        if (donor_ir is not None or shift_query) and (
                self.training or self.arm != "I" or (donor_ir is not None and shift_query)):
            raise ValueError("diagnostics are separate reads of the frozen I endpoint only")
        rgb, ir = x.split(3, dim=1)
        rgb = rgb.contiguous()
        aux = rgb if self.arm == "R" else (ir if donor_ir is None else donor_ir)
        ad = self.base.backbone
        with torch.no_grad():
            z = torch.stack(ad.backbone(rgb)).mean(0)
            f = z.transpose(1, 2).contiguous().view(len(x), -1, x.shape[2]//16, x.shape[3]//16)
            if self.training:
                # Same paired CF auxiliary-input dropout draw for I/R/C.
                aux = torch.where(torch.rand(len(x), 1, 1, 1, device=x.device) < .25,
                                  self.black, aux)
            a = self.stem(aux.contiguous())
        z = f + self.adapter(f, a, global_query=self.arm == "C", shift_query=shift_query,
                             valid=valid)
        projected = [layer(F.interpolate(z, scale_factor=2**(1-i), mode="bilinear",
                                         align_corners=False)) for i, layer in enumerate(ad.projector)]
        return self.base.decoder(self.base.encoder(projected), targets)
