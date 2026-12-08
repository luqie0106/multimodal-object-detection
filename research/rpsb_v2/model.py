"""RPSB-v2 mechanism variants: gate / offset activation / sampling-weight single-variable switches.

Every variant keeps the R46 bounded point sampler, zero-initialised final projection (so the initial output equals the RGB
parent exactly) and the effective-mask bias handling of research.rpsb.model.EffectiveScaleFusion. Only the three mechanisms
below differ:

  gate      sigmoid (A0 original) | fixed (A1, constant `gate_value`) | none (A2, residual injected directly) |
            floor (A3, floor + (1-floor)*sigmoid)
  offset    tanh (original) | softsign: limit * x / (1 + |x|). Same per-axis +-limit bound. The softsign bias logits are set so
            the INITIAL sampling position equals the tanh one (b' = t / (1 - |t|), t = tanh(b)); not the same logits.
  sampling  softmax (original) | uniform (fixed 1/K) | temp (softmax(logits / temperature))
"""
from __future__ import annotations

import math
import torch
from torch import Tensor
import torch.nn.functional as F

from research.rpsb.model import EffectiveScaleFusion

GATES = ("sigmoid", "fixed", "none", "floor")
OFFSETS = ("tanh", "softsign")
SAMPLINGS = ("softmax", "uniform", "temp")

# Frozen constants of the v2 study (recorded in matrix.json as well).
GATE_FIXED_VALUE = 0.1   # A1; .01 was the already-completed counterfactual probe
GATE_FLOOR = 0.05        # A3
SAMPLING_TEMPERATURE = 4.0


def softsign(x: Tensor) -> Tensor:
    return x / (1 + x.abs())


def softsign_bias_for_tanh(bias: Tensor) -> Tensor:
    t = torch.tanh(bias)
    return t / (1 - t.abs())


class EffectiveScaleFusionV2(EffectiveScaleFusion):
    def __init__(self, c_rgb: int, c_ir: int, stride: int, max_shift_px: int, points: int = 4, mid: int = 32, *,
                 gate: str = "sigmoid", gate_value: float = GATE_FIXED_VALUE, gate_floor: float = GATE_FLOOR,
                 offset_act: str = "tanh", sampling: str = "softmax", temperature: float = SAMPLING_TEMPERATURE):
        super().__init__(c_rgb, c_ir, stride, max_shift_px, points=points, mid=mid)
        if gate not in GATES or offset_act not in OFFSETS or sampling not in SAMPLINGS:
            raise ValueError(f"unknown variant {gate}/{offset_act}/{sampling}")
        self.gate_mode, self.gate_value, self.gate_floor = gate, float(gate_value), float(gate_floor)
        self.offset_act, self.sampling, self.temperature = offset_act, sampling, float(temperature)
        if offset_act == "softsign":
            with torch.no_grad():
                self.offset.bias.copy_(softsign_bias_for_tanh(self.offset.bias))
        if gate in ("fixed", "none"):
            self.gate.requires_grad_(False)       # unused, kept in the state dict only
        if sampling == "uniform":
            self.weight.requires_grad_(False)
        self.collect = False
        self.last_stats: dict | None = None

    def gate_value_map(self, joint: Tensor) -> Tensor | None:
        if self.gate_mode == "sigmoid":
            return torch.sigmoid(self.gate(joint))
        if self.gate_mode == "floor":
            return self.gate_floor + (1 - self.gate_floor) * torch.sigmoid(self.gate(joint))
        if self.gate_mode == "fixed":
            return joint.new_full((joint.shape[0], 1, 1, 1), self.gate_value)
        return None

    def offsets_of(self, raw: Tensor, batch: int, h: int, w: int) -> Tensor:
        act = torch.tanh(raw) if self.offset_act == "tanh" else softsign(raw)
        return act.view(batch, self.points, 2, h, w) * self.limit

    def weights_of(self, raw: Tensor) -> Tensor:
        if self.sampling == "uniform":
            return torch.full_like(raw, 1.0 / self.points)
        if self.sampling == "temp":
            return torch.softmax(raw / self.temperature, dim=1)
        return torch.softmax(raw, dim=1)

    def predict(self, f_rgb: Tensor, f_ir: Tensor):
        batch, _, h, w = f_rgb.shape
        joint = torch.cat((self.rgb_red(f_rgb), f_ir), dim=1)
        return joint, self.offsets_of(self.offset(joint), batch, h, w), self.weights_of(self.weight(joint))

    def sample(self, f_ir: Tensor, valid: Tensor, offsets: Tensor, weights: Tensor):
        batch, _, h, w = f_ir.shape
        ys, xs = torch.meshgrid(torch.arange(h, device=f_ir.device),
                                torch.arange(w, device=f_ir.device), indexing="ij")
        base = torch.stack((xs, ys), dim=-1).to(dtype=torch.float32)
        sampled = torch.zeros_like(f_ir)
        valid_mass = torch.zeros((batch, 1, h, w), dtype=f_ir.dtype, device=f_ir.device)
        for k in range(self.points):
            pos = base[None] + offsets[:, k].permute(0, 2, 3, 1)
            grid = torch.stack((2 * pos[..., 0] / max(w - 1, 1) - 1,
                                2 * pos[..., 1] / max(h - 1, 1) - 1), dim=-1)
            v_k = F.grid_sample(valid.to(f_ir.dtype), grid, mode="bilinear", padding_mode="zeros", align_corners=True)
            wk = weights[:, k:k + 1]
            sampled = sampled + wk * v_k * F.grid_sample(f_ir, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
            valid_mass = valid_mass + wk * v_k
        return sampled, valid_mass

    def forward(self, f_rgb: Tensor, f_ir: Tensor, valid: Tensor) -> Tensor:
        joint, offsets, weights = self.predict(f_rgb, f_ir)
        sampled, valid_mass = self.sample(f_ir, valid, offsets, weights)
        residual = F.conv2d(sampled, self.proj.weight, bias=None)
        if self.proj.bias is not None:
            residual = residual + self.proj.bias.view(1, -1, 1, 1) * valid_mass
        gate = self.gate_value_map(joint)
        injected = residual if gate is None else residual * gate
        if self.collect:
            self.last_stats = self._stats(f_rgb, injected, gate, offsets, weights)
        return f_rgb + injected

    @torch.no_grad()
    def _stats(self, f_rgb, injected, gate, offsets, weights) -> dict:
        wf = weights.float().clamp_min(1e-12)
        entropy = -(wf * wf.log()).sum(1)
        o = offsets.float()
        occ = (o.abs() >= 0.95 * self.limit).float().mean().item()
        stat = dict(
            residual_over_rgb=(injected.float().norm() / f_rgb.float().norm().clamp_min(1e-12)).item(),
            offset_boundary_occupancy=occ, offset_abs_mean_over_limit=(o.abs().mean() / self.limit).item(),
            sampling_entropy_mean=entropy.mean().item(), sampling_entropy_max=math.log(self.points),
            sampling_max_weight_mean=wf.max(1).values.mean().item())
        if gate is not None:
            g = gate.float()
            stat.update(gate_mean=g.mean().item(), gate_min=g.min().item(), gate_max=g.max().item())
        return stat
