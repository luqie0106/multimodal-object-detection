"""Tiny CPU-only fixture for the activation-preserving SiLU parameterization.

This does not import the DEIM model, read image data/checkpoints, or initialize CUDA.
Run with an existing PyTorch environment; no package installation is required.
"""

from __future__ import annotations

import json
import platform
import resource
import socket
import sys

if sys.platform != "linux" or socket.gethostname() != "luqie-TX-linux":
    raise RuntimeError("Numerical fixture is restricted to the TX Linux host")

import torch
from torch import nn
from torch.nn import functional as F


class BoundedSiLU(nn.Module):
    """SiLU with a bounded learnable slope and exact mathematical init at beta=1."""

    def __init__(self, max_delta: float = 0.2) -> None:
        super().__init__()
        self.max_delta = float(max_delta)
        self.raw_beta = nn.Parameter(torch.zeros((), dtype=torch.float32))

    @property
    def beta(self) -> torch.Tensor:
        return 1.0 + self.max_delta * torch.tanh(self.raw_beta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        work = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        y = work * torch.sigmoid(self.beta * work)
        return y.to(dtype=x.dtype)


class ResidualGELULeak(nn.Module):
    """GELU plus a bounded linear bypass, exactly GELU at raw_alpha=0."""

    def __init__(self, max_alpha: float = 0.05) -> None:
        super().__init__()
        self.max_alpha = float(max_alpha)
        self.raw_alpha = nn.Parameter(torch.zeros((), dtype=torch.float32))

    @property
    def alpha(self) -> torch.Tensor:
        return self.max_alpha * torch.tanh(self.raw_alpha)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x) + self.alpha * x


def run() -> dict:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    report: dict[str, object] = {
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "device": "cpu",
        "cuda_initialized": False,
        "checkpoint_loaded": False,
        "training_model_run": False,
        "tests": {},
    }

    for dtype in (torch.float32, torch.bfloat16):
        x = torch.linspace(-12, 12, 4097, dtype=torch.float32).to(dtype)
        module = BoundedSiLU()
        output = module(x)
        baseline = F.silu(x)
        error = (output.float() - baseline.float()).abs()
        tolerance = 1e-6 if dtype is torch.float32 else 0.063
        assert torch.isfinite(output).all()
        assert float(error.max()) <= tolerance, (dtype, float(error.max()), tolerance)

        x_grad = x.detach().clone().requires_grad_(True)
        probe = BoundedSiLU()
        loss = probe(x_grad).float().sum()
        loss.backward()
        assert probe.raw_beta.grad is not None
        assert torch.isfinite(probe.raw_beta.grad)
        assert probe.raw_beta.grad.abs() > 0
        assert x_grad.grad is not None and torch.isfinite(x_grad.grad).all()

        probe.raw_beta.data.fill_(10.0)
        beta_high = float(probe.beta)
        probe.raw_beta.data.fill_(-10.0)
        beta_low = float(probe.beta)
        assert 0.8 - 1e-6 <= beta_low < beta_high <= 1.2 + 1e-6

        gelu_output = ResidualGELULeak()(x)
        gelu_baseline = F.gelu(x)
        gelu_error = (gelu_output.float() - gelu_baseline.float()).abs()
        assert torch.isfinite(gelu_output).all()
        assert float(gelu_error.max()) == 0.0

        negative_x = torch.linspace(-12, -1, 4097, dtype=torch.float32).to(dtype).requires_grad_(True)
        leak_probe = ResidualGELULeak()
        leak_probe(negative_x).float().sum().backward()
        assert leak_probe.raw_alpha.grad is not None
        assert torch.isfinite(leak_probe.raw_alpha.grad)
        assert leak_probe.raw_alpha.grad.abs() > 0
        assert negative_x.grad is not None and torch.isfinite(negative_x.grad).all()
        leak_probe.raw_alpha.data.fill_(10.0)
        alpha_high = float(leak_probe.alpha)
        leak_probe.raw_alpha.data.fill_(-10.0)
        alpha_low = float(leak_probe.alpha)
        assert -0.05 - 1e-6 <= alpha_low < alpha_high <= 0.05 + 1e-6

        report["tests"][str(dtype)] = {
            "max_initial_output_abs_error_vs_torch_silu": float(error.max()),
            "theta_gradient_finite_nonzero": True,
            "input_gradient_finite": True,
            "bounded_beta_endpoints": {"low": beta_low, "high": beta_high},
            "residual_gelu_init_abs_error_vs_torch_gelu": float(gelu_error.max()),
            "residual_gelu_theta_gradient_finite_nonzero": True,
            "residual_gelu_input_gradient_finite": True,
            "bounded_alpha_endpoints": {"low": alpha_low, "high": alpha_high},
            "finite_on_input_range": [-12.0, 12.0],
        }

    return report


if __name__ == "__main__":
    result = run()
    result["process_max_rss_platform_units"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(result, indent=2, sort_keys=True))
