"""Synthetic tensor smoke using the exact archived DINOv3 source, no dataset or checkpoint."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch
from torch import nn

from .model import ARMS, RegIR8, quadrant_indices, LAYER


def load_trunk(p):
    spec = importlib.util.spec_from_file_location("reg_ir8_pinned_dino", p/"__init__.py",
                                                 submodule_search_locations=[str(p)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    trunk = module.DinoVisionTransformer(name="dinov3_vits16plus")
    # Configured LinearKMaskedBias leaves NaN sentinels until checkpoint load.
    # Supply Q/V=1 K=0 in this synthetic test only. Production never alters buffers.
    for block in trunk.blocks:
        mask = block.attn.qkv.bias_mask
        mask.fill_(1)
        mask[trunk.embed_dim:2*trunk.embed_dim] = 0
    return trunk


class NativeShell(nn.Module):
    def __init__(self, trunk):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.dinov3 = trunk
        self.decoder = nn.Identity()

    def forward(self, x, targets=None):
        taps = self.backbone.dinov3.get_intermediate_layers(x, n=[5, 8, 11])
        return dict(pred_logits=taps[-1], pred_boxes=taps[1], s5=taps[0])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("archived_dinov3", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(734)
    assert quadrant_indices(64,64) == (1040,1072,3088,3120)
    native = NativeShell(load_trunk(a.archived_dinov3))
    rgb, ir = torch.rand(2,3,64,64), torch.rand(2,3,64,64)
    findings = {}
    trained = []
    for arm in ARMS:
        torch.manual_seed(567)
        n = RegIR8(native, arm).eval()
        for bf16 in (False, True):
            with torch.autocast("cpu", enabled=bf16, dtype=torch.bfloat16), torch.no_grad():
                before, after = n(rgb, ir, enabled=False), n(rgb, ir)
            assert before.keys() == after.keys()
            assert all(torch.equal(before[k], after[k]) for k in before), (arm,bf16)
        with torch.autocast("cpu",dtype=torch.bfloat16):
            y = n(rgb, ir)["pred_logits"]
            (y.float() * torch.arange(y.numel()).reshape(y.shape).sin()).mean().backward()
        assert n.bridge.out.weight.grad.norm().item() > 0
        for mod in (n.bridge.q,n.bridge.k,n.bridge.v):
            assert mod.weight.grad is not None and mod.weight.grad.count_nonzero() == 0
        assert all(p.grad is None for p in native.parameters())
        # Deterministic perturbation, not a training update.
        n.bridge.zero_grad()
        with torch.no_grad():
            n.bridge.out.weight.copy_(torch.randn_like(n.bridge.out.weight) * .05)
            before, after = n(rgb, ir, enabled=False), n(rgb, ir)
            assert torch.equal(before["s5"],after["s5"])
            assert torch.equal(before["pred_boxes"],after["pred_boxes"]), "same block patches must be unchanged"
            d = float((before["pred_logits"]-after["pred_logits"]).abs().max())
            assert d > 0, (arm,d)
            opposite = n(rgb, ir.flip([1,2,3]))
            assert torch.equal(after["pred_logits"],opposite["pred_logits"]) == (arm=="R")
        y = n(rgb, ir)["pred_logits"]
        (y * torch.arange(y.numel()).reshape(y.shape).sin()).mean().backward()
        g = {name: float(v.grad.norm()) for name,v in n.bridge.named_parameters()}
        assert all(v > 0 for v in g.values()), (arm,g)
        assert len(n.trunk.blocks[LAYER]._forward_hooks) == 0
        trained.append(after["pred_logits"])
        findings[arm] = {"zero_exact_fp32_bf16": True,"changed_last_patch_max_abs": d, "grads_after_perturbation":g}
    assert not torch.equal(trained[0],trained[2]), "register and patch query arms collapsed"
    print(json.dumps({"torch":torch.__version__,"synthetic_trunk_only":True,"arms":findings}, indent=2))


if __name__ == "__main__":
    main()
