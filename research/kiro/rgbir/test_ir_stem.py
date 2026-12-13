"""CPU check of the one material property of IRStem: before any update the wrapped stem equals the RGB
stem exactly for any IR input, the IR weights then receive gradient, and deploy fusion is harmless.
The stand-in mirrors EdgeCrafter @d8752b75 ConvNormLayer_fuse (hybrid_encoder.py); the real-model check
is G0 in protocol.json on the actual entry point.

  PYTHONPATH=<torch dir>:research/kiro/rgbir python3 research/kiro/rgbir/test_ir_stem.py
"""
import re

import torch
from torch import nn

import ir_stem


class ConvNormLayerFuse(nn.Module):
    def __init__(self, ch_in, ch_out, k, s):
        super().__init__()
        self.conv = nn.Conv2d(ch_in, ch_out, k, s, padding=(k - 1) // 2, bias=False)
        self.norm = nn.BatchNorm2d(ch_out)
        self.act = nn.GELU()

    def forward(self, x):
        y = self.conv_bn_fused(x) if hasattr(self, "conv_bn_fused") else self.norm(self.conv(x))
        return self.act(y)

    def convert_to_deploy(self):
        self.conv_bn_fused = nn.Conv2d(3, self.conv.out_channels, 3, 2, padding=1, bias=True)


class Tiny(nn.Module):   # detector.backbone.backbone.patch_embed.convs[0] path of the real model
    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.backbone = nn.Module()
        self.backbone.backbone.patch_embed = nn.Module()
        self.backbone.backbone.patch_embed.convs = nn.ModuleList([ConvNormLayerFuse(3, 48, 3, 2)])


def main():
    torch.manual_seed(0)
    m = Tiny()
    base = m.backbone.backbone.patch_embed.convs[0]
    with torch.no_grad():
        base.norm.running_mean.uniform_(-0.2, 0.2)
        base.norm.running_var.uniform_(0.5, 2.0)
    base.eval()
    rgb, ir = torch.randn(2, 3, 64, 64), torch.randn(2, 3, 64, 64) * 3
    ref = base(rgb)
    stem = ir_stem.install(m)
    stem.eval()
    out = stem(torch.cat([rgb, ir], 1))
    assert torch.equal(out, ref), "zero-initialised IR branch must reproduce the RGB stem exactly"

    stem.train()
    loss = stem(torch.cat([rgb, ir], 1)).square().mean()
    loss.backward()
    g = stem.ir_conv.weight.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, "IR weights must get gradient"

    names = [n for n, _ in m.named_parameters()]
    bb = re.compile(r"^(?=.*backbone)(?!.*ir_conv)(?!.*(?:norm|bn|bias)).*$")
    irg = re.compile(r"^(?=.*ir_conv).*$")
    assert [n for n in names if irg.match(n)] == ["backbone.backbone.patch_embed.convs.0.ir_conv.weight"]
    assert not any(bb.match(n) and irg.match(n) for n in names), "IR group must be exclusive"

    stem.eval()
    before = stem(torch.cat([rgb, ir], 1))
    for mod in list(m.modules()):
        if hasattr(mod, "convert_to_deploy"):
            mod.convert_to_deploy()
    assert torch.equal(stem(torch.cat([rgb, ir], 1)), before), "deploy pass must not change the IR stem"
    print("ok: exact RGB equivalence at init, IR gradient, exclusive optimizer group, deploy-safe")


if __name__ == "__main__":
    main()
