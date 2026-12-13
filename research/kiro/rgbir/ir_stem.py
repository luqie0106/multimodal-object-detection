"""ECDet-X RGB+IR early fusion: a zero-initialised IR convolution added to the first stem convolution.

EdgeCrafter @d8752b75 ECViT embeds the image with ConvPyramidPatchEmbed: three ConvNormLayer_fuse
(conv 3x3 stride 2, no bias -> BatchNorm -> act) and a stride-2 projection to the 16-px patch grid.
IRStem replaces convs[0] and computes  act(BN(conv_rgb(x[:, :3]) + ir_conv(x[:, 3:6]))).
ir_conv starts at zero, so the wrapped detector reproduces the RGB detector exactly until the first
update; everything after the first BatchNorm (ViT, encoder, decoder, heads) is unchanged.

Use with the existing ECDet formal entry (RB research/ecdet_x/train_formal.py):
  1. build the 12-class detector and load the pretrained detector checkpoint exactly as now;
  2. ir_stem.install(model) BEFORE the EMA copy and the optimizer are created;
  3. optimizer regexes: add (?!.*ir_conv) to the two backbone groups and a group '^(?=.*ir_conv).*$'
     with lr 5e-5 (README.md); the data loader feeds 6 channels, RGB then IR, both ImageNet-normalised.
Checkpoints of the wrapped model carry the names ...patch_embed.convs.0.base.{conv,norm}.* and
...patch_embed.convs.0.ir_conv.weight; load them into a model on which install() has been called.
"""
from __future__ import annotations

from torch import nn

IR_PARAM_KEY = "ir_conv"
IR_LR = 5e-5   # the ECDet body group (between backbone 2.5e-6 and new heads 5e-4); frozen in protocol.json


class IRStem(nn.Module):
    def __init__(self, base: nn.Module):
        super().__init__()
        c = base.conv
        if c.in_channels != 3 or c.groups != 1 or c.bias is not None:
            raise ValueError(f"unexpected first stem conv: {c}")
        self.base = base
        self.ir_conv = nn.Conv2d(3, c.out_channels, c.kernel_size, c.stride, padding=c.padding, bias=False)
        nn.init.zeros_(self.ir_conv.weight)

    def forward(self, x):
        if x.shape[1] != 6:
            raise ValueError(f"IRStem expects 6 input channels (RGB, IR), got {x.shape[1]}")
        y = self.base.conv(x[:, :3]) + self.ir_conv(x[:, 3:6])
        return self.base.act(self.base.norm(y))

    def convert_to_deploy(self):
        # Deploy fusion would fold BN into the RGB conv only. Keep both convolutions and BN unfused; a
        # conv_bn_fused created on self.base by a recursive deploy pass is never used by forward().
        return None


def install(detector: nn.Module) -> IRStem:
    """detector: the ECDet DEIM-style model whose .backbone is the EdgeCrafter ViTAdapter."""
    pe = detector.backbone.backbone.patch_embed
    if isinstance(pe.convs[0], IRStem):
        raise RuntimeError("IR stem already installed")
    pe.convs[0] = IRStem(pe.convs[0])
    return pe.convs[0]


def black_ir_(x, mean, std):
    """IR-zero control on a normalised 6-channel batch: IR becomes a black image (raw 0) in place."""
    for i in range(3):
        x[:, 3 + i] = (0.0 - mean[i]) / std[i]
    return x
