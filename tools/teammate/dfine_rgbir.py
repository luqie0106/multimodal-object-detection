"""RGB-IR side fusion for D-FINE (offset-tolerant, RGB coordinate system). Prototype: NOT yet executed (no torch on the dev machine
and the AutoDL server was unreachable when written); tests/test_dfine_rgbir.py is the CPU admission test to run first.

Design (one hypothesis, see docs/MMD_route2_multimodal_next_stage.md):
  * RGB path = unchanged pretrained D-FINE backbone/encoder/decoder (full COCO + MMD fine-tune inheritance).
  * IR path = light CNN giving stride 8/16/32 features from the IR image only.
  * Per scale: K bounded-offset samples of the IR feature (grid_sample, offsets predicted from RGB+IR features, |offset| <= max_shift_px),
    softmax-weighted, projected to the RGB channel count, multiplied by an IR-validity mask (black borders) and a learned gate, and ADDED to the RGB feature.
  * Zero-initialised output projection => the model starts exactly equal to the RGB model. Consequence: on the FIRST backward only the projection
    receives gradient (the IR encoder / offset heads are shielded); they train from the second step on. The test checks this explicitly.
Input contract: one 6-channel tensor (RGB first, IR second), identical geometric transform for both, photometric augmentation on RGB only.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn(cin, cout, stride):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class IRPyramid(nn.Module):
    """3-channel IR image -> features at stride 8, 16, 32."""

    def __init__(self, channels=(32, 64, 96)):
        super().__init__()
        c0, c1, c2 = channels
        self.stem = nn.Sequential(conv_bn(3, 16, 2), conv_bn(16, c0, 2), conv_bn(c0, c0, 2))  # stride 8
        self.s16 = nn.Sequential(conv_bn(c0, c1, 2), conv_bn(c1, c1, 1))
        self.s32 = nn.Sequential(conv_bn(c1, c2, 2), conv_bn(c2, c2, 1))

    def forward(self, ir):
        f8 = self.stem(ir)
        f16 = self.s16(f8)
        return [f8, f16, self.s32(f16)]


class ScaleFusion(nn.Module):
    def __init__(self, c_rgb, c_ir, stride, max_shift_px, points=4, mid=32):
        super().__init__()
        self.points, self.limit = points, max_shift_px / stride  # offset bound in feature-map cells
        self.rgb_red = nn.Conv2d(c_rgb, mid, 1)
        self.offset = nn.Conv2d(mid + c_ir, 2 * points, 3, 1, 1)
        self.weight = nn.Conv2d(mid + c_ir, points, 3, 1, 1)
        self.gate = nn.Conv2d(mid + c_ir, 1, 1)
        self.proj = nn.Conv2d(c_ir, c_rgb, 1)
        for m in (self.offset, self.weight):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        # Break the symmetry between the K sampling points: with identical init they get identical gradients, stay identical forever and the
        # softmax weights never receive a gradient (found by the CPU admission run). Each point starts a small step along its own direction
        # (pre-tanh 0.2 of the bound); the output projection is still zero, so the model is still exactly RGB-equivalent at init.
        directions = torch.tensor([(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0), (0.7, 0.7), (-0.7, -0.7), (0.7, -0.7), (-0.7, 0.7)])
        with torch.no_grad():
            self.offset.bias.copy_(0.2 * directions[torch.arange(points) % len(directions)].reshape(-1))
        nn.init.zeros_(self.proj.weight)  # RGB-preserving start
        nn.init.zeros_(self.proj.bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, 2.0)  # gate starts ~0.88, like M2

    def forward(self, f_rgb, f_ir, valid):
        b, _, h, w = f_rgb.shape
        joint = torch.cat([self.rgb_red(f_rgb), f_ir], 1)
        off = torch.tanh(self.offset(joint)).view(b, self.points, 2, h, w) * self.limit
        wgt = torch.softmax(self.weight(joint), 1)
        ys, xs = torch.meshgrid(torch.arange(h, device=f_rgb.device), torch.arange(w, device=f_rgb.device), indexing="ij")
        base = torch.stack([xs, ys], -1).to(f_rgb.dtype)  # h,w,2 in cells
        sampled = 0
        for k in range(self.points):
            pos = base[None] + off[:, k].permute(0, 2, 3, 1)  # b,h,w,2
            grid = torch.stack([2 * pos[..., 0] / max(w - 1, 1) - 1, 2 * pos[..., 1] / max(h - 1, 1) - 1], -1)
            sampled = sampled + wgt[:, k:k + 1] * F.grid_sample(f_ir, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        return f_rgb + self.proj(sampled) * torch.sigmoid(self.gate(joint)) * valid


class RGBIRFusion(nn.Module):
    """Adds IR side features to the three backbone outputs. forward(rgb_feats, ir_image) -> list of fused features."""

    def __init__(self, rgb_channels=(512, 1024, 2048), strides=(8, 16, 32), max_shift_px=(32, 32, 32), ir_channels=(32, 64, 96), points=4):
        super().__init__()
        self.ir = IRPyramid(ir_channels)
        self.fuse = nn.ModuleList(ScaleFusion(cr, ci, s, m, points) for cr, ci, s, m in zip(rgb_channels, ir_channels, strides, max_shift_px))

    def forward(self, rgb_feats, ir_image):
        valid_px = (ir_image.mean(1, keepdim=True) > 8 / 255).to(ir_image.dtype)  # black border / no-signal mask
        ir_feats = self.ir(ir_image)
        out = []
        for f_rgb, f_ir, fuse in zip(rgb_feats, ir_feats, self.fuse):
            valid = F.interpolate(valid_px, size=f_rgb.shape[-2:], mode="area")
            out.append(fuse(f_rgb, f_ir, valid))
        return out


class DFINERGBIR(nn.Module):
    """Wraps a built D-FINE (backbone, encoder, decoder). x is a (B,6,H,W) tensor: RGB then IR."""

    def __init__(self, dfine, **kw):
        super().__init__()
        self.dfine = dfine
        bb = dfine.backbone  # HGNetv2 keeps all four stage widths in _out_channels; return_idx picks the three used (strides 8/16/32)
        channels = kw.pop("rgb_channels", None) or tuple(bb._out_channels[i] for i in bb.return_idx)
        self.fusion = RGBIRFusion(rgb_channels=channels, **kw)

    def forward(self, x, targets=None):
        feats = self.dfine.backbone(x[:, :3])
        feats = self.fusion(feats, x[:, 3:6])
        return self.dfine.decoder(self.dfine.encoder(feats), targets)

    def deploy(self):
        self.eval()
        self.dfine.deploy()
        return self
