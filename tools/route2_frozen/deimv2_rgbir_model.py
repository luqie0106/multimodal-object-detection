"""DEIMv2 glue for the RGB+IR experiment. Import this module BEFORE building YAMLConfig; nothing in the DEIMv2 sources is edited.

It registers (into DEIMv2's own registry, not D-FINE's):
  DEIMRGBIR              DEIMv2 with an IR side branch (tools/teammate/dfine_rgbir.py: bounded-offset sampling at the offset position,
                         zero-init output, GroupNorm IR encoder). ir_mode: fuse | none (RGB-only control) | rgb_copy (capacity control).
                         ImageNet normalisation of the RGB channels happens INSIDE forward, so the data pipeline carries raw [0,1]
                         6-channel tensors (RGB then IR); MixUp / CopyBlend / interpolate are affine-linear, so they commute with it.
  CocoDetectionRGBIR     COCO dataset that also loads the IR image of the same file name into target['ir'].
  Mosaic                 (force-registered under the ORIGINAL name) Mosaic that builds the same layout for RGB and IR.
  RandomPhotometricDistort (force-registered under the ORIGINAL name) distorts RGB only.
  StackIR                concatenates the converted RGB tensor and target['ir'] into one (6, H, W) image.
Re-using the original names keeps DEIMv2's Compose policy (which switches Mosaic and ZoomOut/IoUCrop by class name) exactly as upstream.
All geometric v2 transforms receive RGB and IR in one call, so they share one set of random parameters.
"""

import os

import PIL.Image
import torch
import torch.nn as nn
import torchvision.transforms.v2 as T

from engine.core import register
from engine.data._misc import Image
from engine.data.dataset.coco_dataset import CocoDetection as _CocoDetection
from engine.data.transforms.mosaic import Mosaic as _Mosaic

from dfine_rgbir import RGBIRFusion

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@register()
class CocoDetectionRGBIR(_CocoDetection):
    __inject__ = ["transforms"]
    __share__ = ["remap_mscoco_category"]

    def __init__(self, img_folder, ann_file, transforms, ir_folder, return_masks=False, remap_mscoco_category=False):
        super().__init__(img_folder, ann_file, transforms, return_masks, remap_mscoco_category)
        self.ir_folder = ir_folder

    def load_item(self, idx):
        image, target = super().load_item(idx)
        name = self.coco.loadImgs(self.ids[idx])[0]["file_name"]
        ir = PIL.Image.open(os.path.join(self.ir_folder, name)).convert("RGB")  # grey replicated to 3 channels, as in the YOLO loader
        if ir.size != image.size:
            raise ValueError(f"RGB/IR size differ for {name}: {image.size} vs {ir.size}")
        target["ir"] = ir
        return image, target


@register(force=True)
class Mosaic(_Mosaic):
    """Upstream Mosaic (cache mode) with the IR image riding in target['ir'] and mosaicked with the identical layout."""

    @staticmethod
    def _clone(tensor_dict):
        return {k: (v.copy() if isinstance(v, PIL.Image.Image) else v.clone()) for k, v in tensor_dict.items()}

    def create_mosaic_from_cache(self, mosaic_samples, max_height, max_width):
        placement = [[0, 0], [max_width, 0], [0, max_height], [max_width, max_height]]
        offsets = torch.tensor(placement).repeat(1, 2)
        size = (max_width * 2, max_height * 2)
        merged = PIL.Image.new(mosaic_samples[0]["img"].mode, size, 0)
        merged_ir = PIL.Image.new(mosaic_samples[0]["labels"]["ir"].mode, size, 0)
        targets = []
        for i, sample in enumerate(mosaic_samples):
            target = sample["labels"]
            merged.paste(sample["img"], placement[i])
            merged_ir.paste(target.pop("ir"), placement[i])
            target["boxes"] = target["boxes"] + offsets[i]
            targets.append(target)
        merged_target = {key: torch.cat([t[key] for t in targets]) for key in targets[0]}
        merged_target["ir"] = merged_ir
        return merged, merged_target


@register(force=True)
class RandomPhotometricDistort(nn.Module):
    """Photometric distortion on the RGB image only; the IR image in the target is untouched."""

    def __init__(self, p=0.5):
        super().__init__()
        self.distort = T.RandomPhotometricDistort(p=p)

    def forward(self, *inputs):
        image, target, dataset = inputs if len(inputs) > 1 else inputs[0]
        return self.distort(image), target, dataset


@register()
class StackIR(nn.Module):
    def forward(self, *inputs):
        image, target, dataset = inputs if len(inputs) > 1 else inputs[0]
        target = dict(target)
        return Image(torch.cat([image, target.pop("ir")], 0)), target, dataset


@register()
class DEIMRGBIR(nn.Module):
    __inject__ = ["backbone", "encoder", "decoder"]

    def __init__(self, backbone, encoder, decoder, ir_mode="fuse", max_shift_px=64, points=4, ir_channels=(32, 64, 96)):
        super().__init__()
        if ir_mode not in ("fuse", "none", "rgb_copy"):
            raise ValueError(f"ir_mode must be fuse | none | rgb_copy, got {ir_mode}")
        self.backbone, self.encoder, self.decoder = backbone, encoder, decoder
        self.ir_mode = ir_mode
        self.ir_override = None  # diagnostics only: None | "zero" | "shuffle"
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        channels = tuple(conv.out_channels for conv in backbone.convs)  # DINOv3STAs hidden_dim at strides 8/16/32
        self.fusion = None if ir_mode == "none" else RGBIRFusion(
            rgb_channels=channels, strides=(8, 16, 32), max_shift_px=(max_shift_px,) * 3, ir_channels=tuple(ir_channels), points=points)

    def _ir(self, x):
        mode = self.ir_override or self.ir_mode
        if mode == "rgb_copy":
            return x[:, :3]
        if mode == "zero":
            return torch.zeros_like(x[:, 3:])
        if mode == "shuffle":
            return x[:, 3:].roll(1, 0)  # cross-image permutation (needs batch >= 2)
        return x[:, 3:]

    def forward(self, x, targets=None):
        if x.shape[1] != 6:
            raise ValueError(f"DEIMRGBIR expects 6 channels (RGB then IR, values in [0,1]), got {x.shape[1]}")
        feats = self.backbone((x[:, :3] - self.mean) / self.std)
        if self.fusion is not None:
            feats = self.fusion(feats, self._ir(x))
        return self.decoder(self.encoder(feats), targets)

    def deploy(self):
        self.eval()
        for m in self.modules():
            if hasattr(m, "convert_to_deploy"):
                m.convert_to_deploy()
        return self
