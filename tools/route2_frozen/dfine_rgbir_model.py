"""D-FINE glue for the RGB+IR experiment: registers into D-FINE's config registry the model, the 6-channel dataset and its transforms.

Import this module BEFORE building YAMLConfig (train_rgbir.py does). Nothing here edits the D-FINE sources.

Data contract (RGB coordinate system is the only output system):
  * the RGB image is the dataset image; the IR image is read from ir_folder with the SAME file name and carried in target["ir"];
  * torchvision v2 geometric transforms (zoom-out, IoU crop, flip, resize) apply one set of random parameters to every image in the sample,
    so RGB, IR and boxes always get the same geometry; sizes must match or v2 raises (fail fast);
  * photometric distortion is applied to the RGB image ONLY (RandomPhotometricDistortRGB);
  * ConvertPILImage turns both into float tensors, StackIR concatenates them to one (6, H, W) tensor, RGB first.
"""

import os

import PIL.Image
import torch
import torch.nn as nn
import torchvision.transforms.v2 as T

from src.core import register
from src.data._misc import Image
from src.data.dataset.coco_dataset import CocoDetection

from dfine_rgbir import RGBIRFusion


@register()
class CocoDetectionRGBIR(CocoDetection):
    __inject__ = ["transforms"]
    __share__ = ["remap_mscoco_category"]

    def __init__(self, img_folder, ann_file, transforms, ir_folder, return_masks=False, remap_mscoco_category=False):
        super().__init__(img_folder, ann_file, transforms, return_masks, remap_mscoco_category)
        self.ir_folder = ir_folder

    def load_item(self, idx):
        image, target = super().load_item(idx)
        ir_path = os.path.join(self.ir_folder, os.path.basename(target["image_path"]))
        ir = PIL.Image.open(ir_path).convert("RGB")  # greyscale replicated to 3 channels, as in the YOLO loader (IMREAD_COLOR)
        if ir.size != image.size:
            raise ValueError(f"RGB/IR size differ for {ir_path}: {image.size} vs {ir.size}")
        target["ir"] = ir
        return image, target


def _unpack(inputs):
    sample = inputs if len(inputs) > 1 else inputs[0]
    return sample


@register()
class RandomPhotometricDistortRGB(nn.Module):
    """RandomPhotometricDistort on the RGB image only; the IR image in the target is left untouched."""

    def __init__(self, p=0.5):
        super().__init__()
        self.distort = T.RandomPhotometricDistort(p=p)

    def forward(self, *inputs):
        image, target, dataset = _unpack(inputs)
        return self.distort(image), target, dataset


@register()
class StackIR(nn.Module):
    """Concatenate the converted RGB tensor and target['ir'] into one (6, H, W) image; RGB first."""

    def forward(self, *inputs):
        image, target, dataset = _unpack(inputs)
        target = dict(target)
        ir = target.pop("ir")
        return Image(torch.cat([image, ir], 0)), target, dataset


@register()
class DFINERGBIR(nn.Module):
    """D-FINE with an IR side branch. Same top-level keys as DFINE (backbone / encoder / decoder), so the COCO checkpoint loads unchanged;
    the extra `fusion.*` keys are new, randomly initialised and zero-output (the model starts equal to the RGB model)."""

    __inject__ = ["backbone", "encoder", "decoder"]

    def __init__(self, backbone, encoder, decoder, max_shift_px=32, points=4, ir_channels=(32, 64, 96)):
        super().__init__()
        self.backbone, self.encoder, self.decoder = backbone, encoder, decoder
        channels = tuple(backbone._out_channels[i] for i in backbone.return_idx)  # HGNetv2 keeps all four stage widths
        self.fusion = RGBIRFusion(rgb_channels=channels, strides=(8, 16, 32), max_shift_px=(max_shift_px,) * 3, ir_channels=tuple(ir_channels), points=points)

    def forward(self, x, targets=None):
        if x.shape[1] != 6:
            raise ValueError(f"DFINERGBIR expects 6 channels (RGB then IR), got {x.shape[1]}")
        feats = self.fusion(self.backbone(x[:, :3]), x[:, 3:])
        return self.decoder(self.encoder(feats), targets)

    def deploy(self):
        self.eval()
        for m in self.modules():
            if hasattr(m, "convert_to_deploy"):
                m.convert_to_deploy()
        return self


def predict_image(model, postprocessor, rgb_path, ir_path, size, device):
    """Inference core shared with the collector: direct resize of both images to size x size, RGB first, returns (labels, boxes_xyxy_px, scores)."""
    rgb = PIL.Image.open(rgb_path).convert("RGB")
    ir = PIL.Image.open(ir_path).convert("RGB")
    if rgb.size != ir.size:
        raise ValueError(f"RGB/IR size differ: {rgb_path}")
    w, h = rgb.size
    to_t = lambda im: T.functional.pil_to_tensor(im.resize((size, size), PIL.Image.BILINEAR)).float() / 255
    x = torch.cat([to_t(rgb), to_t(ir)], 0).unsqueeze(0).to(device)
    with torch.no_grad():
        labels, boxes, scores = postprocessor(model(x), torch.tensor([[w, h]], device=device))
    return labels[0], boxes[0], scores[0]
