"""Route2 ca158d4: tools/teammate/deimv2_rgbir_model.py, adapted to EdgeCrafter's
(image, target) tuple. Its v2 transforms process both images in the same call.
No detector-side fusion code from Route2 is used.
"""
from pathlib import Path
import sys
import os

import PIL.Image
import torch
import torch.nn as nn
import torchvision.transforms.v2 as T

from engine.core import register
from engine.data._misc import Image
from engine.data.dataset.coco_dataset import CocoDetection as _CocoDetection
from engine.data.transforms.mosaic import Mosaic as _Mosaic



IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@register()
class CocoDetectionRGBIR(_CocoDetection):
    __inject__ = ["transforms"]
    __share__ = ["remap_mscoco_category"]

    def __init__(self, img_folder, ann_file, transforms, ir_folder, return_masks=False, remap_mscoco_category=False):
        super().__init__(img_folder, ann_file, transforms, return_masks, remap_mscoco_category)
        self.ir_folder = ir_folder
        self.permute_ir = False
        names = sorted((v["file_name"] for v in self.coco.imgs.values()), key=lambda n: Path(n).stem)
        self.previous_ir = dict(zip(names, names[-1:] + names[:-1]))
        missing = [n for n in names if not (Path(ir_folder)/n).is_file()]
        if missing:
            raise FileNotFoundError(missing[:5])

    def load_item(self, idx):
        image, target = super().load_item(idx)
        name = self.coco.loadImgs(self.ids[idx])[0]["file_name"]
        if self.permute_ir:
            name = self.previous_ir[name]
        ir = PIL.Image.open(os.path.join(self.ir_folder, name)).convert("RGB")  # grey replicated to 3 channels, as in the YOLO loader
        # Unpaired H600 permutation only: resize both native views directly to 1024.
        if not self.permute_ir and ir.size != image.size:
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
        image, target = inputs if len(inputs) > 1 else inputs[0]
        return self.distort(image), target


@register()
class StackIR(nn.Module):
    def forward(self, *inputs):
        image, target = inputs if len(inputs) > 1 else inputs[0]
        target = dict(target)
        return Image(torch.cat([image, target.pop("ir")], 0)), target

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"kiro/rgbir"))
import ir_stem

def configure(cfg):
    raw = cfg.yaml_cfg
    for loader in ("train_dataloader","val_dataloader"):
        ds = raw[loader]["dataset"]
        ds.update(type="CocoDetectionRGBIR", ir_folder=str(Path(ds["img_folder"]).parent/"infrared"))
        ds["transforms"]["ops"].append({"type":"StackIR"})
    groups = raw["optimizer"]["params"]
    for g in groups[:2]:
        g["params"] = "^(?!.*ir_conv)" + g["params"][1:]
    groups.append({"params": r"^(?=.*ir_conv).*$", "lr": ir_stem.IR_LR})
    raw["scaler"]["enabled"] = False
    return cfg
