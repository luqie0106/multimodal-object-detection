"""R37 RGB crop-label prototype; no trainer registration or shared-source mutation.

Input: PIL RGB and official prepared XYXY tv_tensors target. All intersecting
boxes survive unless either clipped side is below one native crop pixel.
"""
import math
import torch
from torchvision import tv_tensors


def corner_windows(size):
    w, h = size
    cw, ch = math.ceil(w * .625), math.ceil(h * .625)
    return [(x, y, x + cw, y + ch) for y in (0, h - ch) for x in (0, w - cw)]


def crop_target(image, target, window):
    if image.mode != 'RGB' or any(k in target for k in ('masks', 'keypoints')):
        raise ValueError('Only prepared RGB box targets are supported')
    x, y, right, bottom = window
    w, h = right - x, bottom - y
    if not (0 <= x < right <= image.width and 0 <= y < bottom <= image.height):
        raise ValueError('Window outside image')
    boxes = target['boxes'].as_subclass(torch.Tensor).clone()
    boxes -= boxes.new_tensor([x, y, x, y])
    boxes[:, 0::2].clamp_(0, w)
    boxes[:, 1::2].clamp_(0, h)
    sides = boxes[:, 2:] - boxes[:, :2]
    keep = (sides >= 1).all(1)
    out = dict(target)
    out['boxes'] = tv_tensors.BoundingBoxes(boxes[keep], format='XYXY', canvas_size=(h, w))
    for key in ('labels', 'iscrowd'):
        out[key] = target[key][keep].clone()
    out['area'] = sides[keep].prod(1)
    out['orig_size'] = torch.tensor([w, h], dtype=target['orig_size'].dtype)
    return image.crop(window), out
