"""R38 batch-aligned crop slots around the unchanged R28 dataset and collator.

Sampler tokens carry slot identity into spawned workers. Native b2 minibatches
remain intact, so MixUp/CopyBlend retain the original two-image object pool.
All loader state is epoch-derived; persistent workers are deliberately disabled.
"""
from copy import deepcopy
import random

import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from research.r37_scale.crop import corner_windows, crop_target


class SlotSampler(Sampler):
    def __init__(self, size, seed=0, order=None):
        if size % 8:
            raise ValueError('Exact 25% b2 slots require a multiple of eight images')
        self.size, self.seed, self.epoch, self.order = size, seed, 0, order

    def set_epoch(self, epoch):
        if not 0 <= epoch < 100:
            raise ValueError('R38 epoch index must be in [0,100)')
        self.epoch = epoch

    def __len__(self):
        return self.size

    def __iter__(self):
        order = list(range(self.size)) if self.order is None else list(self.order)
        if len(order) != self.size or len(set(order)) != self.size:
            raise ValueError('Each source image must occur once per natural epoch')
        if self.order is None:
            # Local RNG never perturbs native augmentation or model RNG streams.
            random.Random(self.seed + self.epoch * 1000003).shuffle(order)
        crop_index = 0
        for slot, index in enumerate(order):
            crop = (slot // 2 + self.epoch) % 4 == 3
            corner = (crop_index + self.epoch) % 4 if crop else -1
            crop_index += int(crop)
            yield index, corner, self.epoch


class SlotDataset(Dataset):
    def __init__(self, native, crop_transforms):
        self.native, self.crop_transforms = native, crop_transforms
        self.epoch = 0

    def __len__(self):
        return len(self.native)

    def set_epoch(self, epoch):
        self.epoch = epoch
        self.native.set_epoch(epoch)

    def __getitem__(self, token):
        index, corner, epoch = token
        if epoch != self.epoch:
            raise ValueError('Worker received a stale epoch/slot token')
        if corner < 0:
            image, target = self.native[index]  # exact original native Compose path
        else:
            image, target = self.native.load_item(index)
            image, target = crop_target(image, target, corner_windows(image.size)[corner])
            image, target, _ = self.crop_transforms(image, target, self.native)
        target['r38_corner'] = torch.tensor(corner)
        target['r38_epoch'] = torch.tensor(epoch)
        return image, target


class SlotCollate:
    def __init__(self, native):
        self.native = native
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch
        self.native.set_epoch(epoch)

    def __call__(self, items):
        crop = [int(t['r38_corner']) >= 0 for _, t in items]
        if len(items) != 2 or len(set(crop)) != 1:
            raise ValueError('Crop and native slots may never share a minibatch')
        if any(int(t['r38_epoch']) != self.epoch for _, t in items):
            raise ValueError('Collator epoch differs')
        if not crop[0]:
            return self.native(items)
        # No native collator call: no MixUp, CopyBlend, multiscale or self-blend.
        if any('mixup' in t or t['image_id'].numel() != 1 for _, t in items):
            raise ValueError('Crop slot contains compound augmentation')
        return torch.stack([image for image, _ in items]), [t for _, t in items]


class SlotLoader(DataLoader):
    def set_epoch(self, epoch):
        self.sampler.set_epoch(epoch)
        self.dataset.set_epoch(epoch)
        self.collate_fn.set_epoch(epoch)


def crop_compose(native):
    """Reuse exact instantiated Resize/tensor/normalization/box conversions only."""
    from engine.data.transforms import Compose
    names = ('Resize', 'ConvertPILImage', 'Normalize', 'ConvertBoxes')
    ops = [deepcopy(op) for op in native._transforms.transforms if type(op).__name__ in names]
    if tuple(type(op).__name__ for op in ops) != names:
        raise ValueError('Pinned R28 preprocessing differs')
    # min_size=1 was already applied in native crop pixels by R37; do not drop
    # valid clipped targets after downsampling or introduce target-aware retries.
    return Compose(ops=ops)


def wrap_loader(native, seed=0, order=None):
    from r12_deim_transforms import initialize_worker
    if native.batch_size != 2 or native.persistent_workers:
        raise ValueError('R38 requires b2 and freshly seeded workers each epoch')
    dataset = SlotDataset(native.dataset, crop_compose(native.dataset))
    size = len(dataset) if order is None else len(order)
    return SlotLoader(dataset, batch_size=2, sampler=SlotSampler(size, seed, order),
        collate_fn=SlotCollate(native.collate_fn), num_workers=native.num_workers,
        pin_memory=native.pin_memory, drop_last=False, persistent_workers=False,
        worker_init_fn=initialize_worker)
