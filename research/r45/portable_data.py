"""Cross-platform, resumable sample order and deterministic LT-DETR transforms."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Iterator, TypedDict


class PortableItem(TypedDict):
    image_path: str
    image: Any
    bboxes: Any
    classes: Any
    original_size: tuple[int, int]
    r45_ordinal: int
    r45_index: int


class PortableBatch(TypedDict):
    image_path: list[str]
    image: Any
    bboxes: list[Any]
    classes: list[Any]
    original_size: list[tuple[int, int]]
    r45_ordinal: Any
    r45_index: Any


def _permutation(size: int, seed: int, epoch: int) -> list[int]:
    def key(index: int) -> tuple[bytes, int]:
        payload = f"{seed}\0{epoch}\0{index}".encode("ascii")
        return hashlib.sha256(payload).digest(), index

    return sorted(range(size), key=key)


def _sample_seed(seed: int, ordinal: int) -> int:
    payload = f"{seed}\0{ordinal}".encode("ascii")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _legacy_random_seeds(seed: int, ordinal: int) -> tuple[int, int]:
    digest = hashlib.sha256(f"{seed}\0{ordinal}".encode("ascii")).digest()
    return int.from_bytes(digest, "big"), int.from_bytes(digest[:4], "big")


class PortableSampler:
    """Epoch-bounded deterministic permutation with an explicitly committed cursor.

    Iteration and DataLoader prefetch never change ``cursor``. The training loop
    advances it only after it has actually consumed a batch by calling commit().
    """

    algorithm = "sha256-seed-epoch-index-v1"

    def __init__(self, size: int = 1400, seed: int = 45, cursor: int = 0):
        self.size = self._require_int("size", size, minimum=1)
        self.seed = self._require_int("seed", seed, minimum=0)
        self.cursor = self._require_int("cursor", cursor, minimum=0)
        self._check_cursor()

    @staticmethod
    def _require_int(name: str, value: Any, minimum: int) -> int:
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an int >= {minimum}, got {value!r}")
        return value

    @property
    def epoch(self) -> int:
        return self.cursor // self.size

    @property
    def offset(self) -> int:
        return self.cursor % self.size

    def __len__(self) -> int:
        # LT-DETR's native schedule clock is based on the full Train1400 length.
        return self.size

    def __iter__(self) -> Iterator[tuple[int, int]]:
        # Snapshot committed state once. Prefetch may exhaust this iterator, but
        # only commit() changes the next iterator's starting point.
        start = self.cursor
        epoch = start // self.size
        offset = start % self.size
        order = _permutation(self.size, self.seed, epoch)
        for position in range(offset, self.size):
            yield order[position], epoch * self.size + position

    def commit(self, ordinals: Iterable[int]) -> None:
        if hasattr(ordinals, "detach"):
            ordinals = ordinals.detach().cpu().tolist()  # type: ignore[union-attr]
        elif hasattr(ordinals, "tolist"):
            ordinals = ordinals.tolist()  # type: ignore[union-attr]
        values = list(ordinals)
        if not values:
            raise ValueError("cannot commit an empty batch")
        for value in values:
            self._require_int("ordinal", value, minimum=0)
        expected = list(range(self.cursor, self.cursor + len(values)))
        if values != expected:
            raise ValueError(
                f"commit must be contiguous from cursor {self.cursor}: "
                f"got {values}, expected {expected}"
            )
        if values[-1] // self.size != self.cursor // self.size:
            raise ValueError("one consumed batch may not cross a Train1400 epoch")
        self.cursor += len(values)

    def state_dict(self) -> dict[str, Any]:
        epoch, offset = divmod(self.cursor, self.size)
        order = _permutation(self.size, self.seed, epoch)
        return {
            "algorithm": self.algorithm,
            "seed": self.seed,
            "size": self.size,
            "cursor": self.cursor,
            "epoch": epoch,
            "offset": offset,
            "current_permutation": order,
            "next_ids": order[offset : min(offset + 8, self.size)],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        required = {
            "algorithm", "seed", "size", "cursor", "epoch", "offset",
            "current_permutation", "next_ids",
        }
        if type(state) is not dict or set(state) != required:
            raise ValueError(f"sampler state keys differ: {set(state) if isinstance(state, dict) else type(state)}")
        if state["algorithm"] != self.algorithm:
            raise ValueError(f"sampler algorithm mismatch: {state['algorithm']!r}")
        size = self._require_int("size", state["size"], 1)
        seed = self._require_int("seed", state["seed"], 0)
        cursor = self._require_int("cursor", state["cursor"], 0)
        epoch = self._require_int("epoch", state["epoch"], 0)
        offset = self._require_int("offset", state["offset"], 0)
        if (size, seed) != (self.size, self.seed):
            raise ValueError("sampler size or seed differs from checkpoint")
        if (epoch, offset) != divmod(cursor, size):
            raise ValueError("sampler epoch/offset do not match cursor")
        current = state["current_permutation"]
        next_ids = state["next_ids"]
        if type(current) is not list or any(type(i) is not int for i in current):
            raise ValueError("current_permutation must be a plain integer list")
        if type(next_ids) is not list or any(type(i) is not int for i in next_ids):
            raise ValueError("next_ids must be a plain integer list")
        expected_order = _permutation(size, seed, epoch)
        if current != expected_order:
            raise ValueError("checkpoint permutation is not the canonical SHA-256 order")
        if next_ids != expected_order[offset : min(offset + 8, size)]:
            raise ValueError("checkpoint next_ids do not match its cursor")
        self.cursor = cursor
        self._check_cursor()

    def _check_cursor(self) -> None:
        if self.cursor < 0:
            raise ValueError("cursor must be nonnegative")


_DISABLED_BATCH_AUGS = ("mosaic", "mixup", "copyblend", "scale_jitter")


def _validate_disabled_augmentations(transform_args: Any, owner: str) -> None:
    active = [name for name in _DISABLED_BATCH_AUGS
              if getattr(transform_args, name, None) is not None]
    if active:
        raise ValueError(f"R45 portable input requires {owner} disabled: {active}")


class PortableDataset:
    """Adapter for LightlyTrain's native COCO object-detection TaskDataset."""

    def __init__(self, native: Any, seed: int = 45, accumulation_steps: int = 16):
        self.native = native
        self.seed = PortableSampler._require_int("seed", seed, 0)
        self.accumulation_steps = PortableSampler._require_int(
            "accumulation_steps", accumulation_steps, 1
        )
        if not hasattr(native, "image_info") or not hasattr(native, "dataset_args"):
            raise TypeError("PortableDataset requires a native TaskDataset")

    def __len__(self) -> int:
        return len(self.native)

    @property
    def dataset_args(self) -> Any:
        return self.native.dataset_args

    @property
    def transform(self) -> Any:
        return self.native.transform

    def __getattr__(self, name: str) -> Any:
        native = self.__dict__.get("native")
        if native is None:
            raise AttributeError(name)
        return getattr(native, name)

    def set_transform(self, transform: Any) -> None:
        _validate_disabled_augmentations(transform.transform_args, "train transform")
        self.native.set_transform(transform)

    def get_batch_collate_fn_cls(self) -> type["PortableCollate"]:
        native_collate_cls = self.native.get_batch_collate_fn_cls()
        if native_collate_cls is PortableCollate:
            return PortableCollate
        from lightly_train._transforms.ltdetr_transforms.object_detection import (
            LTDETRObjectDetectionCollateFunction,
        )

        if native_collate_cls is not LTDETRObjectDetectionCollateFunction:
            raise TypeError("PortableDataset requires the native LT-DETR detector collate")
        return PortableCollate

    def __getitem__(self, key: tuple[int, int]) -> PortableItem:
        if not isinstance(key, tuple) or len(key) != 2:
            raise TypeError("PortableDataset indices must be (native_index, ordinal)")
        index, ordinal = key
        index = PortableSampler._require_int("index", index, 0)
        ordinal = PortableSampler._require_int("ordinal", ordinal, 0)
        if index >= len(self.native):
            raise IndexError(index)

        import numpy as np
        from lightly_train._data import file_helpers
        from lightly_train._transforms.ltdetr_transforms.utils import (
            normalize_bboxes_and_labels,
        )

        transform = self.native.transform
        _validate_disabled_augmentations(transform.transform_args, "train transform")
        step = ordinal // self.accumulation_steps
        transform.set_step(step)
        compose = transform._transform_compose.get_transform(
            skip_zoomout_ioucrop=False
        )
        if not hasattr(compose, "set_random_seed"):
            raise RuntimeError("Albumentations Compose.set_random_seed is required")
        compose.set_random_seed(_sample_seed(self.seed, ordinal))

        row = self.native.image_info[index]
        image_path = Path(row["image_path"])
        if not image_path.exists():
            raise FileNotFoundError(f"Image file {image_path} does not exist")
        image = file_helpers.open_image_numpy(image_path)
        height, width, channels = image.shape
        if channels != 3:
            raise ValueError(f"Expected native RGB image, got shape {image.shape}")
        boxes = np.asarray(json.loads(row["bboxes"]), dtype=np.float64).reshape(-1, 4)
        classes = np.asarray(json.loads(row["class_labels"]), dtype=np.int64)
        if len(boxes) != len(classes):
            raise ValueError("native image_info has different box and class counts")
        # LT-DETR 0.18's RandomIoUCropV2 still calls module-level Python and
        # NumPy RNGs. Seed those legacy calls per ordinal and restore their exact
        # prior states so single-worker training cannot perturb unrelated code.
        import random

        py_state = random.getstate()
        np_state = np.random.get_state()
        py_seed, np_seed = _legacy_random_seeds(self.seed, ordinal)
        random.seed(py_seed)
        np.random.seed(np_seed)
        try:
            transformed = compose(image=image, bboxes=boxes, class_labels=classes)
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)
        bboxes, class_labels = normalize_bboxes_and_labels(
            transformed["bboxes"], transformed["class_labels"]
        )
        output: PortableItem = {
            "image_path": str(image_path),
            "image": transformed["image"],
            "bboxes": bboxes,
            "classes": class_labels,
            "original_size": (width, height),
            "r45_ordinal": ordinal,
            "r45_index": index,
        }
        return output


class PortableCollate:
    """Native LT-DETR collate with stable source IDs carried into each batch."""

    def __init__(self, split: str, transform_args: Any):
        from lightly_train._transforms.ltdetr_transforms.object_detection import (
            LTDETRObjectDetectionCollateFunction,
        )

        _validate_disabled_augmentations(transform_args, "collate transform")
        self._native = LTDETRObjectDetectionCollateFunction(
            split=split, transform_args=transform_args
        )

    def __call__(self, items: list[PortableItem]) -> PortableBatch:
        if not items:
            raise ValueError("empty collate batch")
        ordinals = [PortableSampler._require_int("ordinal", x["r45_ordinal"], 0)
                    for x in items]
        indices = [PortableSampler._require_int("index", x["r45_index"], 0)
                   for x in items]
        if any(o // 16 != ordinals[0] // 16 for o in ordinals):
            raise ValueError("one batch may not cross an optimizer-step transform boundary")
        batch = self._native(items)
        import torch
        batch["r45_ordinal"] = torch.tensor(ordinals, dtype=torch.int64)
        batch["r45_index"] = torch.tensor(indices, dtype=torch.int64)
        return batch

    def __getattr__(self, name: str) -> Any:
        native = self.__dict__.get("_native")
        if native is None:
            raise AttributeError(name)
        return getattr(native, name)
