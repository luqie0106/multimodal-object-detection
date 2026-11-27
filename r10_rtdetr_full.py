"""Train the full-data 1024 batch-2 AMP RT-DETR route on all Train2000 images.

The RT-DETR trainer, checkpoint layout, EMA, optimizer and resume lifecycle are
the existing R7 implementation. This adapter only binds the registered full
training recipe and verifies its 2000-image identity.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path, PureWindowsPath

import r7_rtdetr as r7
from train_bt import prepare_data as _prepare_data
from train_bt import verify_split


CONFIG_PATH = Path(__file__).with_name("mmd_r10_rtdetr_full.json")
SCHEMA = "mmd-r10-rtdetr-full-v1"
FIT = {"batch": 2, "imgsz": 1024, "workers": 2, "epochs": 100, "nbs": 16, "amp": True}


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _full_prepare(run, dataset, split, modality):
    return _prepare_data(run, dataset, split, modality, full=True)


def _image_identity(run):
    data = run / "data"
    train = [PureWindowsPath(x).stem for x in (data / "train.txt").read_text(encoding="utf-8").splitlines() if x]
    val = [PureWindowsPath(x).stem for x in (data / "val.txt").read_text(encoding="utf-8").splitlines() if x]
    folded_train = [x.casefold() for x in train]
    folded_val = [x.casefold() for x in val]
    union = set(folded_train) | set(folded_val)
    overlap = set(folded_train) & set(folded_val)
    if (len(train) != 2000 or len(set(folded_train)) != 2000 or len(val) != 600
            or len(set(folded_val)) != 600):
        raise ValueError(f"Expected 2000 unique training stems and 600 H600 diagnostic rows; got {len(train)}/{len(val)}")
    if len(union) != 2000 or len(overlap) != 600:
        raise ValueError("Full training image union is not exactly the 2000-image Train2000 set")
    return {"train_images": 2000, "validation_images": 600,
            "unique_train_stems": len(set(folded_train)), "union_images": len(union),
            "h600_overlap_images": len(overlap),
            "h600_role": "diagnostic-only; final-epoch validation has no selection or optimization role"}


def configure(module=None):
    """Bind full-data recipe to R7 lifecycle and return the configured module."""
    module = module or r7
    recipe_raw = CONFIG_PATH.read_bytes()
    recipe = json.loads(recipe_raw)
    if recipe != {"schema": SCHEMA, **FIT}:
        raise ValueError("R10 RT-DETR full recipe file differs from the registered 1024/batch-2/AMP/100 config")
    module.EPOCHS = FIT["epochs"]
    module.SIZE = FIT["imgsz"]
    module.FIT = {**module.FIT, **FIT}
    module.PREDICT = {**module.PREDICT, "imgsz": FIT["imgsz"], "batch": 1}
    module.prepare_data = _full_prepare
    module.verify_split = verify_split
    if not hasattr(module, "_r10_full_provenance_original"):
        module._r10_full_provenance_original = module.provenance

    def provenance(args, run):
        module.verify_split(module.SPLIT)
        identity = _image_identity(run)
        data = run / "data"
        return {
            "protocol": SCHEMA,
            "run": args.name,
            "planned_epochs": FIT["epochs"],
            **identity,
            "dataset": str(args.dataset.resolve(strict=True)),
            "initial_weights_sha256": module.digest(args.weights),
            "config_sha256": sha256(recipe_raw).hexdigest(),
            "split_sha256": {name: module.digest(data / name) for name in ("data.yaml", "train.txt", "val.txt")},
            "fit": dict(FIT),
        }

    module.provenance = provenance
    if not hasattr(module, "_r10_full_inspect_original"):
        module._r10_full_inspect_original = module.inspect_checkpoint
    original_inspect = module._r10_full_inspect_original

    def inspect_checkpoint(args, run, **kwargs):
        result = original_inspect(args, run, **kwargs)
        import torch
        checkpoint = torch.load((run / "weights/last.pt").resolve(strict=True), map_location="cpu", weights_only=False)
        floating_ema = [value for value in checkpoint["ema"].state_dict().values() if value.is_floating_point()]
        if not floating_ema or any(value.dtype != torch.float32 for value in floating_ema):
            raise ValueError("R10 EMA parameters and buffers must remain FP32 under AMP")
        model = checkpoint["ema"]
        for layer in model.modules():
            if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
                if any(value is not None and value.dtype != torch.float32 for value in
                       (layer.weight, layer.bias, layer.running_mean, layer.running_var)):
                    raise ValueError("R10 EMA BatchNorm state must remain FP32")
        optimizer = checkpoint["optimizer"]
        if not optimizer.get("state") or any(
                value.is_floating_point() and value.dtype != torch.float32
                for state in optimizer["state"].values() for value in state.values() if torch.is_tensor(value)):
            raise ValueError("R10 optimizer moments must be present and FP32")
        if not checkpoint.get("scaler"):
            raise ValueError("R10 AMP checkpoint must preserve GradScaler state")
        return result

    module.inspect_checkpoint = inspect_checkpoint
    module.R10_FULL_CONFIG = {"schema": SCHEMA, "sha256": sha256(recipe_raw).hexdigest(), **FIT}
    return module


def main(argv=None):
    global CONFIG_PATH
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    config, forwarded = parser.parse_known_args(argv)
    CONFIG_PATH = config.config
    module = configure()
    # r7's CLI parser is intentionally reused to keep preflight, inspect and
    # fit semantics identical, while the module globals carry this recipe.
    import sys
    old_argv = sys.argv
    try:
        sys.argv = [old_argv[0], *forwarded]
        module.main()
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    main()
