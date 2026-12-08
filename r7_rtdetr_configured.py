"""Run the existing R7 RT-DETR lifecycle with a validated, hashed recipe.

This wrapper changes settings only in memory. The original R7 entrypoint and
its baseline smoke route remain unchanged.
"""
import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from pathlib import PureWindowsPath
import sys


SCHEMA = "r7-rtdetr-config-v1"
ALLOWED_KEYS = {"schema", "batch", "imgsz", "workers", "epochs", "nbs", "amp"}
DEFAULTS = {"epochs": 100, "nbs": 16, "amp": False}


def load_config(path):
    raw = path.read_bytes()
    try:
        config = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError(f"Invalid RT-DETR config JSON: {path}") from error
    if not isinstance(config, dict) or set(config) - ALLOWED_KEYS:
        raise ValueError(f"Config keys must be a subset of {sorted(ALLOWED_KEYS)}")
    required = {"schema", "batch", "imgsz", "workers"}
    if not required.issubset(config):
        raise ValueError(f"Missing required config keys: {sorted(required - set(config))}")
    values = {**DEFAULTS, **config}
    if values.get("schema") != SCHEMA:
        raise ValueError(f"Expected schema {SCHEMA}")
    for key in ("batch", "imgsz", "workers", "epochs", "nbs"):
        if type(values[key]) is not int:
            raise ValueError(f"{key} must be an integer")
    if type(values["amp"]) is not bool:
        raise ValueError("amp must be a boolean")
    if values["batch"] not in (1, 2, 4, 8):
        raise ValueError("batch must be one of 1, 2, 4, 8")
    if not 640 <= values["imgsz"] <= 1024 or values["imgsz"] % 32:
        raise ValueError("imgsz must be a multiple of 32 between 640 and 1024")
    if not 0 <= values["workers"] <= 8:
        raise ValueError("workers must be between 0 and 8")
    if values["epochs"] != 100:
        raise ValueError("The configured RT-DETR schedule is fixed at 100 epochs")
    if values["nbs"] != 16 or values["nbs"] % values["batch"]:
        raise ValueError("nbs must remain 16 and be divisible by batch")
    selected = {key: values[key] for key in ("batch", "imgsz", "workers", "epochs", "nbs", "amp")}
    return selected, sha256(raw).hexdigest()


def configure(config_path, module=None):
    if module is None:
        import r7_rtdetr as module
    recipe, config_hash = load_config(Path(config_path))
    if not hasattr(module, "_r7_config_original_provenance"):
        module._r7_config_original_provenance = module.provenance
    module.EPOCHS = recipe["epochs"]
    module.SIZE = recipe["imgsz"]
    module.FIT = {**module.FIT, **recipe}
    # Collection predicts one image at a time; only validation uses the configured train batch.
    module.PREDICT = {**module.PREDICT, "imgsz": recipe["imgsz"], "batch": 1}
    original_provenance = module._r7_config_original_provenance

    def configured_provenance(args, run):
        return {**original_provenance(args, run),
                "config_hash": config_hash,
                "configured_fit": dict(recipe),
                "configuration": {"schema": SCHEMA, "sha256": config_hash, **recipe}}

    module.provenance = configured_provenance
    module.R7_CONFIG = {"schema": SCHEMA, "sha256": config_hash, **recipe}
    return recipe, config_hash


def validate(args, module=None):
    if module is None:
        import r7_rtdetr as module
    run = (module.TRAIN_PROJECT / args.name).resolve()
    checkpoint = module.inspect_checkpoint(args, run, complete=False)
    if checkpoint["completed_epochs"] != 2:
        raise ValueError("Configured full validation is gated on the resumed epoch-2 smoke checkpoint")
    val_list = run / "data/val.txt"
    if not val_list.is_file():
        raise FileNotFoundError(val_list)
    rows = [line.strip() for line in val_list.read_text(encoding="utf-8").splitlines() if line.strip()]
    stems = [PureWindowsPath(line).stem for line in rows]
    if len(stems) != 600 or len(set(stem.casefold() for stem in stems)) != 600:
        raise ValueError(f"Configured full validation requires 600 unique H600 paths; got {len(stems)}")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=False)
    from ultralytics import RTDETR

    model = RTDETR(checkpoint["path"])
    if model.names != dict(enumerate(module.CLASSES)):
        raise ValueError("RT-DETR checkpoint class IDs differ from the 12 official classes")
    model.add_callback("on_val_batch_start", lambda _: module.stop_requested(args.stop_file))
    metrics = model.val(data=str(run / "data/data.yaml"), imgsz=module.SIZE, batch=1,
                        workers=module.FIT["workers"], device="0", plots=False,
                        project=str(args.output.parent), name=args.output.name, exist_ok=True)
    raw_metrics = metrics.results_dict
    numeric = {str(key): float(value) for key, value in raw_metrics.items()}
    if not numeric or not all(isfinite(value) for value in numeric.values()):
        raise ValueError("Configured H600 validation returned missing or non-finite metrics")
    module.write_record(args.output / "validation.json", {
        "protocol": "r7-rtdetr-configured-validation-v1", "run": args.name,
        "config_hash": module.R7_CONFIG["sha256"], "configured_fit": module.FIT,
        "checkpoint_sha256": checkpoint["checkpoint_sha256"], "validation_images": len(stems),
        "validation_stems": stems,
        "validation_options": {"imgsz": module.SIZE, "batch": 1, "workers": module.FIT["workers"],
                               "device": "0", "plots": False},
        "metrics": numeric,
    })
    print(f"Configured RT-DETR H600 validation complete: {args.output / 'validation.json'}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=Path, required=True)
    config_args, forwarded = parser.parse_known_args(argv)
    configure(config_args.config)
    import r7_rtdetr

    if forwarded and forwarded[0] == "validate":
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("action", choices=("validate",))
        parser.add_argument("--name", required=True)
        parser.add_argument("--dataset", type=Path, default=Path("datasets/Train2000"))
        parser.add_argument("--weights", type=Path, default=Path("weights/pretrained/rtdetr-l.pt"))
        parser.add_argument("--stop-file", type=Path)
        parser.add_argument("--output", type=Path, required=True)
        validate(parser.parse_args(forwarded))
        return

    prior = sys.argv
    sys.argv = [prior[0], *forwarded]
    try:
        r7_rtdetr.main()
    finally:
        sys.argv = prior


if __name__ == "__main__":
    main()
