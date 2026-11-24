"""Verify Test1000 results and build the code-only ZIP uploaded as a contest project version."""

import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile

from make_results_zip import IMAGE_SUFFIXES, check_archive
from r4b_collect_candidates import (
    FROZEN_CONFIG, FROZEN_RECIPES, OUTPUTS, WEIGHTS, WBF_IOU, digest, metadata, runtime_files,
    runtime_sha256, test_recipe,
)


ROOT = Path(__file__).resolve().parent
TRAIN_FILES = ("train_bt.py", "multimodal_config.py", ".e02-split/multimodal_70_30.yaml",
               ".e02-split/multimodal_train_70.txt", ".e02-split/multimodal_val_30.txt")
REQUIREMENTS = """numpy>=1.23.0
matplotlib>=3.3.0
opencv-python>=4.6.0
pillow>=7.1.2
pyyaml>=5.3.1
requests>=2.23.0
scipy>=1.4.1
torch
torchvision
psutil>=5.8.0
polars>=0.20.0
ultralytics-thop>=2.0.18
ensemble-boxes=={ensemble_boxes}
"""
INIT_WEIGHTS = "weights/pretrained/yolo11s.pt"
INIT_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt"
INIT_SHA256 = "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5"


def read_ids(test_zip):
    with ZipFile(test_zip) as archive:
        return sorted(name for name in archive.namelist()
                      if name.startswith("visible/") and PurePosixPath(name).suffix.lower() in IMAGE_SUFFIXES)


def verify_results(result, test_zip, recipe):
    names = read_ids(test_zip)
    stems = [PurePosixPath(name).stem for name in names]
    if len(names) != 1000 or len({stem.casefold() for stem in stems}) != 1000:
        raise ValueError("Official Test1000 ZIP must contain exactly 1000 unique visible image stems")
    ids = result / "test_ids.json"
    if names != json.loads(ids.read_bytes()):
        raise ValueError("Inference image list differs from the official Test1000 ZIP")
    manifest = json.loads((result / "submission_manifest.json").read_bytes())
    expected = {
        "scope": "Test1000", "images": 1000, "test_ids_sha256": digest(ids),
        "image_list_sha256": sha256("".join(f"{name}\n" for name in names).encode()).hexdigest(),
        "wbf_iou": WBF_IOU, "weights": recipe["weights"], "max_submission_boxes": 100,
        **{key: recipe[key] for key in ("version", "configuration_sha256", "runtime_sha256", "source_base_commit")},
    }
    if any(manifest[key] != value for key, value in expected.items()):
        raise ValueError("Inference manifest does not match the frozen configuration and Test1000 list")
    if [row["channel"] for row in manifest["members"]] != list(recipe["channels"]):
        raise ValueError("Inference member order differs from the frozen configuration")
    for row in manifest["members"]:
        record = metadata("test", row["channel"], names, expected["image_list_sha256"], recipe=recipe)
        if row["status"] != "complete" or any(row[key] != value for key, value in record.items()):
            raise ValueError(f"Inference member cache differs: {row['channel']}")
    archive = result / "results.zip"
    if digest(archive) != manifest["archive_sha256"]:
        raise ValueError("results.zip SHA-256 differs from the inference manifest")
    parsed = check_archive(archive, stems)  # Reads every entry, including empty files, and checks ZIP CRC.
    boxes = sum(map(len, parsed.values()))
    if boxes != manifest["boxes"]:
        raise ValueError("Prediction box count differs from the inference manifest")
    return manifest, sum(not rows for rows in parsed.values())


def readme(alias, recipe):
    config = json.loads(FROZEN_CONFIG.read_bytes())
    models = dict.fromkeys(spec.model for spec in recipe["channels"].values())
    train, table = [], []
    for model in models:
        spec = config["models"][model]
        name = Path(spec["training_run"]).name
        modality = "rgbdt" if "Depth" in spec["modality"] else "rgb"
        # The 150-epoch R3 runs use the explicit AdamW settings, the 60-epoch BT1 runs the auto optimizer.
        fixed = " --fixed-adamw" if spec["epochs"] == 150 else ""
        train.append(
            f"python train_bt.py --weights {INIT_WEIGHTS} --weights-url {INIT_URL} --modality {modality} "
            f"--name {name} --dataset datasets/Train2000 --epochs {spec['epochs']} --imgsz {spec['training_imgsz']} "
            f"--batch 4 --seed {spec['seed']}{fixed}")
        table.append(f"| {model} | `{WEIGHTS[model][0].as_posix()}` | `{WEIGHTS[model][1]}` |")
    members = "\n".join(f"- `{name}` ×{weight}" for name, weight in zip(recipe["channels"], recipe["weights"]))
    return f"""# {recipe['version']}

RGB/Infrared/Depth detection. Final prediction is a weighted box fusion (WBF) of {len(recipe['channels'])} inference
views from five YOLO11s detectors. Training and inference use the Ultralytics fork in `ultralytics/`.

## Environment

See `requirements.txt` and `submission_manifest.json` (`environment`) for the versions used.
`python -m pip install -r requirements.txt`, then use the included `ultralytics/` directory as the package.

## Training (RTX 5050 Laptop 8 GB)

Initial weights: `{INIT_WEIGHTS}`, downloaded from {INIT_URL} (SHA-256 `{INIT_SHA256}`).
Only the official Train2000 data is used, split by the fixed 1400/600 lists in `.e02-split/`.
Each command writes `runs/rgbdt/<name>/weights/best.pt`.

```text
{chr(10).join(train)}
```

| Model | Checkpoint path used by inference | SHA-256 of the checkpoint behind the submitted results |
|---|---|---|
{chr(10).join(table)}

Retraining is not bit-identical, so retrained weights have different SHA-256 values.

## Inference and ZIP

Inputs: `Test1000/visible`, `Test1000/infrared`, `Test1000/depth` with matching file names.
Checkpoints must be at the paths above.

```text
python r4b_collect_candidates.py predict --scope test --recipe {alias} --dataset /path/to/Test1000 --device 0 --output reproduced
```

This runs every view with batch 1, conf 0.001, NMS IoU 0.7, then WBF (IoU {WBF_IOU}, weights below), keeps at most
100 boxes per image and writes `results.zip` with one TXT per image (class id, normalized cx cy w h, confidence).
Member order and WBF weights:

{members}

`mmd_r4b_frozen.json` holds the exact frozen configuration. Test1000 is used only for inference.
"""


def pack(result, test_zip, alias, recipe, output):
    if output.exists():
        raise FileExistsError(output)
    manifest, _ = verify_results(result, test_zip, recipe)
    if runtime_sha256(ROOT) != recipe["runtime_sha256"]:
        raise ValueError("Local inference code differs from the frozen Windows runtime")
    version = recipe["version"]
    files = {path: (ROOT / path).read_bytes()
             for path in sorted({p.as_posix() for p in (*runtime_files(ROOT), Path("LICENSE"), FROZEN_CONFIG.relative_to(ROOT),
                                                         *map(Path, TRAIN_FILES))})}
    files["submission_manifest.json"] = (result / "submission_manifest.json").read_bytes()
    files["requirements.txt"] = REQUIREMENTS.format(ensemble_boxes=manifest["environment"]["ensemble-boxes"]).encode()
    files["README.md"] = readme(alias, recipe).encode()
    records = {name: {"sha256": sha256(data).hexdigest(), "bytes": len(data)} for name, data in files.items()}
    files["SHA256.json"] = json.dumps(records, indent=1, sort_keys=True).encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".partial")
    with ZipFile(partial, "w", ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(f"{version}/{name}", data)
    partial.rename(output)
    return len(files)


def verify_package(output):
    with ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError("Corrupt entry in the code ZIP")
        top = {PurePosixPath(name).parts[0] for name in archive.namelist()}
        if len(top) != 1:
            raise ValueError("The code ZIP must have a single top-level directory")
        prefix = top.pop()
        records = json.loads(archive.read(f"{prefix}/SHA256.json"))
        if set(archive.namelist()) != {f"{prefix}/{name}" for name in (*records, "SHA256.json")}:
            raise ValueError("Code ZIP file set differs from SHA256.json")
        for name, record in records.items():
            data = archive.read(f"{prefix}/{name}")
            if len(data) != record["bytes"] or sha256(data).hexdigest() != record["sha256"]:
                raise ValueError(f"Code ZIP file differs: {name}")
        return prefix, len(records) + 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("runtime-files", "verify-results", "pack", "verify-package"))
    parser.add_argument("--recipe", choices=FROZEN_RECIPES, default="best")
    parser.add_argument("--result-dir", type=Path)
    parser.add_argument("--test-zip", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "runtime-files":
        print("\n".join(path.as_posix() for path in runtime_files(ROOT)))
        return
    recipe = test_recipe(args.recipe)
    output = args.output or Path("submission") / f"{recipe['version']}-code.zip"
    if args.mode == "verify-package":
        prefix, count = verify_package(output)
        print(f"Verified {output}: {prefix}/, {count} files")
        return
    if args.test_zip is None:
        parser.error("--test-zip is required for independent Test1000 image ID verification")
    result = args.result_dir or OUTPUTS["test"].parent / f"mmd-test1000-{recipe['version']}"
    if args.mode == "pack":
        count = pack(result, args.test_zip, args.recipe, recipe, output)
        prefix, _ = verify_package(output)
        print(f"Built {output}: {prefix}/, {count} files, {output.stat().st_size:,} bytes")
    else:
        manifest, empty = verify_results(result, args.test_zip, recipe)
        print(f"{result / 'results.zip'}: 1000 TXT, {empty} empty, {manifest['boxes']} boxes")
        print(f"SHA-256 {manifest['archive_sha256']}")


if __name__ == "__main__":
    main()
