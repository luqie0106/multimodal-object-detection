"""Read-only Windows preflight for the R4-A fold-zero run."""

import argparse
import hashlib
import importlib
from importlib.metadata import version
from pathlib import Path, PureWindowsPath

from r4a_quality_geometry import INITIALIZATION_SHA256
from r4a_scene_split import load_split


IMPORTS = {
    "numpy": ("numpy", "numpy"),
    "opencv": ("cv2", None),
    "torch": ("torch", "torch"),
    "ultralytics": ("ultralytics", None),
    "ensemble_boxes": ("ensemble_boxes", "ensemble-boxes"),
    "yaml": ("yaml", "PyYAML"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    args = parser.parse_args()

    split, train = load_split(args.split)
    dataset = args.dataset.resolve(strict=True)
    weights = args.weights.resolve(strict=True)
    actual_hash = hashlib.sha256(weights.read_bytes()).hexdigest()
    if actual_hash != INITIALIZATION_SHA256:
        raise ValueError(f"Initialization weight SHA-256 differs: {actual_hash}")

    for role, stems in split["roles"].items():
        for stem in stems:
            image_name = PureWindowsPath(train[stem]).name
            for modality in ("visible", "infrared", "depth", "labels"):
                filename = image_name if modality != "labels" else f"{PureWindowsPath(image_name).stem}.txt"
                path = dataset / modality / filename
                if not path.is_file() or (modality != "labels" and path.stat().st_size == 0):
                    raise FileNotFoundError(f"Missing R4-A {role} input: {path}")

    modules = {}
    for label, (module_name, package_name) in IMPORTS.items():
        modules[label] = importlib.import_module(module_name)
        installed_version = modules[label].__version__ if package_name is None else version(package_name)
        print(f"{label}=={installed_version}")
        if label == "ultralytics":
            source = Path(modules[label].__file__).resolve()
            expected = Path(__file__).resolve().parent / "ultralytics" / "__init__.py"
            print(f"ultralytics_file={source}")
            if source != expected:
                raise RuntimeError(f"Expected repository Ultralytics at {expected}, loaded {source}")
    if not modules["torch"].cuda.is_available():
        raise RuntimeError("PyTorch reports no CUDA device")

    print(f"reviewed_split_sha256={hashlib.sha256(args.split.read_bytes()).hexdigest()}")
    print(f"initialization_sha256={actual_hash}")
    print(f"validated_scene_role_images={sum(map(len, split['roles'].values()))}")
    print(f"cuda_device_count={modules['torch'].cuda.device_count()}")


if __name__ == "__main__":
    main()
