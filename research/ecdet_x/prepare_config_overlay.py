#!/usr/bin/env python3
"""Build a fresh EdgeCrafter config tree with the MMD 1024 overlays."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time


SOURCE_COMMIT = "d8752b75c9beaecfcdd0e5cd207bae3b6946ae23"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True,
                        help="Extracted pinned ecdetseg package root")
    parser.add_argument("--output-root", type=Path, required=True,
                        help="New directory for an isolated configs tree")
    args = parser.parse_args()

    source = args.source_root.resolve(strict=True)
    output = args.output_root.resolve()
    if source.name != "ecdetseg" or source.parent.name != f"EdgeCrafter-{SOURCE_COMMIT}":
        raise ValueError(f"source path is not pinned EdgeCrafter {SOURCE_COMMIT}: {source}")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite config overlay: {output}")

    source_configs = source / "configs"
    dataset_include = source_configs / "dataset/coco.yml"
    base_include = source_configs / "ecdet/ecdet.yml"
    project_configs = Path(__file__).resolve().parent
    mmd_base = project_configs / "ecdet_x_tx_1024_mmd.yml"
    mmd_formal = project_configs / "ecdet_x_tx_1024_mmd_formal.yml"
    for path in (dataset_include, base_include, mmd_base, mmd_formal):
        if not path.is_file():
            raise FileNotFoundError(path)

    target_ecdet = output / "ecdet"
    target_dataset = output / "dataset"
    target_ecdet.mkdir(parents=True, exist_ok=False)
    target_dataset.mkdir(parents=True, exist_ok=False)
    shutil.copy2(dataset_include, target_dataset / "coco.yml")
    shutil.copy2(base_include, target_ecdet / "ecdet.yml")
    shutil.copy2(mmd_base, target_ecdet / "ecdet_x_tx_1024_mmd.yml")
    shutil.copy2(mmd_formal, target_ecdet / "ecdet_x_tx_1024_mmd_formal.yml")

    expected_includes = {
        target_ecdet / "ecdet_x_tx_1024_mmd.yml": ("../dataset/coco.yml", "ecdet.yml"),
        target_ecdet / "ecdet_x_tx_1024_mmd_formal.yml": ("ecdet_x_tx_1024_mmd.yml",),
    }
    for path, includes in expected_includes.items():
        contents = path.read_text(encoding="utf-8")
        if any(f"'{include}'" not in contents and f'"{include}"' not in contents
               for include in includes):
            raise ValueError(f"config include contract changed in {path}")
    hashes = {str(path.relative_to(output)): sha256(path)
              for path in sorted(output.rglob("*.yml"))}
    receipt = {
        "status": "passed",
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_commit": SOURCE_COMMIT,
        "source_root": str(source),
        "config_root": str(output),
        "base_config": str(target_ecdet / "ecdet_x_tx_1024_mmd.yml"),
        "formal_config": str(target_ecdet / "ecdet_x_tx_1024_mmd_formal.yml"),
        "files_sha256": hashes,
        "output_created_without_overwrite": True,
    }
    (output / "overlay_receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": "passed", "config_root": str(output),
                      "receipt": str(output / "overlay_receipt.json")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
