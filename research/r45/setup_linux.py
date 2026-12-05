"""Restore the R45 Linux overlay from read-only Windows distribution metadata."""
import argparse
import importlib.metadata as md
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows-root", type=Path, default=Path("/mnt/windows/Users/96451/projects/mmd"))
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    import torch
    import torchvision
    assert sys.platform.startswith("linux") and sys.version_info[:3] == (3, 10, 20)
    assert torch.__version__ == "2.7.1+cu128"
    assert torchvision.__version__ == "0.22.1+cu128"
    args.evidence.mkdir(parents=True, exist_ok=True)
    sites = [args.windows_root / ".r45-envs/ltdetr/Lib/site-packages",
             args.windows_root / ".r11-envs/deim/Lib/site-packages"]
    versions = {}
    for site in sites:
        assert site.is_dir(), site
        for dist in md.distributions(path=[str(site)]):
            versions.setdefault(canonical(dist.metadata["Name"]), dist.version)
    score_site = Path("/mnt/windows/anaconda3/Lib/site-packages")
    score = {canonical(d.metadata["Name"]): d.version for d in md.distributions(path=[str(score_site)])}
    for name in ("scikit-learn", "joblib", "threadpoolctl"):
        versions[name] = score[name]
    assert versions["scikit-learn"] == "1.7.2"
    constraints = args.evidence / "windows-constraints.txt"
    constraints.write_text("".join(f"{name}=={value}\n" for name, value in sorted(versions.items())
                                   if name not in {"pip", "setuptools", "wheel"}))
    (args.evidence / "windows-versions.json").write_text(json.dumps(versions, indent=2))
    env = ROOT / ".r45-envs/ltdetr"
    python = env / "bin/python"
    if not python.exists():
        subprocess.run([sys.executable, "-m", "venv", str(env)], check=True)
    site = env / "lib/python3.10/site-packages"
    base_site = Path(torch.__file__).resolve().parents[1]
    (site / "r45_runtime.pth").write_text(str(base_site) + "\n")
    required = ["lightly-train", "lightly", "pytorch-lightning", "numpy", "transformers",
                "scipy", "pillow", "safetensors", "albumentations", "opencv-python-headless",
                "scikit-learn", "joblib", "threadpoolctl", "ensemble-boxes", "psutil"]
    subprocess.run([str(python), "-m", "pip", "install", "--disable-pip-version-check",
                    "--constraint", str(constraints), *[f"{n}=={versions[n]}" for n in required]], check=True)
    subprocess.run([str(python), "-m", "pip", "check"], check=True)
    with (args.evidence / "pip-freeze.txt").open("w") as stream:
        subprocess.run([str(python), "-m", "pip", "freeze"], stdout=stream, check=True)
    print(json.dumps({"python": str(python), "torch_site": str(base_site), "constraints": str(constraints)}))


if __name__ == "__main__":
    main()
