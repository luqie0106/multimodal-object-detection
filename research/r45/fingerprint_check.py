"""Diagnose exact raw bytes separately from AdamW inventory statistics."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def differences(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        for key in a.keys() | b.keys():
            yield from differences(a.get(key), b.get(key), path+"/"+str(key))
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            yield from differences(x, y, path+"/"+str(i))
    elif a != b:
        yield {"path": path, "before": a, "after": b}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import torch
    from research.r45.state_audit import optimizer_fingerprint
    from research.r45.runtime import write
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    disk = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=False)
    state = disk["optimizer"]
    gpu = {**state, "state": {i: {k: v.cuda() if isinstance(v, torch.Tensor) and k != "step" else v
                                   for k, v in row.items()} for i, row in state["state"].items()}}
    before = optimizer_fingerprint(gpu)
    after = optimizer_fingerprint(state)
    write(args.out / "gpu.json", before)
    write(args.out / "disk.json", after)
    delta = list(differences(before, after))
    write(args.out / "differences.json", delta)
    result = {"equal": before == after, "raw_sha_equal": before["ordered_moment_manifest_sha256"] == after["ordered_moment_manifest_sha256"],
              "difference_count": len(delta), "first_differences": delta[:10], "step": disk["step"]}
    write(args.out / "report.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
