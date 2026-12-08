"""Compare native PTX foreach EMA with the per-tensor SM120 compatibility path."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    import torch
    torch.set_num_threads(2)
    assert torch.__version__ == "2.7.1+cu128"
    if args.native:
        assert os.environ.get("CUDA_FORCE_PTX_JIT") == "1"
        from lightly_train._torch_helpers import update_ema_tensors
    else:
        from research.r45.linux_runtime import install_ema_compat
        install_ema_compat()
        from lightly_train._task_models.object_detection_components.ema import update_ema_tensors
    g = torch.Generator().manual_seed(45)
    shapes = [(), (1,), (12,), (256,), (1024, 7, 7), (256, 256), (3072, 768)]
    hashes = {}
    with torch.no_grad():
        for step in (1, 1615, 1616, 2000, 6300):
            sources = [torch.randn(shape, generator=g).cuda() for shape in shapes]
            targets = [torch.randn(shape, generator=g).cuda() for shape in shapes]
            m = .9999 * (1 - math.exp(-step/2000))
            update_ema_tensors(sources, targets, m)
            torch.cuda.synchronize()
            hashes[str(step)] = [hashlib.sha256(t.cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest() for t in targets]
    report = {"passed": True, "native_ptx": args.native, "steps": list(hashes), "tensor_hashes": hashes,
              "float_dtype": "float32", "shapes": shapes, "torch": torch.__version__}
    if args.reference:
        reference = json.loads(args.reference.read_bytes())
        assert reference["native_ptx"] and reference["tensor_hashes"] == hashes, "EMA kernels differ bitwise"
        report["native_foreach_bitwise_equal"] = True
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({k:v for k,v in report.items() if k != "tensor_hashes"}))


if __name__ == "__main__":
    main()
