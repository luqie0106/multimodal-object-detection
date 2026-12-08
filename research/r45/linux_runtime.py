"""Pinned Linux entrypoint using the verified native LightlyTrain EMA implementation."""
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def install_ema_compat():
    import torch
    assert sys.platform.startswith("linux") and torch.__version__ == "2.7.1+cu128"
    assert torch.cuda.get_device_capability() == (12, 0)
    assert os.environ.get("CUDA_FORCE_PTX_JIT", "0") == "0", "global PTX JIT fails this runtime's convolution kernels"
    # The earlier kernel-image failure occurred during storage corruption.
    # Fail on a real native-kernel error instead of substituting training ops.
    with torch.no_grad():
        target = [torch.ones(1024, device="cuda")]
        source = [torch.ones_like(target[0])]
        torch._foreach_mul_(target, 0.5)
        torch._foreach_add_(target, source, alpha=0.5)
        torch.cuda.synchronize()
        assert torch.equal(target[0], source[0])
    from research.r45.linux_checkpoint_integrity import install
    install()


if __name__ == "__main__":
    os.environ["LIGHTLY_TRAIN_EVENTS_DISABLED"] = "1"
    os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
    if "train" in sys.argv[1:]:
        install_ema_compat()
    runpy.run_path(str(ROOT / "research/r45/runtime.py"), run_name="__main__")
