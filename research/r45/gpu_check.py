"""Short CUDA/BF16 matmul/backward check with independent nvidia-smi evidence."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import threading
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch
    import torchvision
    torch.set_num_threads(2)
    assert torch.__version__ == "2.7.1+cu128" and torchvision.__version__ == "0.22.1+cu128"
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    samples = []
    stop = threading.Event()
    def collect():
        while not stop.is_set():
            text = subprocess.check_output(["nvidia-smi", "-i", "0",
                "--query-gpu=utilization.gpu,power.draw,memory.used,temperature.gpu", "--format=csv,noheader,nounits"], text=True, timeout=10)
            samples.append(dict(zip(("gpu_util", "power_w", "vram_mib", "temperature_c"),
                                    map(float, text.strip().split(",")))))
            stop.wait(1)
    thread = threading.Thread(target=collect, daemon=True)
    thread.start()
    try:
        torch.manual_seed(45)
        x = torch.randn(512, 512, device="cuda", requires_grad=True)
        y = torch.randn(512, 512, device="cuda", requires_grad=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = x @ y
            z.float().square().mean().backward()
        assert z.dtype == torch.bfloat16 and torch.isfinite(z).all()
        assert torch.isfinite(x.grad).all() and torch.isfinite(y.grad).all() and x.grad.norm() > 0
        ref = x.detach().cpu().double() @ y.detach().cpu().double()
        error = float((z.cpu().double() - ref).norm() / ref.norm())
        assert error < .01, error
        a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
        b = torch.randn_like(a)
        for _ in range(10):
            c = a @ b
        torch.cuda.synchronize()
        start = time.monotonic()
        iterations = 0
        while time.monotonic() - start < 20:
            for _ in range(20):
                c = a @ b
            torch.cuda.synchronize()
            iterations += 20
        elapsed = time.monotonic() - start
        assert torch.isfinite(c).all()
    finally:
        stop.set()
        thread.join(timeout=12)
    report = {"passed": True, "python": sys.version, "torch": torch.__version__,
              "torchvision": torchvision.__version__, "cuda_runtime": torch.version.cuda,
              "gpu": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability(),
              "arch_list": torch.cuda.get_arch_list(), "bf16_forward_backward": True,
              "relative_l2_vs_fp64": error, "matmul_seconds": elapsed, "matmuls": iterations,
              "bf16_matmul_tflops": 2 * 4096**3 * iterations / elapsed / 1e12,
              "max_power_w": max(s["power_w"] for s in samples), "samples": samples}
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}, indent=2))


if __name__ == "__main__":
    main()
