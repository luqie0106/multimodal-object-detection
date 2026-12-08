"""Training entry for the RGB+IR D-FINE experiment. Same CLI as D-FINE's train.py (-c, -t, -r, --use-amp, --seed, --output-dir, -u ...).

Run with the D-FINE venv from any directory:
  DFINE_ROOT=/root/autodl-tmp/dfine_work/D-FINE python tools/teammate/train_rgbir.py -c configs/dfine/custom/dfine_l_rgbir_b8.yml \
      --use-amp --seed=0 -t ../dfine_l_coco.pth --output-dir $D/out

It registers the RGB+IR model/dataset/transforms into D-FINE's registry, replaces TWO functions that assume a 3-channel input (the calflops
profiler, which also broke the earlier D-FINE-M smoke, and the sample visualizer, which now draws the RGB channels only) and then runs the
unmodified train.py. No D-FINE source file is edited.
"""

import os
import runpy
import sys
from pathlib import Path

import torch

DFINE = Path(os.environ.get("DFINE_ROOT", "/root/autodl-tmp/dfine_work/D-FINE"))
sys.path[:0] = [str(DFINE), str(Path(__file__).resolve().parent)]

import dfine_rgbir_model  # noqa: E402,F401  (registers DFINERGBIR, CocoDetectionRGBIR, StackIR, RandomPhotometricDistortRGB)
from src.solver import det_solver  # noqa: E402

from src.solver import det_engine  # noqa: E402

_save_samples = det_engine.save_samples
det_engine.save_samples = lambda samples, *a, **k: _save_samples(samples[:, :3], *a, **k)
_fit = det_solver.DetSolver.fit


def _fit_and_keep_final(self):
    _fit(self)
    # stock D-FINE stops writing last.pth at stop_epoch, so the true final-epoch EMA would be lost; keep it (training is unaffected)
    torch.save(self.state_dict(), Path(self.output_dir) / "final.pth")


det_solver.DetSolver.fit = _fit_and_keep_final
det_solver.stats = lambda cfg: (sum(p.numel() for p in cfg.model.parameters()), {"parameters only; calflops assumes 3 channels"})
sys.argv[0] = str(DFINE / "train.py")
runpy.run_path(str(DFINE / "train.py"), run_name="__main__")
